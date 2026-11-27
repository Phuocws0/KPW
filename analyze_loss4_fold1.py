"""Đối chiếu OOF fold 1 đã lưu; không tải model hoặc huấn luyện."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import absa_pipeline as absa
import absa_advanced as advanced

ROOT = Path(__file__).resolve().parent
FOCUS = ['vi_tri_che', 'gia_tri_che', 'tien_nghi_khen', 'tien_nghi_che']


def read_fold(path, model):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP không toàn vẹn.')
        def read_json(name):
            return json.loads(archive.read(f'{model}/{name}'))
        run = read_json('run.json')
        split = read_json('fold_0/split.json')
        p = advanced.check_probabilities(np.load(io.BytesIO(
            archive.read(f'{model}/fold_0/oof.npy')), allow_pickle=False), len(split['oof_ids']))
    train, val = split['train_ids'], split['oof_ids']
    if (len(set(train)) != len(train) or len(set(val)) != len(val)
            or set(train) & set(val) or run['labels'] != absa.LABELS):
        raise ValueError('Split hoặc thứ tự nhãn không hợp lệ.')
    if split['config'] != run['config']:
        raise ValueError('Cấu hình fold và lần chạy không khớp.')
    return run, split, p


def label_stats(truth, prediction):
    y, p = truth.astype(bool), prediction.astype(bool)
    tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    return {'TP': int(tp), 'bo_sot': int(fn), 'bao_nham': int(fp),
            'precision': float(tp / (tp + fp)) if tp + fp else 0.,
            'recall': float(tp / (tp + fn)) if tp + fn else 0.,
            'F1': float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.}


def average_precision(truth, scores):
    order = np.argsort(-scores, kind='stable')
    y, s = truth[order], scores[order]
    if not y.sum():
        return 0.
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = y.cumsum()[ends]
    precision = tp / (ends + 1)
    return float((np.diff(np.r_[0, tp]) * precision).sum() / y.sum())


def analyze():
    data = ROOT / 'Data_ABSA_forStudent/Data/train.csv'
    original_hash = hashlib.sha256(data.read_bytes()).hexdigest()
    old_run, old_split, old_p = read_fold(ROOT / 'oof_tham_chieu_tien_ich_v1.zip',
                                         'pair_base256_vncore_tienich')
    new_run, new_split, new_p = read_fold(ROOT / 'oof_loss4_fold1_v1.zip',
                                         'pair_base256_vncore_tienich_loss4_v1')
    for key in ['train_ids', 'oof_ids']:
        if set(old_split[key]) != set(new_split[key]):
            raise ValueError('Hai model không có cùng split.')
    for key in ['dev_hash', 'holdout_hash', 'labels', 'aspects']:
        if old_run[key] != new_run[key]:
            raise ValueError(f'Hai model khác {key}.')
    for key, value in old_run['config'].items():
        if new_run['config'].get(key) != value:
            raise ValueError(f'Cấu hình ngoài loss thay đổi: {key}.')
    old_position = {rid: i for i, rid in enumerate(old_split['oof_ids'])}
    old_p = old_p[[old_position[rid] for rid in new_split['oof_ids']]]
    raw = pd.read_csv(data, dtype={'id': str}, keep_default_na=False)
    raw['clean'] = raw['text'].map(absa.normalize)
    dev_ids = set(new_split['train_ids']) | set(new_split['oof_ids'])
    if advanced.signature(raw[raw['id'].isin(dev_ids)]) != new_run['dev_hash']:
        raise ValueError('Dữ liệu hoặc nhãn dev đã thay đổi.')
    if advanced.signature(raw[~raw['id'].isin(dev_ids)]) != new_run['holdout_hash']:
        raise ValueError('Dữ liệu holdout đã thay đổi.')
    frame = raw.set_index('id', drop=False).loc[new_split['oof_ids']]
    truth = frame[absa.LABELS].to_numpy(dtype=int)
    old_y, new_y = absa.binary_predictions(old_p), absa.binary_predictions(new_p)
    label_rows, case_rows = [], []
    for j, label in enumerate(absa.LABELS):
        if label.endswith('_nhac'):
            continue
        old_ok, new_ok = old_y[:, j] == truth[:, j], new_y[:, j] == truth[:, j]
        row = {'nhan': label, 'nhan_tap_trung': label in FOCUS,
               'so_mau_duong': int(truth[:, j].sum()),
               'sua_dung': int((~old_ok & new_ok).sum()),
               'lam_sai_them': int((old_ok & ~new_ok).sum()),
               'ca_hai_sai': int((~old_ok & ~new_ok).sum())}
        for prefix, p in [('cu', old_y), ('moi', new_y)]:
            row.update({f'{k}_{prefix}': v for k, v in label_stats(truth[:, j], p[:, j]).items()})
        row['chenh_lech_F1'] = row['F1_moi'] - row['F1_cu']
        row['AP_cu'] = average_precision(truth[:, j], old_p[:, j])
        row['AP_moi'] = average_precision(truth[:, j], new_p[:, j])
        label_rows.append(row)
        for i in np.flatnonzero(~old_ok | ~new_ok):
            group = 'sua_dung' if new_ok[i] else ('lam_sai_them' if old_ok[i] else 'ca_hai_sai')
            case_rows.append({'id': frame.iloc[i]['id'], 'nhan': label, 'nhom': group,
                              'nhan_tap_trung': label in FOCUS, 'nhan_goc': int(truth[i, j]),
                              'xac_suat_cu': float(old_p[i, j]), 'xac_suat_moi': float(new_p[i, j]),
                              'du_doan_cu': int(old_y[i, j]), 'du_doan_moi': int(new_y[i, j]),
                              'text': frame.iloc[i]['text']})
    scores, cases = pd.DataFrame(label_rows), pd.DataFrame(case_rows)
    old_score = absa.main_f1(truth, old_y)
    # Các trọng số cố định dưới đây chỉ dùng chẩn đoán trên fold này.
    blends = []
    for weight in [0., .25, .5, .75, 1.]:
        p = (1 - weight) * old_p + weight * new_p
        y = absa.binary_predictions(p)
        f1 = absa.main_f1(truth, y)
        rng = np.random.default_rng(42)
        deltas = []
        for _ in range(1000):
            rows = rng.integers(0, len(truth), len(truth))
            deltas.append(absa.main_f1(truth[rows], y[rows]) -
                          absa.main_f1(truth[rows], old_y[rows]))
        low, high = map(float, np.percentile(deltas, [2.5, 97.5]))
        blends.append({'trong_so_loss4': weight, 'ABSA_F1': f1, 'chenh_lech_voi_cu': f1 - old_score,
                       'CI95_chenh_lech_duoi': low, 'CI95_chenh_lech_tren': high})
    summary = {'n_validation': len(frame), 'old_f1': old_score,
               'new_f1': absa.main_f1(truth, new_y),
               'delta_F1': absa.main_f1(truth, new_y) - old_score,
               'delta_mean_four_weak_F1': float(scores.loc[scores.nhan_tap_trung, 'chenh_lech_F1'].mean()),
               'all_labels_error_groups': cases['nhom'].value_counts().to_dict(),
               'focus_labels_error_groups': cases.loc[cases.nhan_tap_trung, 'nhom'].value_counts().to_dict(),
               'n_unique_reviews_with_any_error': int(cases['id'].nunique()),
               'package_differences': {k: {'cu': v, 'moi': new_run['packages'].get(k)}
                                       for k, v in old_run['packages'].items()
                                       if new_run['packages'].get(k) != v},
               'train_sha256': original_hash,
               'notes': ['Không huấn luyện, không gọi model, không sửa dữ liệu gốc.',
                         'Blend chỉ là chẩn đoán trên cùng một fold, chưa phải điểm holdout.',
                         'So sánh phiên bản thư viện chỉ bao gồm các gói có ghi trong run.json.',
                         'Nhóm lỗi so với nhãn gốc, không xác nhận mọi nhãn gốc đều đúng.']}
    output = ROOT / 'phan_tich_loss4_fold1_v1'
    output.mkdir(exist_ok=True)
    scores.to_csv(output / 'so_sanh_tung_nhan.csv', index=False, encoding='utf-8-sig')
    cases.to_csv(output / 'loi_doi_chieu.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(blends).to_csv(output / 'blend_cung_fold.csv', index=False, encoding='utf-8-sig')
    absa.dump_json(output / 'tong_hop.json', summary)
    if hashlib.sha256(data.read_bytes()).hexdigest() != original_hash:
        raise ValueError('CSV gốc bị thay đổi trong quá trình phân tích.')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(scores.loc[scores.nhan_tap_trung].to_string(index=False))
    print(pd.DataFrame(blends).to_string(index=False))


if __name__ == '__main__':
    analyze()
