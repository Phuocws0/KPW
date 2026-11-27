"""Đọc kết quả PhoBERT đã lưu, kiểm tra split và phân tích ngưỡng trên OOF.

Không huấn luyện, không gọi model, không sửa dữ liệu gốc.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd

import absa_pipeline as base
import absa_advanced as advanced


def label_f1(truth, predicted):
    truth = np.asarray(truth, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    tp = int((truth & predicted).sum())
    fp = int((~truth & predicted).sum())
    fn = int((truth & ~predicted).sum())
    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator if denominator else np.nan), tp, fp, fn


def best_cut_on_same_data(truth, probabilities):
    """Tìm mức F1 tốt nhất bằng một ngưỡng, chỉ để chẩn đoán trên OOF.

    Không coi đây là điểm đánh giá độc lập hay ngưỡng đã được xác nhận.
    """
    order = np.argsort(-probabilities, kind='stable')
    scores = probabilities[order]
    positives = np.asarray(truth)[order]
    cumulative_tp = np.cumsum(positives)
    # Không chia các mẫu có xác suất bằng nhau sang hai phía ngưỡng.
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    denominator = positives.sum() + ends + 1
    f1 = 2 * cumulative_tp[ends] / denominator
    best = float(np.max(f1))
    tied = ends[np.isclose(f1, best, rtol=0, atol=1e-12)]
    selected = tied[np.argmin(np.abs(scores[tied] - .5))]
    return best, float(scores[selected])


def analyze(archive_path, data_path, output, model):
    source_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP bị lỗi CRC.')
        prefix = model + '/'
        run = json.loads(archive.read(prefix + 'run.json'))
        if run['labels'] != base.LABELS:
            raise ValueError('Thứ tự nhãn không khớp.')
        folds = [json.loads(archive.read(prefix + f'fold_{i}/split.json'))
                 for i in range(run['n_splits'])]
        dev_ids = {rid for fold in folds for rid in fold['oof_ids']}
        raw = pd.read_csv(data_path, dtype={'id': str}, keep_default_na=False)
        if raw['id'].duplicated().any():
            raise ValueError('Train có ID trùng.')
        if not dev_ids <= set(raw['id']):
            raise ValueError('ID trong ZIP không có trong train.csv.')
        raw['clean'] = raw['text'].map(base.normalize)
        # Thứ tự này được chấp nhận chỉ sau khi hash khớp chính xác.
        dev = raw[raw['id'].isin(dev_ids)].reset_index(drop=True)
        holdout = raw[~raw['id'].isin(dev_ids)].reset_index(drop=True)
        if (advanced.signature(dev) != run['dev_hash'] or
                advanced.signature(holdout) != run['holdout_hash']):
            raise ValueError('Dữ liệu, nhãn hoặc thứ tự review khác lần train trong ZIP.')
        oof = advanced.check_probabilities(np.load(io.BytesIO(
            archive.read(prefix + 'oof.npy')), allow_pickle=False), len(dev))
        held = advanced.check_probabilities(np.load(io.BytesIO(
            archive.read(prefix + 'holdout.npy')), allow_pickle=False), len(holdout))
        saved_thresholds = np.asarray(json.loads(archive.read(
            prefix + 'thresholds.json'))['values'])
        if saved_thresholds.shape != (21,) or not np.isfinite(saved_thresholds).all():
            raise ValueError('Ngưỡng đã lưu không hợp lệ.')
        positions = dict(zip(dev['id'], range(len(dev))))
        fold_of = np.full(len(dev), -1, dtype=int)
        seen = np.zeros(len(dev), dtype=int)
        for i, fold in enumerate(folds):
            train_ids, val_ids = fold['train_ids'], fold['oof_ids']
            if (len(train_ids) != len(set(train_ids)) or len(val_ids) != len(set(val_ids)) or
                    set(train_ids) & set(val_ids) or set(train_ids) | set(val_ids) != dev_ids):
                raise ValueError(f'Split fold {i + 1} có ID trùng, thiếu hoặc rò rỉ.')
            selected = [positions[rid] for rid in val_ids]
            values = advanced.check_probabilities(np.load(io.BytesIO(archive.read(
                prefix + f'fold_{i}/oof.npy')), allow_pickle=False), len(selected))
            if not np.allclose(values, oof[selected], rtol=0, atol=1e-7):
                raise ValueError(f'OOF fold {i + 1} không khớp mảng OOF tổng.')
            seen[selected] += 1
            fold_of[selected] = i
        if not np.all(seen == 1):
            raise ValueError('Không phải mọi review đều xuất hiện đúng một lần ở OOF.')

        y = dev[base.LABELS].to_numpy(dtype=int)
        yh = holdout[base.LABELS].to_numpy(dtype=int)
        fixed = base.binary_predictions(oof, .5)
        tuned = base.binary_predictions(oof, saved_thresholds)
        fixed_score = base.main_f1(y, fixed)
        tuned_score = base.main_f1(y, tuned)
        label_rows, optimistic = [], []
        for j, label in enumerate(base.LABELS):
            if label.endswith('_nhac'):
                continue
            f1, tp, fp, fn = label_f1(y[:, j], fixed[:, j])
            tuned_f1, _, _, _ = label_f1(y[:, j], tuned[:, j])
            best_f1, best_threshold = best_cut_on_same_data(y[:, j], oof[:, j])
            optimistic.append(best_f1)
            missed = (y[:, j] == 1) & (fixed[:, j] == 0)
            aspect_start = j // 3 * 3
            no_aspect = np.all(oof[:, aspect_start:aspect_start + 3] < .5, axis=1)
            label_rows.append({
                'nhan': label, 'so_mau_duong': int(y[:, j].sum()),
                'F1_05': f1, 'F1_nguong_da_luu': tuned_f1,
                'F1_tot_nhat_chon_ngay_tren_OOF': best_f1,
                'nguong_chan_doan_tren_OOF': best_threshold,
                'du_dia_tang_F1_bang_nguong_tren_OOF': best_f1 - f1,
                'TP': tp, 'bo_sot': fn, 'bao_nham': fp,
                'bo_sot_xac_suat_duoi_01': int((missed & (oof[:, j] < .1)).sum()),
                'bo_sot_ca_khia_canh': int((missed & no_aspect).sum())})
        fold_rows = []
        for i in range(run['n_splits']):
            selected = fold_of == i
            row = {'fold': i + 1, 'n_review': int(selected.sum()),
                   'ABSA_F1_05': base.main_f1(y[selected], fixed[selected])}
            for label in ['vi_tri_che', 'gia_tri_che', 'tien_nghi_che', 'tien_nghi_khen']:
                j = base.LABELS.index(label)
                row[label] = label_f1(y[selected, j], fixed[selected, j])[0]
            fold_rows.append(row)

        # Chỉ tái hiện hai kết quả holdout đã lưu, không chọn ngưỡng theo holdout.
        held_fixed = base.main_f1(yh, base.binary_predictions(held, .5))
        held_tuned = base.main_f1(yh, base.binary_predictions(held, saved_thresholds))
        for name, score in [('fixed', held_fixed), ('tuned', held_tuned)]:
            report = json.loads(archive.read(prefix + f'{name}_report.json'))
            if not np.isclose(score, report['ABSA_F1'], rtol=0, atol=1e-12):
                raise ValueError(f'Không tái hiện được điểm {name} trong báo cáo.')

    optimistic_score = float(np.mean(optimistic))
    result = {
        'model': model, 'n_dev': len(dev), 'n_holdout': len(holdout),
        'dev_hash': run['dev_hash'], 'holdout_hash': run['holdout_hash'],
        'archive_sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        'train_sha256': source_hash,
        'OOF_F1_05': fixed_score, 'OOF_F1_nguong_da_luu': tuned_score,
        'OOF_F1_tot_nhat_bang_mot_nguong_moi_nhan': optimistic_score,
        'du_dia_nguong_tren_OOF': optimistic_score - fixed_score,
        'holdout_F1_05_da_tai_hien': held_fixed,
        'holdout_F1_nguong_da_luu_da_tai_hien': held_tuned,
        'notes': [
            'Ngưỡng chẩn đoán được chọn và chấm trên cùng OOF, nên điểm lạc quan; không phải kết quả độc lập.',
            'Không tối ưu ngưỡng hoặc lựa chọn mô hình bằng holdout trong script này.',
            'ZIP chỉ có một model; chưa có dữ liệu để thử blend nhiều model.',
            'Không thể đánh giá checkpoint epoch khác nếu không có trọng số hoặc xác suất của checkpoint đó.',
            'Không huấn luyện, không gọi model, không sửa dữ liệu gốc.']}
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(label_rows).to_csv(output / 'du_dia_chinh_nguong.csv',
                                    index=False, encoding='utf-8-sig')
    pd.DataFrame(fold_rows).to_csv(output / 'diem_tien_ich_v1_theo_fold.csv',
                                   index=False, encoding='utf-8-sig')
    (output / 'ket_qua_phan_tich_nguong.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError('Hash dữ liệu gốc đã thay đổi trong lúc phân tích.')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(pd.DataFrame(fold_rows).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, default=Path('oof_tham_chieu_tien_ich_v1.zip'))
    parser.add_argument('--data', type=Path, default=Path('Data_ABSA_forStudent/Data/train.csv'))
    parser.add_argument('--out', type=Path, default=Path('phan_tich_oof_tien_ich_v1'))
    parser.add_argument('--model', default='pair_base256_vncore_tienich')
    arguments = parser.parse_args()
    analyze(arguments.zip, arguments.data, arguments.out, arguments.model)
