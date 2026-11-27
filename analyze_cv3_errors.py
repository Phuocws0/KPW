"""Phân tích OOF của bản CV3 đã chạy, giữ nguyên dữ liệu và model.

Chạy bằng Python có numpy/pandas. Script không đọc test, không huấn luyện
và không đề xuất thay nhãn tự động. Các bảng cấu trúc không phải nguyên nhân
ngữ nghĩa đã được xác nhận.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import unicodedata
import zipfile

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import absa_pipeline as base
import absa_advanced as advanced
from analyze_phobert_oof import best_cut_on_same_data, label_f1

FOCUS = ['vi_tri_che', 'gia_tri_che', 'tien_nghi_khen', 'tien_nghi_che']
NEW_MODEL = 'pair_phobert_v2_rdrop_avg_cv3_v1'
OLD_MODEL = 'pair_base256_vncore_tienich'
EXPECTED_TRAIN = '665b581d11c5cb59eb5b3e6e730660fdd28567c64392f2e288e375dd082bd95e'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_oof(path, model, raw):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP lỗi CRC.')
        prefix = model + '/'
        run = json.loads(z.read(prefix + 'run.json'))
        if run['labels'] != base.LABELS or run['n_splits'] != 3:
            raise ValueError('Sai thứ tự nhãn hoặc số fold.')
        splits = [json.loads(z.read(prefix + f'fold_{i}/split.json')) for i in range(3)]
        dev_ids = {rid for s in splits for rid in s['oof_ids']}
        if not dev_ids <= set(raw.id):
            raise ValueError('Không tìm thấy ID đã lưu trong train.')
        dev = raw[raw.id.isin(dev_ids)].reset_index(drop=True)
        hold = raw[~raw.id.isin(dev_ids)].reset_index(drop=True)
        if (advanced.signature(dev) != run['dev_hash'] or
                advanced.signature(hold) != run['holdout_hash']):
            raise ValueError('Hash nội dung, nhãn hoặc thứ tự dữ liệu không khớp.')
        p = advanced.check_probabilities(np.load(io.BytesIO(z.read(prefix + 'oof.npy')),
                                                     allow_pickle=False), len(dev))
        index = dict(zip(dev.id, range(len(dev))))
        fold = np.full(len(dev), -1, dtype=int)
        seen = np.zeros(len(dev), dtype=int)
        for i, s in enumerate(splits):
            tr, va = s['train_ids'], s['oof_ids']
            if (len(tr) != len(set(tr)) or len(va) != len(set(va)) or
                    set(tr) & set(va) or set(tr) | set(va) != dev_ids):
                raise ValueError('Split có trùng, thiếu hoặc rò rỉ ID.')
            positions = [index[rid] for rid in va]
            saved = advanced.check_probabilities(np.load(io.BytesIO(z.read(
                prefix + f'fold_{i}/oof.npy')), allow_pickle=False), len(va))
            if not np.allclose(saved, p[positions], rtol=0, atol=1e-7):
                raise ValueError('OOF tổng không khớp OOF từng fold.')
            seen[positions] += 1
            fold[positions] = i + 1
        if not np.all(seen == 1):
            raise ValueError('Mỗi review phải có đúng một dự đoán OOF.')
    return run, dev, p, fold


def full_labels(row):
    return ', '.join(label for label, value in zip(base.LABELS, row) if value)


def save_csv(output, name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / name, index=False, encoding='utf-8-sig')
    return frame


def analyze(args):
    source_hash = sha(args.data)
    if source_hash != EXPECTED_TRAIN:
        raise ValueError('Train khác bản gốc đã dùng cho run này. Dừng để tránh ghép sai.')
    # Không cho ghi bất cứ kết quả nào trong thư mục dữ liệu gốc.
    output = args.out.resolve()
    protected = args.data.resolve().parent.parent
    if output.is_relative_to(protected):
        raise ValueError('OUT phải nằm ngoài toàn bộ thư mục dataset gốc.')
    raw = pd.read_csv(args.data, dtype={'id': str}, keep_default_na=False)
    if raw.id.duplicated().any() or not raw[base.LABELS].isin([0, 1]).all().all():
        raise ValueError('ID hoặc nhãn không hợp lệ.')
    raw['clean'] = raw.text.map(base.normalize)
    new_run, dev, p, fold = load_oof(args.new_zip, NEW_MODEL, raw)
    old_run, old_dev, old_p, old_fold = load_oof(args.old_zip, OLD_MODEL, raw)
    for key in ['labels', 'dev_hash', 'holdout_hash', 'aspects']:
        if new_run[key] != old_run[key]:
            raise ValueError(f'Hai run khác {key}.')
    if not dev.id.equals(old_dev.id) or not np.array_equal(fold, old_fold):
        raise ValueError('Hai run không cùng thứ tự hoặc split.')
    y = dev[base.LABELS].to_numpy(dtype=int)
    pred, old_pred = base.binary_predictions(p, .5), base.binary_predictions(old_p, .5)
    structure, pairs, mixed, cuts = [], [], [], []
    for j, label in enumerate(base.LABELS):
        if label.endswith('_nhac'):
            continue
        f1, tp, fp, fn = label_f1(y[:, j], pred[:, j])
        best_f1, best_cut = best_cut_on_same_data(y[:, j], p[:, j])
        cuts.append({'nhan': label, 'F1_05': f1,
                     'F1_toi_uu_chinh_ngay_tren_OOF': best_f1,
                     'du_dia_nguong_cung_OOF': best_f1 - f1,
                     'nguong_chan_doan_chua_xac_nhan': best_cut})
        if label not in FOCUS:
            continue
        start = j // 3 * 3
        opposite = start + (2 if j % 3 == 1 else 1)
        missed = (y[:, j] == 1) & (pred[:, j] == 0)
        false = (y[:, j] == 0) & (pred[:, j] == 1)
        errors = missed | false
        omitted = missed & (pred[:, start] == 0)
        wrong_polarity = missed & (pred[:, opposite] == 1)
        mention_only = missed & (pred[:, start] == 1) & (pred[:, opposite] == 0)
        if int(omitted.sum() + wrong_polarity.sum() + mention_only.sum()) != fn:
            raise ValueError('Phân loại FN không phủ hết hoặc chồng lấn.')
        confident = (missed & (p[:, j] < .1)) | (false & (p[:, j] > .9))
        near = errors & (p[:, j] >= .45) & (p[:, j] <= .55)
        structure.append({
            'nhan': label, 'so_mau_duong': int(y[:, j].sum()), 'TP': tp,
            'bo_sot_FN': fn, 'bao_nham_FP': fp, 'F1': f1,
            'FN_khong_du_doan_khia_canh': int(omitted.sum()),
            'FN_du_doan_sac_thai_doi_lap': int(wrong_polarity.sum()),
            'FN_chi_du_doan_nhac': int(mention_only.sum()),
            'loi_tu_tin_cao': int(confident.sum()), 'loi_sat_nguong_045_055': int(near.sum()),
            'FP_gold_khong_nhac_khia_canh': int((false & (y[:, start] == 0)).sum()),
            'FP_gold_co_sac_thai_doi_lap': int((false & (y[:, opposite] == 1)).sum())})
        for both in [False, True]:
            group = (y[:, j] == 1) & (y[:, opposite] == int(both))
            support = int(group.sum())
            missed_new = int((group & (pred[:, j] == 0)).sum())
            missed_old = int((group & (old_pred[:, j] == 0)).sum())
            mixed.append({'nhan': label, 'gold_co_ca_khen_va_che': both,
                          'so_mau_duong': support, 'bo_sot_cu': missed_old,
                          'bo_sot_moi': missed_new,
                          'recall_cu': 1 - missed_old / support if support else None,
                          'recall_moi': 1 - missed_new / support if support else None})
        for i in np.flatnonzero(errors):
            old_wrong = old_pred[i, j] != y[i, j]
            kind = ('khong_du_doan_khia_canh' if omitted[i] else
                    'du_doan_sac_thai_doi_lap' if wrong_polarity[i] else
                    'chi_du_doan_nhac') if missed[i] else ''
            pairs.append({'id': dev.id.iloc[i], 'fold_validation': int(fold[i]),
                'nhan': label, 'nhan_goc': int(y[i, j]),
                'loai_loi': 'Bỏ sót' if missed[i] else 'Báo nhầm',
                'nhom_so_voi_cu': 'ca_hai_sai' if old_wrong else 'lam_sai_them',
                'xac_suat_cu': float(old_p[i, j]), 'xac_suat_moi': float(p[i, j]),
                'FN_cau_truc': kind, 'sai_tu_tin_cao': bool(confident[i]),
                'sat_nguong_045_055': bool(near[i]),
                'gold_co_sac_thai_doi_lap': bool(y[i, opposite]),
                'nhan_goc_day_du': full_labels(y[i]),
                'du_doan_moi_day_du': full_labels(pred[i]),
                'so_tu_cach_boi_khoang_trang_khong_phai_token': len(dev.text.iloc[i].split()),
                'text': dev.text.iloc[i]})
    errors = pd.DataFrame(pairs)
    if errors.duplicated(['id', 'nhan']).any():
        raise ValueError('Cặp lỗi bị trùng.')

    # Nhận xét cũ chỉ dùng lại khi nguyên văn review và nhãn gốc khớp.
    legacy = pd.read_csv(args.legacy, keep_default_na=False)
    old_notes = {}
    for _, row in legacy.iterrows():
        key = (row.id, row.nhan_dang_xet)
        if key in old_notes:
            raise ValueError('Nhận xét cũ có cặp ID/nhãn trùng.')
        old_notes[key] = row
    notes = json.loads(args.notes.read_text(encoding='utf-8'))
    new_notes = {(r['id'], r['nhan']): r for r in notes}
    if len(new_notes) != len(notes):
        raise ValueError('Nhận xét mới có cặp ID/nhãn trùng.')
    reviewed = []
    error_keys = set(zip(errors.id, errors.nhan))
    if not set(new_notes) <= error_keys:
        raise ValueError('Một nhận xét mới không thuộc tập lỗi hiện tại.')
    for _, row in errors.iterrows():
        key = (row.id, row.nhan)
        note = new_notes.get(key)
        previous = old_notes.get(key)
        if previous is not None:
            if previous.text != row.text or int(previous.nhan_goc) != row.nhan_goc:
                raise ValueError('Nhận xét cũ không khớp dữ liệu gốc.')
        if note is None and previous is None:
            continue
        if note is not None:
            if base.normalize(note['bang_chung']) not in base.normalize(row.text):
                raise ValueError(f'Trích đoạn không khớp: {key}: {note["bang_chung"]}')
            detail = {'nhom_doc_mau': note['nhom'], 'bang_chung': note['bang_chung'],
                      'nhan_xet': note['nhan_xet'],
                      'can_doi_chieu_quy_uoc': note['can_doi_chieu_quy_uoc'],
                      'nguon_nhan_xet': args.notes.name}
        else:
            detail = {'nhom_doc_mau': previous.nhom_nguyen_nhan,
                      'bang_chung': previous.cau_bang_chung, 'nhan_xet': previous.nhan_xet,
                      'can_doi_chieu_quy_uoc': 'chua_phan_loai_lai',
                      'nguon_nhan_xet': str(args.legacy)}
        reviewed.append({**row.to_dict(), **detail,
                         'tinh_chat': 'nhan_xet_chan_doan_khong_phai_nhan_train_moi'})

    # Đếm theo nhóm khen/chê cho toàn bộ mẫu dương, không chỉ các review sai.
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output, 'cau_truc_loi_4_nhan.csv', structure)
    save_csv(output, 'recall_khi_co_ca_khen_va_che.csv', mixed)
    save_csv(output, 'du_dia_nguong_14_nhan.csv', cuts)
    errors.to_csv(output / 'oof_613_cap_loi_hien_tai.csv', index=False, encoding='utf-8-sig')
    save_csv(output, 'oof_mau_da_doc_va_doi_chieu.csv', reviewed)
    selected = [r for r in reviewed if r['nguon_nhan_xet'] == args.notes.name]
    save_csv(output, 'oof_mau_tieu_bieu_moi.csv', selected)
    accented = dev.clean.map(lambda text: any(unicodedata.combining(c) for c in
        unicodedata.normalize('NFD', text)) or 'đ' in text.lower()).to_numpy()
    text_groups = []
    for label in FOCUS:
        j = base.LABELS.index(label)
        for has_accents in [False, True]:
            mask = accented == has_accents
            f1, tp, fp, fn = label_f1(y[mask, j], pred[mask, j])
            text_groups.append({'nhan': label, 'co_ky_tu_mang_dau': has_accents,
                'n_review': int(mask.sum()), 'so_mau_duong': tp + fn,
                'TP': tp, 'FN': fn, 'FP': fp, 'F1': f1})
    save_csv(output, 'doi_chieu_van_ban_khong_dau.csv', text_groups)
    total_confident = sum(r['loi_tu_tin_cao'] for r in structure)
    total_near = sum(r['loi_sat_nguong_045_055'] for r in structure)
    optimistic = float(np.mean([r['F1_toi_uu_chinh_ngay_tren_OOF'] for r in cuts]))
    focus_positions = [base.LABELS.index(label) for label in FOCUS]
    old_wrong = old_pred[:, focus_positions] != y[:, focus_positions]
    new_wrong = pred[:, focus_positions] != y[:, focus_positions]
    summary = {
        'n_dev': len(dev), 'OOF_F1_05': base.main_f1(y, pred),
        'old_OOF_F1_05': base.main_f1(y, old_pred),
        'focus_labels': FOCUS, 'n_error_pairs_current': len(errors),
        'n_distinct_reviews_current': int(errors.id.nunique()),
        'shared_errors': int(errors.nhom_so_voi_cu.eq('ca_hai_sai').sum()),
        'new_errors': int(errors.nhom_so_voi_cu.eq('lam_sai_them').sum()),
        'old_focus_error_pairs': int(old_wrong.sum()),
        'old_errors_fixed': int((old_wrong & ~new_wrong).sum()),
        'n_confident_error_pairs': total_confident,
        'n_near_threshold_error_pairs': total_near,
        'n_reviewed_pairs': len(reviewed), 'n_new_review_notes': len(selected),
        'n_current_errors_with_legacy_notes': sum(
            (row.id, row.nhan) in old_notes for _, row in errors.iterrows()),
        'OOF_optimistic_best_independent_scalar_thresholds': optimistic,
        'train_sha256_before': source_hash, 'train_sha256_after': sha(args.data),
        'new_archive_sha256': sha(args.new_zip), 'old_archive_sha256': sha(args.old_zip),
        'review_notes_sha256': sha(args.notes), 'legacy_notes_sha256': sha(args.legacy),
        'analysis_source_sha256': sha(Path(__file__)),
        'read_test': False, 'trained_model': False, 'changed_training_labels': False,
        'limitations': [
            'Các nhóm cấu trúc được đếm tự động; không chứng minh nguyên nhân ngữ nghĩa.',
            'Mẫu đọc có chọn lọc, không phải mẫu ngẫu nhiên; không suy rộng tỷ lệ nguyên nhân cho mọi lỗi.',
            'Cao tự tin: FN có p<0.1 hoặc FP có p>0.9; sát ngưỡng: 0.45<=p<=0.55.',
            'Không tính lại token mới: chưa xác nhận review nào thực sự bị cắt với tokenizer base-v2.',
            'Nhóm văn bản không dấu chỉ kiểm tra ký tự; mẫu dương ít và không chứng minh nguyên nhân tiền xử lý.',
            'Ngưỡng tối ưu được chọn và chấm ngay trên cùng OOF, là số chẩn đoán lạc quan.',
            'Không đọc nội dung holdout hoặc test để chọn hướng sửa; holdout nội bộ đã được dùng nhiều lần.',
            'Gold vẫn là nhãn giáo viên gốc, kể cả ba review từng được patch trong bản sao train.']}
    if summary['train_sha256_after'] != source_hash:
        raise RuntimeError('Dữ liệu nguồn thay đổi trong lúc phân tích.')
    (output / 'tong_hop_chan_doan.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(pd.DataFrame(structure).to_string(index=False))
    print(pd.DataFrame(mixed).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('Data_ABSA_forStudent/Data/train.csv'))
    parser.add_argument('--new-zip', type=Path,
        default=Path('ket_qua_phobert_v2_cv3/oof_phobert_v2_rdrop_cv3_v1.zip'))
    parser.add_argument('--old-zip', type=Path, default=Path('oof_tham_chieu_tien_ich_v1.zip'))
    parser.add_argument('--legacy', type=Path,
        default=Path('phan_tich_oof_tien_ich_v1/oof_mau_da_doi_chieu.csv'))
    parser.add_argument('--notes', type=Path, default=Path('oof_review_notes_cv3_v1.json'))
    parser.add_argument('--out', type=Path,
        default=Path('phan_tich_phobert_v2_cv3/chan_doan_loi_v1'))
    analyze(parser.parse_args())
