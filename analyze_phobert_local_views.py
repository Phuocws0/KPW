"""Thử đọc thêm các đoạn review bằng checkpoint PhoBERT đã có."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from absa_advanced import Segmenter, check_probabilities, signature
from absa_evidence_head import RobertaForPairEvidence
from absa_pair_v2_rdrop import ASPECT_TEXTS
from absa_pipeline import ASPECTS, LABELS, binary_predictions, dump_json, main_f1, normalize


ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'ket_qua_evidence_data500_clean_v2_v1/ket_qua_evidence_data500_clean_v2_v1'
FOLD = RUN / 'pair_phobert_v2_rdrop_evidence_data500_clean_v2_v1/fold_0'
FOCUS = ('vi_tri_che', 'tien_nghi_khen', 'tien_nghi_che', 'gia_tri_che')
LOC = re.compile(r'\b(vi tri|gan bien|sat bien|xa bien|trung tam|hoi xa|kho tim|kho den|hem vao|duong vao|loi vao|duong xa|di bo|di lai|xung quanh|ben canh|doi dien|khoang cach)\b')
FAC = re.compile(r'\b(ho boi|be boi|wifi|wi.fi|thang may|gym|phong tap|spa|bai (?:giu|dau|do) xe|xe dua don|khu vui choi|khuon vien|tien nghi|tien ich|tour tham quan)\b')
FEE = re.compile(r'\b(phu thu|thu them|tinh them|tinh phi|mat phi|khong mien phi|hoan tien|tra them|dat coc|tien coc|gia phong|tien phong|khong dang tien|khong xung dang)\b')
FOOD = re.compile(r'\b(buffet|nha hang|bua sang|an trua|an toi|set an|mon an|do an|nuoc uong|menu)\b')
PRICE = re.compile(r'\b(gia|dat|re|tien|phi)\b')


def folded(text):
    text = unicodedata.normalize('NFD', text.lower().replace('đ', 'd'))
    return ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')


def collect_views(texts):
    pairs, food_only = [], []
    detectors = {2: LOC, 4: FEE, 6: FAC}
    pattern = r'(?<=[.!?;])\s+|\n+|\s+(?=(?:tuy nhiên|nhưng|bù lại|có điều|điểm trừ|tiếc là)\b)'
    for i, text in enumerate(texts):
        parts = [piece.strip() for piece in re.split(pattern, text, flags=re.I) if piece.strip()]
        normal = [folded(p) for p in parts]
        food_only.append(any(FOOD.search(p) and PRICE.search(p) for p in normal)
                         and not any(FEE.search(p) for p in normal))
        if len(parts) < 2:
            continue
        for aspect, detector in detectors.items():
            found = [piece for piece, key in zip(parts, normal) if len(piece) >= 12 and detector.search(key)]
            pairs.extend((i, aspect, piece) for piece in dict.fromkeys(found))
    return pairs, np.array(food_only, dtype=bool)


def predict_views(model_dir, pairs, segmenter, n_reviews):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model, info = RobertaForPairEvidence.from_pretrained(model_dir, local_files_only=True, output_loading_info=True)
    if model.config.kpw_head != 'polarity_evidence_v1' or info['missing_keys'] or info['mismatched_keys']:
        raise ValueError('Checkpoint đầu đọc PhoBERT không khớp.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()
    aspects = segmenter(ASPECT_TEXTS)
    unique = list(dict.fromkeys(text for _, _, text in pairs))
    segmented = dict(zip(unique, segmenter(unique)))
    by_length = sorted(pairs, key=lambda row: len(segmented[row[2]]) + len(aspects[row[1]]))
    best = np.full((n_reviews, len(ASPECTS), 3), -1., dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(by_length), 16):
            group = by_length[start:start+16]
            encoded = tokenizer([segmented[t] for _, _, t in group],
                                text_pair=[aspects[a] for _, a, _ in group], padding=True,
                                truncation='only_first', max_length=256,
                                return_special_tokens_mask=True, return_tensors='pt').to(device)
            values = torch.sigmoid(model(**encoded).logits.float()).cpu().numpy()
            for (i, a, _), probabilities in zip(group, values):
                best[i, a] = np.maximum(best[i, a], probabilities)
    return best.reshape(n_reviews, len(LABELS))


def counts(actual, predicted):
    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    return {'F1': 2 * tp / max(1, 2 * tp + fp + fn), 'bo_sot': fn, 'bao_nham': fp}


def evaluate(truth, whole, local, food_only):
    labels = [LABELS.index(name) for name in FOCUS]
    candidates = {}
    for j in labels:
        a, b = whole[:, j], local[:, j]
        has_view = b >= 0
        values = {'base': a, 'trung_binh_50': np.where(has_view, .5 * a + .5 * b, a),
                  'bo_sung_doan_ro': np.where(b >= .90, np.maximum(a, b), a)}
        if LABELS[j] == 'gia_tri_che':
            values['giam_nham_gia_do_an'] = np.where(food_only, .5 * a, values['bo_sung_doan_ro'])
        candidates[j] = values

    pred = binary_predictions(whole).astype(bool)
    result = pred.copy()
    choices = {LABELS[j]: [] for j in labels}
    # Chọn cách ghép trên phần còn lại, mỗi review chỉ chấm bằng cách đã chọn cho phần đó.
    rng = np.random.default_rng(42)
    for check in np.array_split(rng.permutation(len(truth)), 5):
        dev = np.ones(len(truth), dtype=bool)
        dev[check] = False
        for j in labels:
            actual = truth[dev, j]

            def f1(choice):
                test = candidates[j][choice][dev] >= .5
                return 2 * (actual & test).sum() / max(1, actual.sum() + test.sum())

            winner = max(candidates[j], key=f1)
            choices[LABELS[j]].append(winner)
            result[check, j] = candidates[j][winner][check] >= .5

    return {'base_v2_f1': main_f1(truth, pred), 'thu_chia_5_phan_f1': main_f1(truth, result),
            'n_validation': len(truth), 'nhan': {LABELS[j]: {
                'base': counts(truth[:,j], pred[:,j]), 'thu_chia_5_phan': counts(truth[:,j], result[:,j]),
                'so_review_co_doan_loc': int((local[:,j]>=0).sum()), 'cach_chon_tung_phan': choices[LABELS[j]],
                'du_dia_tung_cach_tren_cung_fold': {name: counts(truth[:,j], value>=.5)
                                                     for name,value in candidates[j].items()},
            } for j in labels}, 'pham_vi': 'Thăm dò trên validation fold 1. Chưa kiểm tra holdout.'}


def evaluate_holdout(frame, split, segmenter):
    dev_ids = set(split['train_ids']) | set(split['oof_ids'])
    holdout = frame.loc[~frame.id.isin(dev_ids)].reset_index(drop=True).copy()
    holdout['clean'] = holdout.text.map(normalize)
    expected = json.loads((RUN / 'data_manifest.json').read_text())['holdout_hash']
    if len(holdout) != 938 or signature(holdout) != expected:
        raise ValueError('Holdout khác tập đã tách ban đầu.')
    texts = holdout.text.tolist()
    y = holdout[LABELS].to_numpy(dtype=bool)
    selected = [(LABELS.index('gia_tri_che'), 4), (LABELS.index('tien_nghi_khen'), 6)]
    pairs, _ = collect_views(texts)
    local = [item for item in pairs if item[1] in (4, 6)]
    whole = [(i, a, text) for i, text in enumerate(texts) for _, a in selected]
    print(f'Chấm {len(holdout)} review holdout, {len(whole)} cặp gốc và {len(local)} đoạn.', flush=True)
    before = predict_views(FOLD / 'model', whole, segmenter, len(holdout))
    extra = predict_views(FOLD / 'model', local, segmenter, len(holdout))
    report = {'n_holdout': len(holdout), 'quy_tac_khoa': 'Bổ sung dự đoán dương nếu đoạn có xác suất >= 0.90.', 'nhan': {}}
    for j, _ in selected:
        baseline = before[:, j] >= .50
        updated = baseline | (extra[:, j] >= .90)
        report['nhan'][LABELS[j]] = {
            'base': counts(y[:, j], baseline), 'doc_them_doan': counts(y[:, j], updated),
            'so_duong': int(y[:, j].sum()), 'so_review_co_doan': int((extra[:, j] >= 0).sum()),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--holdout', action='store_true', help='Đối chiếu hai nhãn với quy tắc đã khóa.')
    args = parser.parse_args()
    split = json.loads((FOLD / 'split.json').read_text())
    source = pd.read_csv(ROOT / 'Data_ABSA_forStudent/Data/train.csv', keep_default_na=False)
    vncore = ROOT / '.kaggle-phobert-large/assets/vncorenlp'
    segmenter = Segmenter({'segmenter': 'vncorenlp', 'vncorenlp_dir': str(vncore)})
    output = ROOT / 'ket_qua_phobert_base_v2_focus_fold1_v1'
    if args.holdout:
        report = evaluate_holdout(source, split, segmenter)
        dump_json(output / 'thu_doc_them_doan_review_holdout.json', report)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return
    frame = source.set_index('id').loc[split['oof_ids']]
    truth = frame[LABELS].to_numpy(dtype=bool)
    whole = check_probabilities(np.load(FOLD / 'oof.npy', allow_pickle=False), len(frame))
    if not np.isclose(main_f1(truth, binary_predictions(whole)), .8918608524183185):
        raise ValueError('Sai thứ tự validation mốc.')
    pairs, food_only = collect_views(frame.text.tolist())
    print(f'{len(pairs)} đoạn–khía cạnh trên {len(set(i for i, _, _ in pairs))} review.', flush=True)
    scores = predict_views(FOLD / 'model', pairs, segmenter, len(frame))
    report = evaluate(truth, whole, scores, food_only)
    dump_json(output / 'thu_doc_them_doan_review.json', report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
