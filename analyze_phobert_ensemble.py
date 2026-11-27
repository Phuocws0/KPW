"""So sánh cách ghép dự đoán đã lưu bằng ABSA-F1 của đề."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from absa_advanced import check_probabilities, signature
from absa_pipeline import LABELS, binary_predictions, dump_json, main_f1, normalize


ROOT = Path(__file__).resolve().parent
CLEAN_RUN = ROOT / 'ket_qua_evidence_data500_clean_v2_v1/ket_qua_evidence_data500_clean_v2_v1'
CLEAN = CLEAN_RUN / 'pair_phobert_v2_rdrop_evidence_data500_clean_v2_v1/fold_0'
CLS = (ROOT / 'ket_qua_phobert_v2_cv3/oof_phobert_v2_rdrop_cv3_v1'
       / 'pair_phobert_v2_rdrop_avg_cv3_v1')
EVIDENCE = (ROOT / 'ket_qua_evidence_data500_cv3_v1/ket_qua_evidence_data500_cv3_v1'
            / 'pair_phobert_v2_rdrop_evidence_data500_cv3_v1')
FOCUS = ROOT / 'ket_qua_phobert_base_v2_focus_fold1_v1'
LARGE = ROOT / 'ket_qua_phobert_large_data500_fold1_v1'
SENTIMENTS = [i for i, label in enumerate(LABELS) if not label.endswith('_nhac')]
THRESHOLDS = (.5, .45, .55, .4, .6)


def read_split(directory):
    return json.loads((directory / 'split.json').read_text())


def read_ordered(file, split, ids):
    old = pd.Index(split['oof_ids'])
    take = old.get_indexer(ids)
    if len(old) != len(ids) or (take < 0).any():
        raise ValueError(f'Không khớp review validation trong {file}.')
    return check_probabilities(np.load(file, allow_pickle=False), len(old))[take]


def fit_choice(truth, values):
    learned = {}
    for label in SENTIMENTS:
        y = truth[:, label]
        best = -1.
        for name, prob in values.items():
            for threshold in THRESHOLDS:
                p = prob[:, label] >= threshold
                f1 = 2 * (y & p).sum() / max(1, y.sum() + p.sum())
                if f1 > best:
                    learned[label] = (name, threshold)
                    best = f1
    return learned


def apply_choice(values, learned):
    output = binary_predictions(next(iter(values.values()))).astype(bool)
    for j, (name, threshold) in learned.items():
        output[:, j] = values[name][:, j] >= threshold
    triplets = output.reshape(-1, 7, 3)
    triplets[:, :, 0] |= triplets[:, :, 1] | triplets[:, :, 2]
    return output


def fold_one(frame):
    ids = read_split(CLEAN)['oof_ids']
    y = frame.set_index('id').loc[ids, LABELS].to_numpy(dtype=bool)
    dirs = {'base_v2_clean': CLEAN, 'base_v2_cls': CLS / 'fold_0', 'base_v2_evidence500': EVIDENCE / 'fold_0',
            'base_v2_focus': FOCUS, 'phobert_large': LARGE}
    values = {name: read_ordered(p / 'oof.npy', read_split(p), ids) for name, p in dirs.items()}
    values['vit5_base'] = read_ordered(ROOT / 'vit5_fold1_label_probabilities.npy',
                                      json.loads((ROOT / 'vit5_fold1_split.json').read_text()), ids)
    base = values['base_v2_clean']
    if not np.isclose(main_f1(y, binary_predictions(base)), .8918608524183185, atol=1e-12, rtol=0):
        raise ValueError('Điểm mốc trên fold 1 không khớp.')
    pho = np.mean([p for k, p in values.items() if k != 'vit5_base'], axis=0)
    all_models = np.mean(list(values.values()), axis=0)
    fixed = {'base_v2_clean': base, 'trung_binh_cac_ban_phobert': pho, 'trung_binh_6_model': all_models,
             'base_v2_ghep_voi_trung_binh_phobert': .5 * (base + pho)}
    for name, prob in values.items():
        if name != 'base_v2_clean':
            fixed[f'base_v2_ghep_{name}'] = .5 * (base + prob)
    local = np.empty_like(y)
    rng = np.random.default_rng(42)
    for test in np.array_split(rng.permutation(len(y)), 5):
        fit = np.ones(len(y), dtype=bool)
        fit[test] = False
        learned = fit_choice(y[fit], {name: p[fit] for name, p in fixed.items()})
        local[test] = apply_choice({name: p[test] for name, p in fixed.items()}, learned)
    return {'n_validation': len(y), 'model_don_nguong_05': {k: main_f1(y, binary_predictions(p)) for k, p in values.items()},
            'ghep_co_dinh_nguong_05': {k: main_f1(y, binary_predictions(p)) for k, p in fixed.items()},
            'chon_cach_ghep_va_nguong_tren_phan_khac': main_f1(y, local),
            'pham_vi': 'Chia lại cùng fold 1 để thăm dò; đây vẫn là tập đã dùng để chọn hướng.'}


def saved_holdout(frame):
    splits = [read_split(CLS / f'fold_{i}') for i in range(3)]
    dev_ids = {rid for sp in splits for rid in sp['oof_ids']}
    parts = frame.id.isin(dev_ids)
    dev, holdout = frame.loc[parts].reset_index(drop=True), frame.loc[~parts].reset_index(drop=True)
    fit_prob, held_prob = {}, {}
    for name, run in (('base_v2_cls', CLS), ('base_v2_evidence500', EVIDENCE)):
        record = json.loads((run / 'run.json').read_text())
        if signature(dev) != record['dev_hash'] or signature(holdout) != record['holdout_hash']:
            raise ValueError(f'Sai dev hoặc holdout đã lưu cho {name}.')
        fit_prob[name] = check_probabilities(np.load(run / 'oof.npy', allow_pickle=False), len(dev))
        held_prob[name] = check_probabilities(np.load(run / 'holdout.npy', allow_pickle=False), len(holdout))
        for i in range(3):
            folder = run / f'fold_{i}'
            index = pd.Index(dev.id).get_indexer(read_split(folder)['oof_ids'])
            if (index < 0).any() or not np.allclose(fit_prob[name][index], np.load(folder / 'oof.npy'), rtol=0, atol=1e-7):
                raise ValueError(f'OOF không đúng thứ tự trong {folder}.')
    for pool in (fit_prob, held_prob):
        pool['trung_binh_50_50'] = .5 * (pool['base_v2_cls'] + pool['base_v2_evidence500'])
    y = holdout[LABELS].to_numpy(dtype=bool)
    learned = fit_choice(dev[LABELS].to_numpy(dtype=bool), fit_prob)
    return {'n_oof_chon': len(dev), 'n_holdout': len(holdout),
            'holdout_nguong_05': {name: main_f1(y, binary_predictions(p)) for name, p in held_prob.items()},
            'holdout_sau_khi_chon_tren_oof': main_f1(y, apply_choice(held_prob, learned)),
            'pham_vi': 'Hai bản có đủ OOF CV3 và dự đoán holdout. Khác nhóm model thử trên fold 1.'}


if __name__ == '__main__':
    frame = pd.read_csv(ROOT / 'Data_ABSA_forStudent/Data/train.csv', dtype={'id': str}, keep_default_na=False)
    frame['clean'] = frame.text.map(normalize)
    report = {'fold_1': fold_one(frame), 'doi_chieu_holdout_cv3': saved_holdout(frame)}
    out = FOCUS / 'thu_ensemble_va_nguong.json'
    dump_json(out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
