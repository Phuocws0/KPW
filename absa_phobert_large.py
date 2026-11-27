"""Train và đối chiếu PhoBERT Large trên fold 1."""

import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd

import absa_advanced as advanced
import absa_pair_evidence_data500 as evidence
import absa_pipeline as base
from absa_pair_v2_rdrop import label_scores


def compare_holdout(data, folder, cfg, segmenter, predict_model, split, inputs):
    held = evidence.read_train(data / 'holdout.csv')
    actual = held[base.LABELS].to_numpy(dtype=bool)
    if (len(held) != 938 or set(held.id) & set(split['train_ids'] + split['oof_ids'])
            or advanced.signature(held) != inputs['holdout_hash']):
        raise ValueError('Holdout khác bản đã khóa.')
    baseline = advanced.check_probabilities(np.load(data / 'base_v2_holdout.npy', allow_pickle=False), len(held))
    before = base.binary_predictions(baseline)
    baseline_f1 = base.main_f1(actual, before)
    if not np.isclose(baseline_f1, inputs['baseline_holdout_f1'], atol=1e-12, rtol=0):
        raise ValueError('Mốc holdout không khớp thứ tự.')
    print(f'Đang chấm riêng {len(held)} review holdout.', flush=True)
    predicted = predict_model(folder / 'model', held.clean, cfg, segmenter)
    new = base.binary_predictions(predicted)
    value = base.main_f1(actual, new)
    rng = np.random.default_rng(42)
    changes = []
    for _ in range(500):
        ids = rng.integers(len(held), size=len(held))
        changes.append(base.main_f1(actual[ids], new[ids]) - base.main_f1(actual[ids], before[ids]))
    comparison = {'n_review': len(held), 'base_v2_f1': baseline_f1, 'new_f1': value, 'delta': value - baseline_f1,
                  'paired_delta_ci95': np.quantile(changes, [.025, .975]).tolist()}
    base.dump_json(folder / 'bao_cao_holdout.json', {**comparison,
                   'base_v2_label_scores': label_scores(actual, baseline),
                   'new_label_scores': label_scores(actual, predicted)})
    base.dump_json(folder / 'holdout_ids.json', held.id.tolist())
    advanced.save_array(folder / 'holdout.npy', predicted)
    return comparison


def run_fold(data, output, *, fit_model=evidence.fit, predict_model=evidence.predict,
             variant='large', config_updates=None):
    data, output = Path(data).resolve(), Path(output).resolve()
    folder = output / 'fold_1'
    folder.mkdir(parents=True, exist_ok=True)
    split = json.loads((data / 'split.json').read_text())
    inputs = json.loads((data / 'kpw_large_inputs.json').read_text())
    original = evidence.read_train(data / 'official_fold1.csv').set_index('id', drop=False)
    train_ids, validation_ids = split['train_ids'], split['oof_ids']
    if (len(train_ids) != 2500 or len(validation_ids) != 1250
            or len(set(train_ids + validation_ids)) != 3750
            or set(original.index) != set(train_ids + validation_ids)):
        raise ValueError('Dữ liệu không khớp split fold 1.')
    official_train = original.loc[train_ids].reset_index(drop=True)
    valid = original.loc[validation_ids].reset_index(drop=True)
    extra = evidence.read_train(data / 'data500_clean_v2.csv')
    if (len(extra) != 500 or extra.id.tolist() != split['extra_ids']
            or extra.clean.duplicated().any() or set(extra.id) & set(original.index)
            or set(extra.clean) & set(original.clean)):
        raise ValueError('Data500 khác mốc đối chứng hoặc trùng review gốc.')
    train = pd.concat([official_train, extra], ignore_index=True)
    model_name = inputs.get('model_name', 'vinai/phobert-large')
    revision = inputs.get('revision') or inputs['large_revision']
    local_model = data / model_name.rsplit('/', 1)[-1]
    cfg = {
        'seed': 42,
        'model_name': str(local_model) if local_model.is_dir() else model_name,
        'revision': None if local_model.is_dir() else revision,
        'segmenter': 'vncorenlp', 'vncorenlp_dir': str(data / 'vncorenlp'),
        'max_length': 256, 'batch_size': 2, 'gradient_accumulation_steps': 8,
        'eval_batch_size': 8, 'epochs': 4, 'learning_rate': 2e-5,
        'rdrop_alpha': 1., 'average_last_two': True, 'weighted_loss': False,
    }
    cfg.update(config_updates or {})
    baseline = advanced.check_probabilities(np.load(data / 'phobert_fold1.npy', allow_pickle=False), len(valid))
    truth = valid[base.LABELS].to_numpy(dtype=bool)
    before = base.binary_predictions(baseline)
    baseline_f1 = base.main_f1(truth, before)
    if not np.isclose(baseline_f1, inputs['baseline_f1'], rtol=0, atol=1e-12):
        raise ValueError('Điểm PhoBERT Base v2 không khớp fold đã lưu.')
    advanced.lock_json(folder / 'split.json', {'train_ids': train_ids, 'oof_ids': validation_ids,
                                               'extra_ids': extra.id.tolist()})
    print(f'{len(train)} review train ({len(official_train)} gốc + {len(extra)} Data500) · '
          f'{len(valid)} validation · Base v2 {baseline_f1:.6f}', flush=True)
    segmenter = advanced.Segmenter(cfg)
    fit = fit_model(train, folder, cfg, segmenter)
    values = predict_model(folder / 'model', valid.clean, cfg, segmenter)
    advanced.save_array(folder / 'oof.npy', values)
    prediction = base.binary_predictions(values)
    f1 = base.main_f1(truth, prediction)

    score = base.load_scorer(data / 'score_absa.py')
    submitted = pd.DataFrame(prediction, columns=base.LABELS)
    submitted.insert(0, 'id', valid.id.to_numpy())
    scored = score.report(valid[['id', *base.LABELS]], submitted, n_boot=500)
    if not np.isclose(scored['ABSA_F1'], f1, rtol=0, atol=1e-12):
        raise ValueError('Điểm tính từ xác suất khác điểm của code chấm.')
    base.dump_json(folder / 'cham_theo_de.json', scored)

    focus, mixed = evidence.compare_slice(valid, baseline, values, [], folder)
    label_report = pd.DataFrame(label_scores(truth, baseline)).merge(
        pd.DataFrame(label_scores(truth, values)), on='nhan', suffixes=('_base_v2', f'_{variant}'))
    label_report.to_csv(folder / 'so_sanh_14_nhan.csv', index=False, encoding='utf-8-sig')
    paired = []
    for i, aspect in enumerate(base.ASPECTS):
        polarity = slice(3 * i + 1, 3 * i + 3)
        mask = truth[:, polarity].all(axis=1)
        paired.append({'khia_canh': aspect, 'so_mau_vua_khen_vua_che': int(mask.sum()),
                       'base_v2_bat_du_ca_hai': int((mask & before[:, polarity].all(axis=1)).sum()),
                       f'{variant}_bat_du_ca_hai': int((mask & prediction[:, polarity].all(axis=1)).sum())})
    pd.DataFrame(paired).to_csv(folder / 'bat_du_ca_khen_va_che.csv', index=False, encoding='utf-8-sig')

    rng = np.random.default_rng(42)
    differences = []
    for _ in range(500):
        rows = rng.integers(0, len(valid), len(valid))
        differences.append(base.main_f1(truth[rows], prediction[rows]) - base.main_f1(truth[rows], before[rows]))
    summary = {
        'fold': 1, 'n_train': len(train), 'n_validation': len(valid),
        'ABSA_F1': f1, 'base_v2_clean_v2_f1': baseline_f1, 'delta': f1 - baseline_f1,
        'paired_delta_ci95': np.percentile(differences, [2.5, 97.5]).tolist(),
        'model_name': model_name, 'revision': revision, 'variant': variant,
        'training_data': 'official original train labels plus Data500 Clean v2',
        'n_official_train': len(official_train), 'n_extra_train': len(extra),
        'baseline_training_data': 'official train with three documented patches plus Data500 Clean v2',
        'fit': fit,
    }
    if 'holdout_hash' in inputs:
        summary['holdout'] = compare_holdout(data, folder, cfg, segmenter, predict_model, split, inputs)
    base.dump_json(folder / 'ket_qua_fold1.json', summary)
    with zipfile.ZipFile(output / 'bao_cao.zip', 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                bundle.write(path, path.name)
    print(f'{model_name} / {variant}: {f1:.6f} · chênh lệch {f1 - baseline_f1:+.6f}', flush=True)
    print(focus.to_string(index=False), flush=True)
    print(mixed[mixed.vua_khen_vua_che].to_string(index=False), flush=True)
    for intermediate in ('checkpoints', 'epoch_3_model'):
        path = folder / intermediate
        if path.is_dir():
            shutil.rmtree(path)
    return summary
