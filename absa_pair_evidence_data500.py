"""Huấn luyện PhoBERT với dữ liệu bổ sung và đầu đọc khen/chê."""

import gc
import hashlib
import io
import json
import time
import zipfile
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import absa_pipeline as base
import absa_advanced as advanced
import absa_pair_v2_rdrop as rdrop
from absa_pair_v2_rdrop import (
    ASPECT_TEXTS, PATCH_SHA256, TRAIN_PATCHES, average_models, label_scores,
    pair_inputs, regularized_loss, unpack_pairs,
)

REFERENCE_MODEL = 'pair_phobert_v2_rdrop_avg_cv3_v1'
FOCUS_LABELS = ['vi_tri_che', 'gia_tri_che', 'tien_nghi_khen', 'tien_nghi_che']
HEAD = 'polarity_evidence_v1'


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_settings(config):
    settings = rdrop.run_settings(config)
    for path in [Path(__file__), Path(__file__).with_name('absa_evidence_head.py')]:
        settings['source'][path.name] = file_sha(path)
    return settings


def encode_frame(frame, tokenizer, segmenter, config):
    reviews, aspects = pair_inputs(frame['clean'], segmenter)
    encoded = tokenizer(reviews, text_pair=aspects, truncation='only_first',
                        max_length=config['max_length'], return_special_tokens_mask=True)
    labels = frame[base.LABELS].to_numpy(dtype=np.float32).reshape(-1, 3)
    class Reviews:
        def __len__(self):
            return len(labels)
        def __getitem__(self, index):
            return {**{key: value[index] for key, value in encoded.items()}, 'labels': labels[index]}
    print(f'{len(frame)} review, {len(labels)} cặp; 3 nhãn độc lập mỗi cặp.')
    return Reviews()


def fit(train, directory, config, segmenter):
    import torch
    from transformers import (AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)
    from absa_evidence_head import RobertaForPairEvidence
    if not torch.cuda.is_available():
        raise RuntimeError('Chọn Colab GPU trước khi train.')
    if config['epochs'] != 4 or config.get('weighted_loss', False):
        raise ValueError('Bản này dùng 4 epoch, BCE không tăng trọng số nhãn.')
    alpha = float(config.get('rdrop_alpha', 1.))
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError('rdrop_alpha phải hữu hạn và >= 0.')
    set_seed(config['seed'])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    effective_train = train
    advanced.lock_json(directory / 'fit.json', {**run_settings(config),
                                               'train_hash': advanced.signature(effective_train)})
    complete = directory / 'fit_complete.json'
    if complete.is_file():
        if not all((directory / 'model' / name).is_file() for name in ('config.json', 'model.safetensors')):
            raise FileNotFoundError('Có trạng thái hoàn tất nhưng thiếu model. Không tự train lại.')
        return json.loads(complete.read_text())
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'], revision=config['revision'], use_fast=False)
    dataset = encode_frame(effective_train, tokenizer, segmenter, config)
    padding = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    def collate(features):
        batch = padding([{k: v for k, v in row.items() if k != 'labels'} for row in features])
        batch['labels'] = torch.tensor(np.stack([row['labels'] for row in features]), dtype=torch.float32)
        return batch
    class BinaryTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, output = regularized_loss(model, inputs, alpha)
            return (loss, output) if return_outputs else loss
    snapshot = directory / 'epoch_3_model'
    class Snapshot(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            if abs(state.epoch - 3.) < 1e-6 and config.get('average_last_two', True):
                model.save_pretrained(snapshot)
                tokenizer.save_pretrained(snapshot)
                base.dump_json(snapshot / 'snapshot.json', {'epoch': 3., 'global_step': state.global_step})
    checkpoints = directory / 'checkpoints'
    saved = sorted((p for p in checkpoints.glob('checkpoint-*') if p.name[11:].isdigit()),
                   key=lambda p: int(p.name[11:]), reverse=True)
    required = ('config.json', 'model.safetensors', 'optimizer.pt', 'scheduler.pt',
                'trainer_state.json', 'rng_state.pth')
    checkpoint = next((str(p) for p in saved if all((p / name).is_file() for name in required)), None)
    if saved and checkpoint is None:
        raise RuntimeError('Checkpoint đang dở, chưa có bản đủ file để tiếp tục. Xem thư mục checkpoints.')
    model = RobertaForPairEvidence.from_pretrained(
        checkpoint or config['model_name'], **({} if checkpoint else {'revision': config['revision']}),
        num_labels=3, problem_type='multi_label_classification',
        id2label={0: 'nhac', 1: 'khen', 2: 'che'}, label2id={'nhac': 0, 'khen': 1, 'che': 2})
    model.config.kpw_head = HEAD
    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=config['epochs'],
        learning_rate=config['learning_rate'], warmup_steps=base.training_warmup_steps(len(dataset), config),
        weight_decay=.01, max_grad_norm=1.,
        per_device_train_batch_size=config['batch_size'], per_device_eval_batch_size=config['eval_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        save_strategy='epoch', save_total_limit=1, eval_strategy='no',
        logging_steps=25, logging_first_step=True, report_to='none', optim='adamw_torch',
        fp16=True, bf16=False, seed=config['seed'], data_seed=config['seed'], full_determinism=True,
        dataloader_num_workers=0, label_names=['labels'])
    trainer = BinaryTrainer(model=model, args=args, processing_class=tokenizer,
                            train_dataset=dataset, data_collator=collate, callbacks=[Snapshot()])
    trainer.model_accepts_loss_kwargs = False
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
        if trainer.state.epoch < config['epochs'] - .01:
            raise RuntimeError('Chưa chạy đủ epoch, không ghi trạng thái hoàn tất.')
        averaged = []
        if config.get('average_last_two', True):
            if not all((snapshot / f).is_file() for f in ('config.json', 'model.safetensors', 'snapshot.json')):
                raise FileNotFoundError('Thiếu snapshot epoch 3 để lấy trung bình; không tự train lại.')
            earlier = RobertaForPairEvidence.from_pretrained(snapshot)
            average_models(trainer.model, earlier)
            del earlier
            gc.collect()
            averaged = [3, 4]
        trainer.save_model(str(directory / 'model'))
        tokenizer.save_pretrained(directory / 'model')
        previous_seconds = sum(json.loads(p.read_text()).get('training_seconds', 0.)
                               for p in directory.glob('session_*.json'))
        result = {'training_seconds': previous_seconds + time.perf_counter() - started,
                  'resumed': bool(checkpoint), 'epochs': trainer.state.epoch, 'rdrop_alpha': alpha,
                  'averaged_epochs': averaged, 'peak_gpu_memory_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'effective_train_hash': advanced.signature(effective_train)}
        base.dump_json(directory / 'history.json', trainer.state.log_history)
        base.dump_json(complete, result)
        return result
    finally:
        base.dump_json(directory / f'session_{time.time_ns()}.json',
                       {'training_seconds': time.perf_counter() - started})
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()


def predict(model_dir, texts, config, segmenter):
    import torch
    from transformers import AutoTokenizer
    from absa_evidence_head import RobertaForPairEvidence
    from tqdm.auto import tqdm
    texts = list(texts)
    if not texts:
        return np.empty((0, 21))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    reviews, aspects = pair_inputs(texts, segmenter)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, loading = RobertaForPairEvidence.from_pretrained(model_dir, output_loading_info=True)
    if getattr(model.config, 'kpw_head', None) != HEAD or loading['missing_keys'] or loading['mismatched_keys']:
        raise ValueError('Checkpoint thiếu trọng số hoặc sai đầu phân loại.')
    model = model.to(device)
    model.eval()
    chunks = []
    size = config['eval_batch_size']
    try:
        with torch.inference_mode():
            for start in tqdm(range(0, len(reviews), size), desc='Dự đoán'):
                encoded = tokenizer(reviews[start:start + size], text_pair=aspects[start:start + size],
                    padding=True, truncation='only_first', max_length=config['max_length'],
                    return_special_tokens_mask=True, return_tensors='pt').to(device)
                chunks.append(torch.sigmoid(model(**encoded).logits.float()).cpu().numpy())
        return unpack_pairs(np.concatenate(chunks), len(texts))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def read_train(path):
    frame = pd.read_csv(path, dtype={'id': str}, keep_default_na=False)
    if list(frame) != ['id', 'text', *base.LABELS]:
        raise ValueError(f'Sai thứ tự cột: {path.name}')
    if frame.id.duplicated().any() or not frame[base.LABELS].isin([0, 1]).all().all():
        raise ValueError(f'ID trùng hoặc nhãn ngoài 0/1: {path.name}')
    frame['clean'] = frame.text.map(base.normalize)
    if frame.clean.eq('').any():
        raise ValueError(f'Có review rỗng: {path.name}')
    labels = frame[base.LABELS].to_numpy(dtype=int).reshape(-1, 7, 3)
    if ((labels[:, :, 0] == 0) & labels[:, :, 1:].any(axis=2)).any():
        raise ValueError(f'Có khen/chê nhưng thiếu nhắc: {path.name}')
    return frame


def load_inputs(train_path, extra_path, reference_path):
    original, extra = read_train(train_path), read_train(extra_path)
    if len(original) != 4688 or len(extra) != 500:
        raise ValueError('Cần 4.688 review gốc và 500 review bổ sung.')
    if set(original.id) & set(extra.id) or set(original.clean) & set(extra.clean):
        raise ValueError('Review hoặc ID bổ sung trùng với train gốc.')
    if extra.clean.duplicated().any() or not extra.id.str.startswith('extra_ta_').all():
        raise ValueError('Bộ bổ sung có review trùng hoặc ID không đúng nguồn.')
    with zipfile.ZipFile(reference_path) as archive:
        prefix = REFERENCE_MODEL + '/'
        def read_json(name):
            return json.loads(archive.read(prefix + name))
        def read_array(name, n):
            data = np.load(io.BytesIO(archive.read(prefix + name)), allow_pickle=False)
            return advanced.check_probabilities(data, n)
        reference = read_json('run.json')
        if reference['labels'] != base.LABELS or reference['aspects'] != ASPECT_TEXTS or reference['n_splits'] != 3:
            raise ValueError('Sai mốc đối chứng PhoBERT-v2 R-Drop.')
        splits = [read_json(f'fold_{i}/split.json') for i in range(3)]
        dev_ids = {rid for split in splits for rid in split['oof_ids']}
        dev_mask = original.id.isin(dev_ids)
        dev = original[dev_mask].reset_index(drop=True)
        holdout = original[~dev_mask].reset_index(drop=True)
        if (len(dev) != 3750 or advanced.signature(dev) != reference['dev_hash']
                or advanced.signature(holdout) != reference['holdout_hash']):
            raise ValueError('Review, nhãn hoặc thứ tự dữ liệu gốc khác mốc đối chứng.')
        pos = dict(zip(dev.id, range(len(dev))))
        oof, held = read_array('oof.npy', len(dev)), read_array('holdout.npy', len(holdout))
        seen = np.zeros(len(dev), dtype=int)
        fold_positions = []
        for i, split in enumerate(splits):
            tr, va = split['train_ids'], split['oof_ids']
            if len(tr) != 2500 or len(va) != 1250 or set(tr) & set(va) or set(tr) | set(va) != dev_ids:
                raise ValueError('Split mốc có ID trùng hoặc thiếu.')
            train_pos, val_pos = [pos[rid] for rid in tr], [pos[rid] for rid in va]
            if not np.array_equal(oof[val_pos], read_array(f'fold_{i}/oof.npy', len(va))):
                raise ValueError('Mảng OOF đối chứng lệch thứ tự.')
            seen[val_pos] += 1
            fold_positions.append((train_pos, val_pos))
        if not (seen == 1).all():
            raise ValueError('Mỗi review dev phải có đúng một dự đoán OOF.')
    return dev, holdout, extra, {'run': reference, 'oof': oof, 'holdout': held,
                                 'splits': fold_positions, 'sha256': file_sha(reference_path)}


def compare_slice(frame, before, after, audit_notes, directory):
    y = frame[base.LABELS].to_numpy(dtype=bool)
    old = base.binary_predictions(before, .5).astype(bool)
    new = base.binary_predictions(after, .5).astype(bool)
    old_labels = {r['nhan']: r for r in label_scores(y, before)}
    new_labels = {r['nhan']: r for r in label_scores(y, after)}
    rows, mixed, examples = [], [], []
    for label in FOCUS_LABELS:
        j = base.LABELS.index(label)
        start = j // 3 * 3
        opposite = start + (2 if j % 3 == 1 else 1)
        old_wrong, new_wrong = old[:, j] != y[:, j], new[:, j] != y[:, j]
        missed = y[:, j] & ~new[:, j]
        rows.append({'nhan': label, 'so_duong': int(y[:, j].sum()),
                     'F1_cu': old_labels[label]['F1'], 'F1_moi': new_labels[label]['F1'],
                     'bo_sot_cu': old_labels[label]['bo_sot'], 'bo_sot_moi': new_labels[label]['bo_sot'],
                     'bao_nham_cu': old_labels[label]['bao_nham'], 'bao_nham_moi': new_labels[label]['bao_nham'],
                     'loi_da_sua': int((old_wrong & ~new_wrong).sum()),
                     'loi_moi': int((~old_wrong & new_wrong).sum()),
                     'moi_bo_sot_ca_khia_canh': int((missed & ~new[:, start]).sum()),
                     'moi_bo_sot_khi_doan_cuc_tinh_doi_lap': int((missed & new[:, opposite]).sum())})
        for both in [True, False]:
            mask = y[:, j] & (y[:, opposite] == both)
            n = int(mask.sum())
            tp_old = int((mask & old[:, j]).sum())
            tp_new = int((mask & new[:, j]).sum())
            mixed.append({'nhan': label, 'vua_khen_vua_che': both, 'so_mau': n,
                          'bat_duoc_cu': tp_old, 'bat_duoc_moi': tp_new,
                          'recall_cu': tp_old / n if n else None, 'recall_moi': tp_new / n if n else None})
    pos = {rid: i for i, rid in enumerate(frame.id)}
    for note in audit_notes:
        if note['id'] in pos:
            i, j = pos[note['id']], base.LABELS.index(note['nhan'])
            examples.append({**note, 'nhan_goc': int(y[i, j]), 'xac_suat_cu': float(before[i, j]),
                             'xac_suat_moi': float(after[i, j]),
                             'cu_dung': bool(old[i, j] == y[i, j]),
                             'moi_dung': bool(new[i, j] == y[i, j])})
    pd.DataFrame(rows).to_csv(directory / 'so_sanh_4_nhan.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(mixed).to_csv(directory / 'recall_khen_che.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(examples, columns=['id', 'nhan', 'nhom', 'nhan_goc', 'xac_suat_cu',
        'xac_suat_moi', 'cu_dung', 'moi_dung']).to_csv(directory / 'loi_da_doc.csv', index=False, encoding='utf-8-sig')
    no_accents = frame.clean.map(lambda s: 'đ' not in s.lower() and not any(
        unicodedata.combining(c) for c in unicodedata.normalize('NFD', s))).to_numpy()
    accents = []
    for has_accents in [False, True]:
        mask = no_accents != has_accents
        old_rows = label_scores(y[mask], before[mask])
        new_rows = label_scores(y[mask], after[mask])
        for old_row, new_row in zip(old_rows, new_rows):
            if old_row['nhan'] in FOCUS_LABELS:
                accents.append({'nhan': old_row['nhan'], 'co_dau': has_accents, 'so_review': int(mask.sum()),
                    'so_mau_duong': old_row['TP'] + old_row['bo_sot'], 'F1_cu': old_row['F1'],
                    'F1_moi': new_row['F1'], 'bo_sot_cu': old_row['bo_sot'], 'bo_sot_moi': new_row['bo_sot'],
                    'bao_nham_cu': old_row['bao_nham'], 'bao_nham_moi': new_row['bao_nham']})
    pd.DataFrame(accents).to_csv(directory / 'doi_chieu_khong_dau.csv', index=False, encoding='utf-8-sig')
    return pd.DataFrame(rows), pd.DataFrame(mixed)


def train_cv(dev, holdout, extra, reference, scorer, directory, config, audit_notes, folds=3):
    if folds not in (1, 2, 3):
        raise ValueError('Số fold phải là 1, 2 hoặc 3.')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    run = {**run_settings(config), 'dev_hash': advanced.signature(dev),
           'holdout_hash': advanced.signature(holdout), 'extra_hash': advanced.signature(extra),
           'reference_sha256': reference['sha256'], 'n_splits': 3, 'head': HEAD}
    advanced.lock_json(directory / 'run.json', run)
    segmenter = advanced.Segmenter(config)
    oof = np.full((len(dev), 21), np.nan)
    fold_reports = []
    training_seconds = 0.
    for i, (train_rows, val_rows) in enumerate(reference['splits'][:folds]):
        folder = directory / f'fold_{i}'
        folder.mkdir(exist_ok=True)
        original_train, valid = dev.iloc[train_rows], dev.iloc[val_rows]
        settings = {**config, 'seed': config['seed'] + i}
        advanced.lock_json(folder / 'split.json', {'train_ids': original_train.id.tolist(),
            'oof_ids': valid.id.tolist(), 'extra_ids': extra.id.tolist(), 'config': settings})
        effective = pd.concat([rdrop.apply_training_patches(original_train, settings, folder), extra],
                              ignore_index=True)
        if len(effective) != 3000 or set(effective.id) & (set(valid.id) | set(holdout.id)):
            raise ValueError('Phần train có review validation hoặc holdout.')
        print(f'\nFold {i + 1}/3 · {len(effective)} train · {len(valid)} validation', flush=True)
        fit_report = fit(effective, folder, settings, segmenter)
        training_seconds += fit_report['training_seconds']
        path = folder / 'oof.npy'
        if not path.is_file():
            advanced.save_array(path, predict(folder / 'model', valid.clean, settings, segmenter))
        values = advanced.check_probabilities(np.load(path, allow_pickle=False), len(valid))
        oof[val_rows] = values
        truth = valid[base.LABELS].to_numpy()
        before = reference['oof'][val_rows]
        score = base.main_f1(truth, base.binary_predictions(values))
        ref_score = base.main_f1(truth, base.binary_predictions(before))
        row = {'fold': i + 1, 'n_train': len(effective), 'n_validation': len(valid),
               'F1_cu': ref_score, 'ABSA_F1': score, 'delta': score - ref_score}
        fold_reports.append(row)
        base.dump_json(folder / 'oof_report.json', row)
        pd.DataFrame(fold_reports).to_csv(directory / 'fold_scores.csv', index=False, encoding='utf-8-sig')
        detail, mixed = compare_slice(valid, before, values, audit_notes, folder)
        print(f'Fold {i + 1}: {ref_score:.6f} → {score:.6f} ({score - ref_score:+.6f})', flush=True)
        print(detail.to_string(index=False), flush=True)
        print(mixed[mixed.vua_khen_vua_che].to_string(index=False), flush=True)
    if folds < 3:
        return pd.DataFrame(fold_reports)

    advanced.check_probabilities(oof, len(dev))
    advanced.save_array(directory / 'oof.npy', oof)
    compare_slice(dev, reference['oof'], oof, audit_notes, directory)
    f1_base_oof = base.main_f1(dev[base.LABELS], base.binary_predictions(reference['oof']))
    f1_oof = base.main_f1(dev[base.LABELS], base.binary_predictions(oof))
    base.dump_json(directory / 'oof_report.json', {'ABSA_F1_fixed': f1_oof, 'reference_F1': f1_base_oof,
        'delta': f1_oof - f1_base_oof, 'n_reviews': len(dev), 'folds': fold_reports})

    held_members, members = [], []
    inference_seconds = 0.
    for i in range(3):
        folder = directory / f'fold_{i}'
        path, timing = folder / 'holdout.npy', folder / 'holdout_timing.json'
        if not path.is_file():
            started = time.perf_counter()
            predictions = predict(folder / 'model', holdout.clean, config, segmenter)
            base.dump_json(timing, {'seconds': time.perf_counter() - started})
            advanced.save_array(path, predictions)
        inference_seconds += json.loads(timing.read_text())['seconds']
        held_members.append(advanced.check_probabilities(np.load(path, allow_pickle=False), len(holdout)))
        members.append({'path': f'fold_{i}/model', 'weight': 1 / 3})
    held = np.mean(held_members, axis=0)
    advanced.save_array(directory / 'holdout.npy', held)
    truth = holdout[base.LABELS].to_numpy()
    fixed = base.binary_predictions(held, .5)
    old = base.binary_predictions(reference['holdout'], .5)
    submitted = pd.DataFrame(fixed, columns=base.LABELS)
    submitted.insert(0, 'id', holdout.id.to_numpy())
    report = scorer.report(holdout[['id', *base.LABELS]].reset_index(drop=True), submitted, n_boot=1000)
    report.update(training_seconds=training_seconds, inference_seconds=inference_seconds)
    base.dump_json(directory / 'fixed_report.json', report)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(1000):
        pick = rng.integers(0, len(holdout), len(holdout))
        differences.append(base.main_f1(truth[pick], fixed[pick]) - base.main_f1(truth[pick], old[pick]))
    ref_f1 = base.main_f1(truth, old)
    base.dump_json(directory / 'final_comparison.json', {
        'primary_threshold': .5, 'old_OOF_F1': f1_base_oof, 'new_OOF_F1': f1_oof,
        'old_holdout_F1': ref_f1, 'new_holdout_F1': report['ABSA_F1'],
        'delta_holdout': report['ABSA_F1'] - ref_f1,
        'paired_delta_CI95': np.percentile(differences, [2.5, 97.5]).tolist()})
    base.dump_json(directory / 'manifest.json', {'kind': HEAD, 'members': members, 'threshold': .5,
        'config': config, 'aspects': ASPECT_TEXTS, 'source': run['source'],
        'extra_hash': run['extra_hash'], 'reference_sha256': run['reference_sha256']})
    return pd.DataFrame(fold_reports)
