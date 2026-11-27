"""PhoBERT pair: R-Drop, trung bình hai epoch và sửa nhãn trên bản sao train."""
from pathlib import Path
import gc
import hashlib
import importlib.metadata
import json
import time

import numpy as np
import pandas as pd

import absa_pipeline as base
import absa_advanced as advanced

ASPECT_TEXTS = [
    'nhân viên, thái độ và dịch vụ',
    'sạch sẽ, vệ sinh và mùi',
    'vị trí, khoảng cách và khu vực xung quanh',
    'phòng, giường, nội thất và cách âm',
    'giá trị, giá tiền và phụ thu',
    'ăn uống, bữa sáng và nhà hàng',
    'tiện nghi và tiện ích chung, hồ bơi, khu vui chơi trẻ em, spa, xông hơi, gym, giải trí tại khách sạn, tour, đưa đón, wifi, bãi đỗ xe và thang máy',
]
_patch_file = next((candidate for candidate in (
    Path(__file__).resolve().parent / '.local/train_patches.json',
    Path.cwd() / '.local/train_patches.json',
) if candidate.is_file()), None)
TRAIN_PATCHES = json.loads(_patch_file.read_text(encoding='utf-8')) if _patch_file else []
PATCH_SHA256 = hashlib.sha256(json.dumps(TRAIN_PATCHES, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def run_settings(config):
    return {'config': config, 'labels': base.LABELS, 'aspects': ASPECT_TEXTS,
            'source': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__), Path(base.__file__), Path(advanced.__file__)]},
            'packages': {name: importlib.metadata.version(name) for name in
                         ['torch', 'transformers', 'accelerate', 'numpy', 'pandas',
                          'iterative-stratification', 'py_vncorenlp']}}


def apply_training_patches(frame, config, directory=None):
    """Chỉ gọi trên phần train của fold; không thay đổi frame đầu vào."""
    result = frame.copy(deep=True)
    applied = []
    if config.get('apply_train_patches', True):
        if config.get('label_patch_sha256') != PATCH_SHA256:
            raise ValueError('Danh sách sửa nhãn khác cấu hình đã lưu.')
        for patch in TRAIN_PATCHES:
            mask = result['id'].eq(patch['id'])
            if not mask.any():
                continue
            if mask.sum() != 1:
                raise ValueError('ID sửa nhãn bị trùng.')
            row = result.loc[mask].iloc[0]
            if hashlib.sha256(row['text'].encode()).hexdigest() != patch['text_sha256']:
                raise ValueError(f"Nội dung review đã thay đổi: {patch['id']}")
            for label, change in patch['changes'].items():
                if int(row[label]) != change['before']:
                    raise ValueError(f"Nhãn trước sửa không đúng: {patch['id']}/{label}")
                result.loc[mask, label] = change['after']
            applied.append(patch)
    shaped = result[base.LABELS].to_numpy(dtype=int).reshape(-1, 7, 3)
    if ((shaped[:, :, 0] == 0) & shaped[:, :, 1:].any(axis=2)).any():
        raise ValueError('Sửa nhãn vi phạm điều kiện nhắc.')
    if directory is not None:
        directory = Path(directory)
        base.dump_json(directory / 'train_label_changes.json', {
            'original_train_hash': advanced.signature(frame), 'effective_train_hash': advanced.signature(result),
            'scope': 'training rows only; evaluation labels unchanged', 'applied': applied})
    return result


def pair_inputs(texts, segmenter):
    reviews = segmenter(list(texts))
    aspects = segmenter(ASPECT_TEXTS)
    return ([review for review in reviews for _ in aspects], aspects * len(reviews))


def unpack_pairs(values, n_reviews):
    values = np.asarray(values)
    if values.shape != (n_reviews * 7, 3):
        raise ValueError('Sai số cặp review và khía cạnh hoặc thứ tự nhãn.')
    return advanced.check_probabilities(values.reshape(n_reviews, 21), n_reviews)


def encode_frame(frame, tokenizer, segmenter, config):
    reviews, aspects = pair_inputs(frame['clean'], segmenter)
    encoded = tokenizer(reviews, text_pair=aspects, truncation='only_first', max_length=config['max_length'])
    labels = frame[base.LABELS].to_numpy(dtype=np.float32).reshape(-1, 3)
    class Reviews:
        def __len__(self):
            return len(labels)
        def __getitem__(self, index):
            return {**{key: value[index] for key, value in encoded.items()}, 'labels': labels[index]}
    print(f'{len(frame)} review, {len(labels)} cặp; 3 nhãn độc lập mỗi cặp.')
    return Reviews()


def regularized_loss(model, inputs, alpha):
    """R-Drop cho ba nhãn Bernoulli độc lập, không dùng softmax loại trừ nhau."""
    import torch
    labels = inputs['labels'].float()
    features = {key: value for key, value in inputs.items() if key != 'labels'}
    first = model(**features)
    a = first.logits.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    if not model.training or alpha == 0:
        return bce(a, labels), first
    second = model(**features)
    b = second.logits.float()
    # 0.5*(KL(Ber(p)||Ber(q)) + KL(Ber(q)||Ber(p))).
    consistency = .5 * ((torch.sigmoid(a) - torch.sigmoid(b)) * (a - b)).mean()
    loss = .5 * (bce(a, labels) + bce(b, labels)) + alpha * consistency
    return loss, first


def average_models(current, earlier):
    import torch
    current_state, earlier_state = current.state_dict(), earlier.state_dict()
    if set(current_state) != set(earlier_state):
        raise ValueError('Hai snapshot không có cùng cấu trúc.')
    with torch.no_grad():
        for name, value in current_state.items():
            previous = earlier_state[name]
            if value.shape != previous.shape:
                raise ValueError(f'Snapshot khác shape: {name}')
            if value.is_floating_point():
                value.mul_(.5).add_(previous.to(device=value.device, dtype=value.dtype), alpha=.5)


def fit(train, directory, config, segmenter):
    import torch
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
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
    effective_train = apply_training_patches(train, config, directory)
    advanced.lock_json(directory / 'fit.json', {**run_settings(config),
                                               'train_hash': advanced.signature(effective_train)})
    complete = directory / 'fit_complete.json'
    if complete.is_file():
        if not (directory / 'model/config.json').is_file():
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
    checkpoint = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint or config['model_name'], **({} if checkpoint else {'revision': config['revision']}),
        num_labels=3, problem_type='multi_label_classification',
        id2label={0: 'nhac', 1: 'khen', 2: 'che'}, label2id={'nhac': 0, 'khen': 1, 'che': 2})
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
            if not (snapshot / 'config.json').is_file():
                raise FileNotFoundError('Thiếu snapshot epoch 3 để lấy trung bình; không tự train lại.')
            earlier = AutoModelForSequenceClassification.from_pretrained(snapshot)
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
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from tqdm.auto import tqdm
    texts = list(texts)
    if not texts:
        return np.empty((0, 21))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    reviews, aspects = pair_inputs(texts, segmenter)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    chunks = []
    size = config['eval_batch_size']
    try:
        with torch.inference_mode():
            for start in tqdm(range(0, len(reviews), size), desc='Dự đoán'):
                encoded = tokenizer(reviews[start:start + size], text_pair=aspects[start:start + size],
                    padding=True, truncation='only_first', max_length=config['max_length'], return_tensors='pt').to(device)
                chunks.append(torch.sigmoid(model(**encoded).logits.float()).cpu().numpy())
        return unpack_pairs(np.concatenate(chunks), len(texts))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def label_scores(truth, probability):
    truth = np.asarray(truth).astype(bool)
    prediction = base.binary_predictions(probability).astype(bool)
    rows = []
    for j, label in enumerate(base.LABELS):
        if label.endswith('_nhac'):
            continue
        y, p = truth[:, j], prediction[:, j]
        tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
        rows.append({'nhan': label, 'TP': tp, 'bo_sot': fn, 'bao_nham': fp,
                     'F1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.})
    return rows


def train_cv(dev, holdout, root, name, config, n_splits=3, reference=None):
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    if n_splits != 3 or config.get('task') != 'pair' or config['max_length'] != 256:
        raise ValueError('Bản này chạy 3 fold, pair và 256 token.')
    if set(dev['id']) & set(holdout['id']):
        raise ValueError('Dev trùng holdout.')
    if Path(name).name != name or name in {'.', '..'}:
        raise ValueError('Tên model không hợp lệ.')
    if reference is not None:
        for key, frame in [('dev_hash', dev), ('holdout_hash', holdout)]:
            if reference['run'][key] != advanced.signature(frame):
                raise ValueError('Dữ liệu khác mốc đối chứng.')
    root = Path(root)
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    dev = dev.reset_index(drop=True)
    run = {**run_settings(config), 'dev_hash': advanced.signature(dev),
           'holdout_hash': advanced.signature(holdout), 'n_splits': n_splits}
    advanced.lock_json(directory / 'run.json', run)
    (directory / 'absa_pair.py').write_bytes(Path(__file__).read_bytes())
    splitter = MultilabelStratifiedKFold(n_splits=3, shuffle=True, random_state=config['seed'])
    splits = list(splitter.split(np.zeros(len(dev)), dev[base.LABELS].to_numpy()))
    if reference is not None:
        for fold, (train_rows, val_rows) in enumerate(splits):
            old_split = reference['splits'][fold]
            if (dev.iloc[train_rows]['id'].tolist() != old_split['train_ids']
                    or dev.iloc[val_rows]['id'].tolist() != old_split['oof_ids']):
                raise ValueError('Cách chia fold khác mốc đối chứng; dừng trước khi train.')
    segmenter = advanced.Segmenter(config)
    oof = np.full((len(dev), 21), np.nan)
    training_seconds = 0.
    fold_rows = []
    for fold, (train_rows, val_rows) in enumerate(splits):
        folder = directory / f'fold_{fold}'
        folder.mkdir(exist_ok=True)
        settings = {**config, 'seed': config['seed'] + fold}
        advanced.lock_json(folder / 'split.json', {
            'train_ids': dev.iloc[train_rows]['id'].tolist(), 'oof_ids': dev.iloc[val_rows]['id'].tolist(),
            'config': settings})
        print(f'\n{name} · fold {fold + 1}/3', flush=True)
        fitted = fit(dev.iloc[train_rows], folder, settings, segmenter)
        training_seconds += fitted['training_seconds']
        path = folder / 'oof.npy'
        if not path.is_file():
            started = time.perf_counter()
            values = predict(folder / 'model', dev.iloc[val_rows]['clean'], settings, segmenter)
            advanced.save_array(path, values)
            base.dump_json(path.with_suffix('.timing.json'), {'seconds': time.perf_counter() - started})
        values = advanced.check_probabilities(np.load(path, allow_pickle=False), len(val_rows))
        oof[val_rows] = values
        truth = dev.iloc[val_rows][base.LABELS].to_numpy()
        score = base.main_f1(truth, base.binary_predictions(values))
        row = {'fold': fold + 1, 'ABSA_F1': score, 'n_validation': len(val_rows)}
        if reference is not None:
            old_score = base.main_f1(truth, base.binary_predictions(reference['oof'][val_rows]))
            row.update(reference_F1=old_score, delta=score - old_score)
        fold_rows.append(row)
        base.dump_json(folder / 'oof_report.json', row)
        pd.DataFrame(label_scores(truth, values)).to_csv(folder / 'label_scores.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(fold_rows).to_csv(directory / 'fold_scores.csv', index=False, encoding='utf-8-sig')
        print('Kết quả cùng fold:', row, flush=True)
        focus = {'vi_tri_che', 'gia_tri_che', 'tien_nghi_khen', 'tien_nghi_che'}
        print(pd.DataFrame([r for r in label_scores(truth, values) if r['nhan'] in focus]).to_string(index=False), flush=True)
    advanced.check_probabilities(oof, len(dev))
    advanced.save_array(directory / 'oof.npy', oof)
    # Chỉ đọc holdout bằng model sau khi hoàn tất cả ba fold; không chọn epoch theo holdout.
    held = np.zeros((len(holdout), 21))
    infer_seconds, members = 0., []
    for fold in range(3):
        folder = directory / f'fold_{fold}'
        settings = {**config, 'seed': config['seed'] + fold}
        path = folder / 'holdout.npy'
        if not path.is_file():
            started = time.perf_counter()
            values = predict(folder / 'model', holdout['clean'], settings, segmenter)
            advanced.save_array(path, values)
            base.dump_json(path.with_suffix('.timing.json'), {'seconds': time.perf_counter() - started})
        held += advanced.check_probabilities(np.load(path, allow_pickle=False), len(holdout)) / 3
        infer_seconds += json.loads(path.with_suffix('.timing.json').read_text())['seconds']
        members.append({'path': f'{name}/fold_{fold}/model', 'config': settings, 'weight': 1 / 3})
    advanced.save_array(directory / 'holdout.npy', held)
    thresholds, details = advanced.calibrate(dev[base.LABELS].to_numpy(), oof)
    base.dump_json(directory / 'thresholds.json', {'values': thresholds.tolist(), 'labels': details,
        'source': 'development OOF', 'oof_f1_tuning_score': base.main_f1(dev[base.LABELS], base.binary_predictions(oof, thresholds))})
    scorer = base.load_scorer(root / 'score_absa.py')
    reports = []
    for mode, threshold in [('fixed', .5), ('tuned', thresholds)]:
        report = base.evaluate(mode, holdout, held, directory, scorer, training_seconds, infer_seconds, threshold)
        reports.append({'experiment': name, 'threshold': mode, 'ABSA_F1': report['ABSA_F1'],
                        'F1_khen': report['F1_theo_cuc']['khen'], 'F1_che': report['F1_theo_cuc']['che']})
    base.dump_json(directory / 'oof_report.json', {
        'ABSA_F1_fixed': base.main_f1(dev[base.LABELS], base.binary_predictions(oof)),
        'n_reviews': len(dev), 'folds': fold_rows})
    base.dump_json(directory / 'manifest.json', {'kind': 'phobert_pair', 'members': members,
        'thresholds': [.5] * 21, 'oof_calibrated_thresholds': thresholds.tolist(),
        'dev_hash': run['dev_hash'], 'holdout_hash': run['holdout_hash'],
        'aspects': ASPECT_TEXTS, 'source': run['source'], 'training_recipe': 'base-v2 + Bernoulli R-Drop + epoch3/4 weight average'})
    return pd.DataFrame(reports)
