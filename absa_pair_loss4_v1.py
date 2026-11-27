"""PhoBERT với đầu vào review và khía cạnh, dùng cho notebook Colab."""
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


def pair_inputs(texts, segmenter):
    reviews = segmenter(list(texts))
    aspects = segmenter(ASPECT_TEXTS)
    return ([review for review in reviews for _ in aspects], aspects * len(reviews))


def unpack_pairs(values, n_reviews):
    values = np.asarray(values)
    if values.shape != (n_reviews * 7, 3):
        raise ValueError('Sai số cặp review và khía cạnh hoặc thứ tự nhãn.')
    return advanced.check_probabilities(values.reshape(n_reviews, 21), n_reviews)


def run_settings(config):
    return {'config': config, 'labels': base.LABELS, 'aspects': ASPECT_TEXTS,
            'source': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [Path(__file__), Path(base.__file__), Path(advanced.__file__)]},
            'packages': {name: importlib.metadata.version(name) for name in
                         ['torch', 'transformers', 'accelerate', 'numpy', 'pandas',
                          'iterative-stratification', 'py_vncorenlp']}}



FOCUS_LABELS = ['vi_tri_che', 'gia_tri_che', 'tien_nghi_khen', 'tien_nghi_che']


def focus_loss_weights(config):
    """Trọng số nhiệm vụ; áp dụng cho cả mẫu dương và mẫu âm."""
    weights = np.ones(21, dtype=np.float32)
    mode = config.get('loss_mode', 'bce')
    if mode not in ('bce', 'focus'):
        raise ValueError('loss_mode phải là bce hoặc focus.')
    if mode == 'focus':
        if config.get('task', 'pair') != 'pair' or config.get('weighted_loss', False):
            raise ValueError('Focus loss cần task pair và weighted_loss=False.')
        labels = config.get('focus_labels', FOCUS_LABELS)
        factor = float(config.get('focus_weight', 1.5))
        if not labels or len(set(labels)) != len(labels):
            raise ValueError('Danh sách nhãn cần khác rỗng và không trùng.')
        if not np.isfinite(factor) or factor < 1:
            raise ValueError('focus_weight cần hữu hạn và >= 1.')
        for label in labels:
            if label not in base.LABELS or label.endswith('_nhac'):
                raise ValueError(f'Nhãn focus không hợp lệ: {label}')
            weights[base.LABELS.index(label)] = factor
    return weights.reshape(7, 3)


def model_loss(model, inputs, config, positive_weights):
    import torch
    target = inputs['labels']
    output = model(**{k: v for k, v in inputs.items()
                      if k not in {'labels', 'aspect_index'}})
    elementwise = torch.nn.functional.binary_cross_entropy_with_logits(
        output.logits.float(), target.float(), reduction='none',
        pos_weight=torch.as_tensor(positive_weights, device=target.device, dtype=torch.float32))
    if config.get('loss_mode', 'bce') == 'focus':
        table = torch.as_tensor(focus_loss_weights(config),
                                device=target.device, dtype=torch.float32)
        if 'aspect_index' not in inputs:
            raise ValueError('Thiếu chỉ số khía cạnh của batch.')
        batch_weights = table[inputs['aspect_index']]
        # Chuẩn hóa bằng hằng số toàn bộ 21 nhãn để giữ thang loss.
        loss = (elementwise * batch_weights).mean() / table.mean()
    else:
        loss = elementwise.mean()
    return loss, output


def encode_frame(frame, tokenizer, segmenter, config):
    focus_loss_weights(config)
    use_focus = config.get('loss_mode', 'bce') == 'focus'
    pair = config.get('task', 'pair') == 'pair'
    if pair:
        reviews, aspects = pair_inputs(frame['clean'], segmenter)
        encoded = tokenizer(reviews, text_pair=aspects, truncation='only_first',
                            max_length=config['max_length'])
        labels = frame[base.LABELS].to_numpy(dtype=np.float32).reshape(-1, 3)
    else:
        encoded = tokenizer(segmenter(frame['clean'].tolist()), truncation=True,
                            max_length=config['max_length'])
        labels = frame[base.LABELS].to_numpy(dtype=np.float32)

    class Reviews:
        def __len__(self):
            return len(labels)

        def __getitem__(self, index):
            return {**{key: value[index] for key, value in encoded.items()},
                    'labels': labels[index],
                    **({'aspect_index': index % 7} if use_focus else {})}

    print(f'{len(frame)} review, {len(labels)} đầu vào, {labels.shape[1]} nhãn mỗi đầu vào')
    return Reviews(), labels


def probabilities(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))


def fit(train, directory, config, segmenter):
    import torch
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError('Chọn kernel Colab GPU trước khi train.')
    set_seed(config['seed'])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    advanced.lock_json(directory / 'fit.json', {**run_settings(config),
                                               'train_hash': advanced.signature(train)})
    if (directory / 'fit_complete.json').is_file():
        return json.loads((directory / 'fit_complete.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'], revision=config['revision'],
                                              use_fast=False)
    dataset, labels = encode_frame(train, tokenizer, segmenter, config)
    padding = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def collate(features):
        batch = padding([{k: v for k, v in row.items() if k not in {'labels', 'aspect_index'}} for row in features])
        batch['labels'] = torch.tensor(np.stack([row['labels'] for row in features]),
                                       dtype=torch.float32)
        if config.get('loss_mode', 'bce') == 'focus':
            batch['aspect_index'] = torch.tensor(
                [row['aspect_index'] for row in features], dtype=torch.long)
        return batch

    # Tính trọng số bằng phần train của fold hiện tại.
    positive = labels.sum(axis=0)
    weight = np.ones(labels.shape[1], dtype=np.float32)
    if config.get('weighted_loss', False):
        weight = np.clip(np.sqrt((len(labels) - positive) / np.maximum(positive, 1)), 1, 4)

    class BinaryTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, output = model_loss(model, inputs, config, weight)
            return (loss, output) if return_outputs else loss

    diagnostic = config.get('diagnostic', False)
    checkpoints = directory / 'checkpoints'
    checkpoint = None
    if not diagnostic and checkpoints.exists():
        checkpoint = get_last_checkpoint(str(checkpoints))
    output_labels = ['nhac', 'khen', 'che'] if labels.shape[1] == 3 else base.LABELS
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint or config['model_name'],
        **({} if checkpoint else {'revision': config['revision']}),
        num_labels=labels.shape[1], problem_type='multi_label_classification',
        id2label=dict(enumerate(output_labels)),
        label2id={label: i for i, label in enumerate(output_labels)})
    max_steps = config.get('max_steps', -1)
    warmup = int(np.ceil(max_steps * .1)) if max_steps > 0 else base.training_warmup_steps(
        len(dataset), config)
    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=config['epochs'], max_steps=max_steps,
        learning_rate=config['learning_rate'], warmup_steps=warmup, weight_decay=.01,
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config['eval_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        save_strategy='no' if diagnostic else 'epoch', save_total_limit=2, eval_strategy='no',
        logging_steps=10 if diagnostic else 25, logging_first_step=True,
        report_to='none', optim='adamw_torch', fp16=True, bf16=False,
        seed=config['seed'], data_seed=config['seed'], full_determinism=True,
        dataloader_num_workers=0, label_names=['labels'], remove_unused_columns=False)
    trainer = BinaryTrainer(model=model, args=args, processing_class=tokenizer,
                            train_dataset=dataset, data_collator=collate)
    # Loss đã lấy trung bình theo minibatch. Trainer chia theo số bước tích lũy.
    trainer.model_accepts_loss_kwargs = False
    torch.cuda.reset_peak_memory_stats()
    if diagnostic:
        from transformers import TrainerCallback

        class Progress(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                logs = logs or {}
                if 'loss' in logs:
                    print(f"Bước {state.global_step}/{state.max_steps}, loss={logs['loss']:.4f}", flush=True)

        trainer.add_callback(Progress())
    started = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
        if not diagnostic:
            trainer.save_model(str(directory / 'model'))
            tokenizer.save_pretrained(directory / 'model')
        diagnostics = {}
        if config.get('diagnostic', False):
            prediction = trainer.predict(dataset)
            logits = prediction.predictions
            if isinstance(logits, tuple):
                logits = logits[0]
            if not np.isfinite(logits).all():
                raise ValueError('Logit có NaN hoặc Inf, cần kiểm tra quá trình train.')
            raw = probabilities(logits)
            train_p = unpack_pairs(raw, len(train)) if labels.shape[1] == 3 else raw
            diagnostics = {
                'train_f1_fixed': base.main_f1(train[base.LABELS], base.binary_predictions(train_p)),
                'train_label_accuracy': float((base.binary_predictions(train_p) ==
                                               train[base.LABELS].to_numpy()).mean()),
                'train_loss': float(prediction.metrics['test_loss'])}
            advanced.save_array(directory / 'train_probabilities.npy', train_p)
        training_seconds = time.perf_counter() - started
        previous_seconds = sum(row.get('training_seconds', 0.) for row in
                               [json.loads(p.read_text()) for p in directory.glob('session_*.json')])
        result = {'training_seconds': previous_seconds + training_seconds,
                  'resumed': bool(checkpoint), 'epochs': trainer.state.epoch,
                  **diagnostics,
                  'peak_gpu_memory_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'positive_weights': weight.tolist(),
                  'focus_loss_weights': focus_loss_weights(config).tolist()}
        base.dump_json(directory / 'history.json', trainer.state.log_history)
        base.dump_json(directory / 'fit_complete.json', result)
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

    texts = list(texts)
    if not texts:
        return np.empty((0, 21))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    pair = config.get('task', 'pair') == 'pair'
    if pair:
        reviews, aspects = pair_inputs(texts, segmenter)
    else:
        reviews, aspects = segmenter(texts), None
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    chunks = []
    size = config['eval_batch_size']
    try:
        with torch.inference_mode():
            for start in range(0, len(reviews), size):
                encoded = tokenizer(reviews[start:start + size],
                    text_pair=aspects[start:start + size] if pair else None,
                    padding=True, truncation='only_first' if pair else True,
                    max_length=config['max_length'], return_tensors='pt').to(device)
                chunks.append(torch.sigmoid(model(**encoded).logits.float()).cpu().numpy())
        raw = np.concatenate(chunks)
        return unpack_pairs(raw, len(texts)) if pair else advanced.check_probabilities(raw, len(texts))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def sanity_check(dev, root, config, sample_size=128):
    sample = dev.sample(n=min(sample_size, len(dev)), random_state=config['seed']).copy()
    segmenter = advanced.Segmenter(config)
    rows = []
    for task in ['review', 'pair']:
        settings = {**config, 'task': task, 'max_steps': 300, 'learning_rate': 5e-5,
                    'weighted_loss': False, 'diagnostic': True}
        directory = Path(root) / f'sanity_{task}'
        print(f'Kiểm tra {task} trên {len(sample)} review thuộc dev', flush=True)
        result = fit(sample, directory, settings, segmenter)
        rows.append({'task': task, **result})
    return pd.DataFrame(rows)


def train_cv(dev, holdout, root, name, config, n_splits=3):
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    if config.get('task', 'pair') != 'pair' or not 16 <= config['max_length'] <= 256:
        raise ValueError('Cần task pair và max_length trong khoảng 16–256.')
    if set(dev['id']) & set(holdout['id']):
        raise ValueError('Dev và holdout trùng ID.')
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('Tên cấu hình phải là một tên thư mục.')
    root = Path(root)
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    run = {**run_settings(config), 'dev_hash': advanced.signature(dev),
           'holdout_hash': advanced.signature(holdout), 'n_splits': n_splits}
    advanced.lock_json(directory / 'run.json', run)
    (directory / 'absa_pair.py').write_bytes(Path(__file__).read_bytes())
    dev = dev.reset_index(drop=True)
    splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config['seed'])
    segmenter = advanced.Segmenter(config)
    oof = np.full((len(dev), 21), np.nan)
    held = np.zeros((len(holdout), 21))
    training_seconds, infer_seconds = 0., 0.
    members = []
    for fold, (train_rows, val_rows) in enumerate(splitter.split(
            np.zeros(len(dev)), dev[base.LABELS].to_numpy())):
        folder = directory / f'fold_{fold}'
        folder.mkdir(exist_ok=True)
        settings = {**config, 'seed': config['seed'] + fold}
        advanced.lock_json(folder / 'split.json', {
            'train_ids': dev.iloc[train_rows]['id'].tolist(),
            'oof_ids': dev.iloc[val_rows]['id'].tolist(), 'config': settings})
        print(f'{name} · fold {fold + 1}/{n_splits}', flush=True)
        result = fit(dev.iloc[train_rows], folder, settings, segmenter)
        training_seconds += result['training_seconds']
        for filename, frame in [('oof.npy', dev.iloc[val_rows]), ('holdout.npy', holdout)]:
            path = folder / filename
            if not path.is_file():
                started = time.perf_counter()
                p = predict(folder / 'model', frame['clean'], settings, segmenter)
                base.dump_json(path.with_suffix('.timing.json'), {'seconds': time.perf_counter() - started})
                advanced.save_array(path, p)
        oof[val_rows] = advanced.check_probabilities(np.load(folder / 'oof.npy'), len(val_rows))
        held += advanced.check_probabilities(np.load(folder / 'holdout.npy'), len(holdout)) / n_splits
        infer_seconds += json.loads((folder / 'holdout.timing.json').read_text())['seconds']
        members.append({'path': f'{name}/fold_{fold}/model', 'config': settings, 'weight': 1/n_splits})
    advanced.check_probabilities(oof, len(dev))
    thresholds, details = advanced.calibrate(dev[base.LABELS].to_numpy(), oof)
    advanced.save_array(directory / 'oof.npy', oof)
    advanced.save_array(directory / 'holdout.npy', held)
    base.dump_json(directory / 'thresholds.json', {'values': thresholds.tolist(), 'labels': details,
        'source': 'development OOF', 'oof_f1_tuning_score': base.main_f1(
            dev[base.LABELS], base.binary_predictions(oof, thresholds))})
    scorer = base.load_scorer(root / 'score_absa.py')
    rows = []
    for mode, threshold in [('fixed', .5), ('tuned', thresholds)]:
        report = base.evaluate(mode, holdout, held, directory, scorer,
                               training_seconds, infer_seconds, threshold)
        rows.append({'experiment': name, 'threshold': mode, 'ABSA_F1': report['ABSA_F1'],
                     'F1_khen': report['F1_theo_cuc']['khen'], 'F1_che': report['F1_theo_cuc']['che']})
    base.dump_json(directory / 'manifest.json', {'kind': 'phobert_pair', 'members': members,
        'thresholds': thresholds.tolist(), 'dev_hash': run['dev_hash'], 'holdout_hash': run['holdout_hash']})
    return pd.DataFrame(rows)
