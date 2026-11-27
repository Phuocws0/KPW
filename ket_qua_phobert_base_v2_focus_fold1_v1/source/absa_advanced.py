"""Colab ABSA experiments: development OOF calibration + separate holdout.

Test text is only consumed by trained classifiers in export_submission().
"""
from pathlib import Path
import gc
import hashlib
import json
import time

import numpy as np
import pandas as pd

import absa_pipeline as base

LABELS = base.LABELS
POLARITY = [i for i, label in enumerate(LABELS) if not label.endswith('_nhac')]

# Exact source versions that failed before Trainer construction (warmup_ratio).
_PRE_WARMUP_FIX = {
    'absa_pipeline.py': 'f6d5052a211aa773b77db11f6c97bfb3e303725717ad6ae55133642c95da2699',
    'absa_advanced.py': '318c2172046517a88ee1f43236eed191182429ecdc386c1ca2546d50a6a965c0',
}
_PRE_WARMUP_COMBINED = '0bf1f19c9df31a1f463b9a7bdaf9c591051353300e7535363d8f5cec2fd3cf14'


def refresh_unstarted_source_locks(root):
    """Migrate ONLY the known pre-training compatibility failure, preserving backup.

    Training configuration, data and package locks are never relaxed. Runs that
    already trained require a new output folder, as before.
    """
    root = Path(root)
    runtime = root / 'runtime_lock.json'
    updates = []
    source = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in [
        ('absa_pipeline.py', Path(base.__file__)), ('absa_advanced.py', Path(__file__))]}
    combined = hashlib.sha256(Path(__file__).read_bytes() + Path(base.__file__).read_bytes()).hexdigest()
    if runtime.exists():
        saved = json.loads(runtime.read_text())
        if saved.get('source_sha256') == _PRE_WARMUP_FIX:
            updates.append((runtime, {**saved, 'source_sha256': source}))
    for path in root.glob('*/run.json'):
        saved = json.loads(path.read_text())
        if saved.get('code_hash') == _PRE_WARMUP_COMBINED:
            updates.append((path, {**saved, 'code_hash': combined}))
    if not updates:
        return
    if any(root.rglob('fit_complete.json')) or any(root.rglob('checkpoint-*')):
        raise ValueError('Run already has trained weights/checkpoints. Use a new OUT for this code fix.')
    for path, updated in updates:
        backup = root / 'before_warmup_fix' / path.relative_to(root)
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(path.read_bytes())
        base.dump_json(path, updated)
    print('Updated source locks for the run that failed before training; backups preserved.')


def signature(frame):
    # Include text, labels, IDs, and row order; never save raw text in manifests.
    return hashlib.sha256(frame[['id', 'clean'] + LABELS].to_csv(
        index=False).encode('utf-8')).hexdigest()


def lock_json(path, value):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Run differs from saved configuration: {path}. Use a new folder.')
    base.dump_json(path, value)


def save_array(path, values):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, values)
    temporary.replace(path)


def check_probabilities(probabilities, n):
    p = np.asarray(probabilities)
    if p.shape != (n, 21) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('Expected finite probabilities in [0, 1], shape (n, 21)')
    return p


def split_for_stopping(train, seed, patience):
    if not patience:
        return train, None
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    a, b = next(splitter.split(np.zeros(len(train)), train[LABELS].to_numpy()))
    return train.iloc[a].copy(), train.iloc[b].copy()


def calibrate(truth, probabilities, grid=None, min_support=30, tolerance=0.002):
    """Tune on development OOF only; choose near-best threshold closest to 0.5.

    Mention thresholds stay at 0.5. Rare labels retain 0.5 rather than fitting
    a threshold to a handful of examples. Returned OOF F1 is a tuning score.
    """
    truth = np.asarray(truth)
    if truth.ndim != 2 or truth.shape[1] != 21 or not np.isin(truth, [0, 1]).all():
        raise ValueError('Expected binary labels with shape (n, 21)')
    p = check_probabilities(probabilities, len(truth))
    grid = np.asarray(grid if grid is not None else np.linspace(0.20, 0.80, 25))
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or (grid <= 0).any() or (grid >= 1).any():
        raise ValueError('Threshold grid must be inside (0, 1)')
    grid = np.unique(np.append(grid, 0.5))
    thresholds = np.full(21, 0.5)
    details = []
    for j in POLARITY:
        t = truth[:, j].astype(bool)
        scores = []
        for threshold in grid:
            predicted = p[:, j] >= threshold
            tp = (t & predicted).sum()
            denominator = t.sum() + predicted.sum()
            scores.append(2 * tp / denominator if denominator else 0.)
        scores = np.asarray(scores)
        if min(t.sum(), (~t).sum()) >= min_support:
            eligible = np.flatnonzero(scores >= scores.max() - tolerance)
            selected = eligible[np.argmin(np.abs(grid[eligible] - 0.5))]
            thresholds[j] = grid[selected]
        details.append({'label': LABELS[j], 'positives': int(t.sum()),
                        'threshold': float(thresholds[j]),
                        'grid_best_f1': float(scores.max())})
    return thresholds, details


class Segmenter:
    def __init__(self, config):
        self.kind = config.get('segmenter', 'pyvi')
        if self.kind == 'pyvi':
            from pyvi import ViTokenizer
            self.tokenize = ViTokenizer.tokenize
        elif self.kind == 'vncorenlp':
            import py_vncorenlp
            directory = Path(config['vncorenlp_dir']).resolve()
            if not (directory / 'VnCoreNLP-1.2.jar').is_file():
                raise FileNotFoundError('Download VnCoreNLP with the notebook setup cell first.')
            # One Java VM per Python kernel. Reuse a single instance across folds.
            global _VNCORE
            if '_VNCORE' not in globals():
                _VNCORE = (str(directory), py_vncorenlp.VnCoreNLP(
                    annotators=['wseg'], save_dir=str(directory)))
            if _VNCORE[0] != str(directory):
                raise ValueError('Restart the kernel before changing vncorenlp_dir')
            self.tokenize = lambda text: ' '.join(_VNCORE[1].word_segment(text))
        else:
            raise ValueError('segmenter must be pyvi or vncorenlp')

    def __call__(self, texts):
        return [self.tokenize(base.normalize(text)) for text in texts]


def predict_model(model_dir, texts, config, segmenter=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    segmenter = segmenter or Segmenter(config)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    chunks = []
    batch_size = config.get('eval_batch_size', 8)
    try:
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                encoded = tokenizer(segmenter(texts[i:i + batch_size]), padding=True,
                                    truncation=True, max_length=config['max_length'],
                                    return_tensors='pt').to(device)
                chunks.append(torch.sigmoid(model(**encoded).logits.float()).cpu().numpy())
        return check_probabilities(np.concatenate(chunks), len(texts))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def fit_fold(train, directory, config, segmenter):
    """Optional early stopping uses an INTERNAL split, never the OOF fold."""
    import torch
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer, TrainingArguments,
                              EarlyStoppingCallback, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    if not torch.cuda.is_available():
        raise RuntimeError('Select a Colab GPU kernel.')
    set_seed(config['seed'])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    patience = config.get('early_stopping_patience', 0)
    train, stopping = split_for_stopping(train, config['seed'], patience)
    lock_json(directory / 'fit_split.json', {
        'train_ids': train['id'].tolist(),
        'early_stop_ids': [] if stopping is None else stopping['id'].tolist()})
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'],
        revision=config.get('revision', 'main'), use_fast=False)

    class Reviews(torch.utils.data.Dataset):
        def __init__(self, frame):
            texts = segmenter(frame['clean'].tolist())
            lengths = np.array([len(tokenizer.encode(t, truncation=False)) for t in texts])
            print(f'{len(texts)} reviews; truncation={np.mean(lengths > config["max_length"]):.1%}; '
                  f'p95={np.percentile(lengths, 95):.0f} tokens')
            self.encoded = tokenizer(texts, truncation=True, max_length=config['max_length'])
            self.labels = frame[LABELS].to_numpy(dtype=np.float32)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return {**{key: value[index] for key, value in self.encoded.items()},
                    'labels': self.labels[index]}

    train_dataset = Reviews(train)
    stop_dataset = Reviews(stopping) if stopping is not None else None
    padding = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def collate(features):
        batch = padding([{k: v for k, v in f.items() if k != 'labels'} for f in features])
        batch['labels'] = torch.tensor(np.stack([f['labels'] for f in features]), dtype=torch.float32)
        return batch

    def metrics(result):
        logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
        p = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
        return {'absa_f1': base.main_f1(result.label_ids, base.binary_predictions(p))}

    checkpoints = directory / 'checkpoints'
    checkpoint = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint or config['model_name'],
        **({} if checkpoint else {'revision': config.get('revision', 'main')}),
        num_labels=21, problem_type='multi_label_classification',
        id2label=dict(enumerate(LABELS)), label2id={name: j for j, name in enumerate(LABELS)})
    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=config['epochs'],
        learning_rate=config['learning_rate'], weight_decay=0.01,
        warmup_steps=base.training_warmup_steps(len(train_dataset), config),
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config.get('eval_batch_size', 8),
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        eval_strategy='epoch' if patience else 'no', save_strategy='epoch',
        save_total_limit=2, load_best_model_at_end=bool(patience),
        metric_for_best_model='absa_f1' if patience else None,
        greater_is_better=True, fp16=True, bf16=False,
        seed=config['seed'], data_seed=config['seed'], full_determinism=True,
        dataloader_num_workers=0, report_to='none', optim='adamw_torch',
        logging_steps=25)
    trainer = Trainer(model=model, args=args, train_dataset=train_dataset,
        eval_dataset=stop_dataset, processing_class=tokenizer, data_collator=collate,
        compute_metrics=metrics if patience else None,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)] if patience else [])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model(str(directory / 'model'))
        tokenizer.save_pretrained(directory / 'model')
        base.dump_json(directory / 'history.json', trainer.state.log_history)
        result = {'training_seconds_this_session': time.perf_counter() - started,
                  'resumed': bool(checkpoint), 'epochs_completed': trainer.state.epoch,
                  'peak_gpu_memory_gib': torch.cuda.max_memory_allocated() / 1024**3,
                  'revision': getattr(model.config, '_commit_hash', None),
                  'training_rows': len(train), 'early_stop_rows': len(stopping) if patience else 0}
        base.dump_json(directory / 'fit_complete.json', result)
        return result
    finally:
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()


def train_cv(dev, holdout, root, name, config, n_splits=3):
    """Holdout labels never enter model fitting, stopping, or calibration."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    if set(dev['id']) & set(holdout['id']):
        raise ValueError('Development and holdout IDs overlap')
    if not 8 <= config['max_length'] <= 256:
        raise ValueError('PhoBERT max_length must be in [8, 256]')
    root = Path(root)
    refresh_unstarted_source_locks(root)
    directory = root / name
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('Use a simple experiment name')
    directory.mkdir(parents=True, exist_ok=True)
    run = {'config': config, 'n_splits': n_splits, 'dev_hash': signature(dev),
           'holdout_hash': signature(holdout), 'labels': LABELS,
           'code_hash': hashlib.sha256(Path(__file__).read_bytes() +
                                      Path(base.__file__).read_bytes()).hexdigest()}
    lock_json(directory / 'run.json', run)
    dev = dev.reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)
    splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True,
                                        random_state=config['seed'])
    oof = np.full((len(dev), 21), np.nan, dtype=np.float32)
    averaged = np.zeros((len(holdout), 21), dtype=np.float64)
    segmenter = Segmenter(config)
    members, elapsed, inference_seconds = [], 0., 0.
    started = time.perf_counter()
    for fold, (train_index, oof_index) in enumerate(splitter.split(
            np.zeros(len(dev)), dev[LABELS].to_numpy())):
        fold_dir = directory / f'fold_{fold}'
        fold_dir.mkdir(exist_ok=True)
        fold_config = {**config, 'seed': config['seed'] + fold}
        lock_json(fold_dir / 'split.json', {
            'train_ids': dev.iloc[train_index]['id'].tolist(),
            'oof_ids': dev.iloc[oof_index]['id'].tolist(), 'config': fold_config})
        print(f'\n{name}: fold {fold + 1}/{n_splits}')
        if not (fold_dir / 'fit_complete.json').exists():
            fit_fold(dev.iloc[train_index], fold_dir, fold_config, segmenter)
        result = json.loads((fold_dir / 'fit_complete.json').read_text())
        elapsed += result['training_seconds_this_session']
        for filename, frame in [('oof.npy', dev.iloc[oof_index]), ('holdout.npy', holdout)]:
            path = fold_dir / filename
            if not path.exists():
                prediction_started = time.perf_counter()
                probabilities = predict_model(fold_dir / 'model', frame['clean'].tolist(),
                                              fold_config, segmenter)
                base.dump_json(path.with_suffix('.timing.json'), {
                    'seconds': time.perf_counter() - prediction_started})
                save_array(path, probabilities)
        inference_seconds += json.loads((fold_dir / 'holdout.timing.json').read_text())['seconds']
        oof[oof_index] = check_probabilities(np.load(fold_dir / 'oof.npy'), len(oof_index))
        averaged += check_probabilities(np.load(fold_dir / 'holdout.npy'), len(holdout)) / n_splits
        members.append({'path': f'{name}/fold_{fold}/model', 'config': fold_config,
                        'weight': 1 / n_splits})
    check_probabilities(oof, len(dev))
    save_array(directory / 'oof.npy', oof)
    save_array(directory / 'holdout.npy', averaged)
    thresholds, details = calibrate(dev[LABELS].to_numpy(), oof)
    base.dump_json(directory / 'thresholds.json', {'values': thresholds.tolist(), 'labels': details,
        'source': 'development OOF; no holdout labels',
        'oof_f1_fixed': base.main_f1(dev[LABELS], base.binary_predictions(oof)),
        'oof_f1_tuning_score': base.main_f1(dev[LABELS], base.binary_predictions(oof, thresholds))})
    # Side-by-side holdout reports: threshold tuning is scored on different rows.
    scorer = base.load_scorer(root / 'score_absa.py')
    for suffix, threshold in [('fixed', 0.5), ('tuned', thresholds)]:
        base.evaluate(suffix, holdout, averaged, directory, scorer, elapsed, inference_seconds, threshold)
    base.dump_json(directory / 'manifest.json', {
        'kind': 'transformer_ensemble', 'members': members, 'thresholds': thresholds.tolist(),
        'dev_hash': run['dev_hash'], 'holdout_hash': run['holdout_hash'],
        'wall_seconds_this_session': time.perf_counter() - started,
        'timing_note': 'Training totals include last invocation per fold; see history after resume. '
                       'Inference sums original holdout prediction calls including model loading.'})
    return pd.DataFrame([{'experiment': name, 'threshold': suffix,
        **json.loads((directory / f'{suffix}_report.json').read_text())}
        for suffix in ['fixed', 'tuned']]).drop(columns=['theo_khia_canh'])


def blend(dev, holdout, root, names, name='blend', weights=None):
    """Use predeclared weights; calibrate the combined OOF probabilities."""
    root = Path(root)
    if not names or name in names or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Choose nonempty source experiments and a new blend name')
    weights = np.asarray(weights if weights is not None else np.ones(len(names)), dtype=float)
    if weights.shape != (len(names),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Invalid ensemble weights')
    weights /= weights.sum()
    directory = root / name
    directory.mkdir(exist_ok=True)
    lock_json(directory / 'blend.json', {'names': names, 'weights': weights.tolist(),
                                       'dev_hash': signature(dev), 'holdout_hash': signature(holdout)})
    oof, held, members = np.zeros((len(dev), 21)), np.zeros((len(holdout), 21)), []
    training_seconds, inference_seconds = 0., 0.
    for source, weight in zip(names, weights):
        manifest = json.loads((root / source / 'manifest.json').read_text())
        if manifest['dev_hash'] != signature(dev) or manifest['holdout_hash'] != signature(holdout):
            raise ValueError('Cannot blend experiments with different data or row order')
        oof += weight * check_probabilities(np.load(root / source / 'oof.npy'), len(dev))
        held += weight * check_probabilities(np.load(root / source / 'holdout.npy'), len(holdout))
        members.extend([{**m, 'weight': float(weight * m['weight'])} for m in manifest['members']])
        source_report = json.loads((root / source / 'fixed_report.json').read_text())
        training_seconds += source_report['training_seconds']
        inference_seconds += source_report['inference_seconds']
    thresholds, details = calibrate(dev[LABELS].to_numpy(), oof)
    save_array(directory / 'oof.npy', oof)
    save_array(directory / 'holdout.npy', held)
    base.dump_json(directory / 'thresholds.json', {'values': thresholds.tolist(), 'labels': details})
    scorer = base.load_scorer(root / 'score_absa.py')
    for suffix, threshold in [('fixed', 0.5), ('tuned', thresholds)]:
        base.evaluate(suffix, holdout, held, directory, scorer, training_seconds, inference_seconds, threshold)
    base.dump_json(directory / 'manifest.json', {'kind': 'transformer_ensemble', 'members': members,
        'thresholds': thresholds.tolist(), 'dev_hash': signature(dev), 'holdout_hash': signature(holdout)})


def compare_and_select(root, names):
    root = Path(root)
    records = []
    baseline = json.loads((root / 'tfidf_report.json').read_text())
    records.append({'experiment': 'tfidf', 'threshold': 'fixed', **baseline})
    for name in names:
        for suffix in ['fixed', 'tuned']:
            report = json.loads((root / name / f'{suffix}_report.json').read_text())
            records.append({'experiment': name, 'threshold': suffix, **report})
    columns = ['experiment', 'threshold', 'ABSA_F1', 'precision_TB', 'recall_TB', 'accuracy_TB',
               'kappa_TB', 'mcc_TB', 'bal_acc_TB', 'ABSA_F1_CI95']
    table = pd.DataFrame(records)[columns].sort_values('ABSA_F1', ascending=False, kind='stable')
    table.to_csv(root / 'comparison_advanced.csv', index=False, encoding='utf-8-sig')
    best = table.iloc[0]
    if best['experiment'] == 'tfidf':
        manifest = {'kind': 'tfidf', 'path': 'tfidf_logistic.joblib', 'thresholds': [0.5] * 21}
    else:
        manifest = json.loads((root / best['experiment'] / 'manifest.json').read_text())
        if best['threshold'] == 'fixed':
            manifest['thresholds'] = [0.5] * 21
    manifest['selected_experiment'] = best['experiment']
    manifest['selected_threshold'] = best['threshold']
    manifest['selection_note'] = 'Selected on outer holdout; reported winner score is not an independent final estimate.'
    base.dump_json(root / 'selected_advanced.json', manifest)
    return table.reset_index(drop=True)


def export_submission(data_dir, root):
    import joblib
    root, data_dir = Path(root), Path(data_dir)
    selected = json.loads((root / 'selected_advanced.json').read_text())
    test = pd.read_csv(data_dir / 'test_blind.csv', dtype={'id': str}, keep_default_na=False)
    if list(test.columns) != ['id', 'text'] or len(test) != 732 or test['id'].duplicated().any():
        raise ValueError('Unexpected test schema, duplicate IDs, or row count')
    texts = test['text'].map(base.normalize).tolist()
    started = time.perf_counter()
    if selected['kind'] == 'tfidf':
        probabilities = joblib.load(root / selected['path']).predict_proba(texts)
    elif selected['kind'] == 'transformer_ensemble':
        probabilities = np.zeros((len(test), 21), dtype=np.float64)
        if not np.isclose(sum(m['weight'] for m in selected['members']), 1):
            raise ValueError('Ensemble weights must sum to 1')
        for member in selected['members']:
            probabilities += member['weight'] * predict_model(
                root / member['path'], texts, member['config'])
    else:
        raise ValueError('Unknown model kind')
    check_probabilities(probabilities, len(test))
    prediction = base.binary_predictions(probabilities, np.asarray(selected['thresholds']))
    submitted = pd.DataFrame(prediction, columns=LABELS)
    submitted.insert(0, 'id', test['id'].to_numpy())
    path = root / 'submission.csv'
    submitted.to_csv(path, index=False, encoding='utf-8')
    scorer = base.load_scorer(data_dir / 'score_absa.py')
    if scorer.kiem_tra(str(path), str(data_dir / 'test_blind.csv')):
        raise ValueError('Submission format check failed')
    base.dump_json(root / 'submission_metadata.json', {
        'selected': selected, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'prediction_seconds': time.perf_counter() - started, 'rows': len(test)})
    print('Saved submission.csv; test text was not displayed.')
    return path
