"""ABSA: baseline + PhoBERT; test text is never printed or sent to an LLM."""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import random
import re
import time
import unicodedata

import numpy as np
import pandas as pd

ASPECTS = ['nhan_vien', 'sach_se', 'vi_tri', 'phong', 'gia_tri', 'an_uong', 'tien_nghi']
LABELS = [f'{a}_{s}' for a in ASPECTS for s in ['nhac', 'khen', 'che']]


def training_warmup_steps(training_rows, config):
    """10% of optimizer updates, as integer steps supported by Transformers 4/5.

    This pipeline targets one Colab GPU. Keep the final partial batch and
    accumulation group when calculating the epoch length.
    """
    batches = math.ceil(training_rows / config['batch_size'])
    updates_per_epoch = math.ceil(batches / config['gradient_accumulation_steps'])
    return math.ceil(updates_per_epoch * config['epochs'] * 0.1)


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(text))).strip()


def binary_predictions(probabilities, threshold=0.5):
    p = np.asarray(probabilities)
    if p.ndim != 2 or p.shape[1] != 21 or not np.isfinite(p).all():
        raise ValueError('Expected finite probabilities with shape (n, 21)')
    y = (p >= threshold).astype(np.int64).reshape(-1, 7, 3)
    y[:, :, 0] |= y[:, :, 1] | y[:, :, 2]
    return y.reshape(-1, 21)


def main_f1(truth, prediction):
    # Same absent-label convention as the instructor's scorer.
    t = np.asarray(truth).reshape(-1, 7, 3)[:, :, 1:].astype(bool)
    p = np.asarray(prediction).reshape(-1, 7, 3)[:, :, 1:].astype(bool)
    tp = (t & p).sum(axis=0)
    denominator = 2 * tp + (~t & p).sum(axis=0) + (t & ~p).sum(axis=0)
    valid = denominator > 0
    return float((2 * tp[valid] / denominator[valid]).mean()) if valid.any() else float('nan')


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def load_scorer(path):
    spec = importlib.util.spec_from_file_location('instructor_score', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.COLS != LABELS:
        raise ValueError('Label order differs from score_absa.py')
    return module


def prepare(data_dir, output_dir, seed=42, validation_size=0.2):
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    scorer = load_scorer(data_dir / 'score_absa.py')
    raw = (data_dir / 'train.csv').read_bytes()
    df = pd.read_csv(data_dir / 'train.csv', dtype={'id': str}, keep_default_na=False)
    if list(df.columns) != ['id', 'text'] + LABELS:
        raise ValueError('Unexpected train columns/order')
    if df['id'].duplicated().any() or df['text'].map(normalize).eq('').any():
        raise ValueError('Duplicate IDs or empty training texts')
    if not df[LABELS].isin([0, 1]).all().all():
        raise ValueError('Invalid training labels')
    df['clean'] = df['text'].map(normalize)
    # Do not allow identical normalized reviews to leak across the split.
    if df['clean'].duplicated().any():
        raise ValueError('Duplicate normalized texts: group-aware splitting is needed')
    y = df[LABELS].to_numpy(dtype=np.int64)
    shaped = y.reshape(-1, 7, 3)
    if ((shaped[:, :, 0] == 0) & (shaped[:, :, 1:].any(axis=2))).any():
        raise ValueError('Training labels violate mention constraints')
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=validation_size, random_state=seed)
    train_index, val_index = next(splitter.split(df['clean'], y))
    train, val = df.iloc[train_index].copy(), df.iloc[val_index].copy()
    output_dir.mkdir(parents=True, exist_ok=True)
    split = {
        'train_sha256': hashlib.sha256(raw).hexdigest(), 'seed': seed,
        'validation_size': validation_size,
        'train_ids': train['id'].tolist(), 'validation_ids': val['id'].tolist(),
    }
    split_path = output_dir / 'split.json'
    if split_path.exists() and json.loads(split_path.read_text()) != split:
        raise ValueError('Existing run has a different split. Use a new output directory.')
    dump_json(split_path, split)
    print(f'Train: {len(train)} | Validation: {len(val)} | Labels: {len(LABELS)}')
    print('Positive-label counts in validation:')
    print(val[LABELS].sum().to_string())
    return train, val, scorer


def evaluate(name, val, probabilities, output_dir, scorer, train_seconds, inference_seconds,
             threshold=0.5):
    output_dir = Path(output_dir)
    prediction = binary_predictions(probabilities, threshold)
    truth = val[['id'] + LABELS].reset_index(drop=True)
    submitted = pd.DataFrame(prediction, columns=LABELS)
    submitted.insert(0, 'id', val['id'].to_numpy())
    submitted.to_csv(output_dir / f'{name}_validation.csv', index=False, encoding='utf-8')
    np.save(output_dir / f'{name}_validation_probabilities.npy', probabilities)
    report = scorer.report(truth, submitted, n_boot=1000)
    report.update(training_seconds=float(train_seconds), inference_seconds=float(inference_seconds))
    dump_json(output_dir / f'{name}_report.json', report)
    scorer.show(report)
    rows = []
    actual = val[LABELS].to_numpy()
    for index in np.flatnonzero((actual != prediction).any(axis=1)):
        wrong = np.flatnonzero(actual[index] != prediction[index])
        rows.append({
            'id': val.iloc[index]['id'], 'text': val.iloc[index]['text'],
            'wrong_labels': ', '.join(LABELS[j] for j in wrong),
            'true_positive_labels': ', '.join(LABELS[j] for j in np.flatnonzero(actual[index])),
            'predicted_positive_labels': ', '.join(LABELS[j] for j in np.flatnonzero(prediction[index])),
            'nhan_xet': '',
        })
    pd.DataFrame(rows, columns=['id', 'text', 'wrong_labels', 'true_positive_labels',
                               'predicted_positive_labels', 'nhan_xet']).to_csv(
        output_dir / f'{name}_errors.csv', index=False, encoding='utf-8-sig')
    print(f'{len(rows)} validation errors exported; review at least 5 and fill nhan_xet.')
    return report


def baseline(train, val, output_dir, scorer, seed=42):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.linear_model import LogisticRegression
    model = Pipeline([
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)),
            ('char', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2,
                                    sublinear_tf=True, max_features=50000)),
        ])),
        ('classifier', OneVsRestClassifier(LogisticRegression(
            C=4.0, solver='liblinear', max_iter=1000, random_state=seed), n_jobs=1)),
    ])
    start = time.perf_counter()
    model.fit(train['clean'], train[LABELS].to_numpy())
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    probabilities = model.predict_proba(val['clean'])
    inference_seconds = time.perf_counter() - start
    joblib.dump(model, Path(output_dir) / 'tfidf_logistic.joblib')
    return evaluate('tfidf', val, probabilities, output_dir, scorer, train_seconds, inference_seconds)


def finetune(train, val, output_dir, scorer, config):
    import torch
    from pyvi import ViTokenizer
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    if not torch.cuda.is_available():
        raise RuntimeError('Select the Colab GPU kernel before training')
    if not 8 <= config['max_length'] <= 256:
        raise ValueError('PhoBERT supports at most 256 tokens')
    set_seed(config['seed'])
    output_dir = Path(output_dir)
    config_path = output_dir / 'training_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Training configuration changed; use a new output directory')
    dump_json(config_path, config)
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'], use_fast=False)

    class Reviews(torch.utils.data.Dataset):
        def __init__(self, frame):
            segmented = [ViTokenizer.tokenize(t) for t in frame['clean']]
            lengths = [len(tokenizer.encode(t, truncation=False)) for t in segmented]
            print(f'{len(frame)} reviews: {np.mean(np.array(lengths) > config["max_length"]):.1%} '
                  f'exceed {config["max_length"]} tokens; p95={np.percentile(lengths, 95):.0f}')
            self.encodings = tokenizer(segmented, truncation=True, max_length=config['max_length'])
            self.labels = frame[LABELS].to_numpy(dtype=np.float32)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {key: value[index] for key, value in self.encodings.items()}
            item['labels'] = self.labels[index].tolist()
            return item

    train_dataset, val_dataset = Reviews(train), Reviews(val)
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
    # A checkpoint's model config also preserves the original base-model revision.
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint or config['model_name'], num_labels=len(LABELS),
        problem_type='multi_label_classification',
        id2label=dict(enumerate(LABELS)), label2id={c: i for i, c in enumerate(LABELS)})
    model.config.use_cache = False
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def collate(features):
        # Explicit float labels ensure BCE loss, including with different library versions.
        label_values = [f.pop('labels') for f in features]
        batch = collator(features)
        batch['labels'] = torch.tensor(label_values, dtype=torch.float32)
        return batch

    def metrics(result):
        logits = result.predictions[0] if isinstance(result.predictions, tuple) else result.predictions
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
        return {'absa_f1': main_f1(result.label_ids, binary_predictions(probabilities))}

    args = TrainingArguments(
        output_dir=str(checkpoint_dir), num_train_epochs=config['epochs'],
        per_device_train_batch_size=config['batch_size'], per_device_eval_batch_size=16,
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        learning_rate=config['learning_rate'], weight_decay=0.01,
        warmup_steps=training_warmup_steps(len(train_dataset), config),
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model='absa_f1', greater_is_better=True,
        fp16=True, bf16=False, seed=config['seed'], data_seed=config['seed'],
        full_determinism=True, dataloader_num_workers=0, report_to='none', logging_steps=25,
        optim='adamw_torch')
    trainer = Trainer(model=model, args=args, train_dataset=train_dataset, eval_dataset=val_dataset,
                      data_collator=collate, processing_class=tokenizer, compute_metrics=metrics)
    if checkpoint:
        print('Resuming:', checkpoint)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train(resume_from_checkpoint=checkpoint)
    training_seconds = time.perf_counter() - start
    best_dir = output_dir / 'phobert_best'
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(best_dir)
    trainer.save_state()
    start = time.perf_counter()
    predicted = trainer.predict(val_dataset)
    inference_seconds = time.perf_counter() - start
    logits = predicted.predictions[0] if isinstance(predicted.predictions, tuple) else predicted.predictions
    probabilities = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    report = evaluate('phobert', val, probabilities, output_dir, scorer,
                      training_seconds, inference_seconds)
    report['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated() / 1024**3
    report['timing_note'] = 'Training time for this invocation only; exclude earlier runs if resumed.'
    dump_json(output_dir / 'phobert_report.json', report)
    dump_json(output_dir / 'training_history.json', trainer.state.log_history)
    return report


def compare(output_dir):
    output_dir = Path(output_dir)
    reports = {name: json.loads((output_dir / f'{name}_report.json').read_text())
               for name in ['tfidf', 'phobert']}
    keys = ['ABSA_F1', 'precision_TB', 'recall_TB', 'accuracy_TB', 'kappa_TB', 'mcc_TB',
            'bal_acc_TB', 'ABSA_F1_CI95', 'training_seconds', 'inference_seconds']
    table = pd.DataFrame({name: {k: r[k] for k in keys} for name, r in reports.items()}).T
    table.to_csv(output_dir / 'comparison.csv', encoding='utf-8-sig')
    selected = max(reports, key=lambda name: reports[name]['ABSA_F1'])
    dump_json(output_dir / 'selected_model.json', {'model': selected, 'threshold': 0.5,
              'selection': 'highest ABSA-F1 on the fixed validation; ties prefer tfidf'})
    print('Candidate selected from validation:', selected)
    print('This is a first experiment; validation >= 0.80 does not guarantee private >= 0.80.')
    return table


def export_submission(data_dir, output_dir):
    """Only trained local models predict test labels; do not print test text."""
    import joblib
    import torch
    from pyvi import ViTokenizer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    scorer = load_scorer(data_dir / 'score_absa.py')
    test = pd.read_csv(data_dir / 'test_blind.csv', dtype={'id': str}, keep_default_na=False)
    if list(test.columns) != ['id', 'text'] or test['id'].duplicated().any() or len(test) != 732:
        raise ValueError('Unexpected test structure, duplicate IDs, or wrong row count')
    selected = json.loads((output_dir / 'selected_model.json').read_text())
    texts = test['text'].map(normalize).tolist()
    start = time.perf_counter()
    if selected['model'] == 'tfidf':
        model = joblib.load(output_dir / 'tfidf_logistic.joblib')
        probabilities = model.predict_proba(texts)
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        config = json.loads((output_dir / 'training_config.json').read_text())
        tokenizer = AutoTokenizer.from_pretrained(output_dir / 'phobert_best', use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(output_dir / 'phobert_best').to(device)
        model.eval()
        chunks = []
        with torch.inference_mode():
            for start_index in range(0, len(texts), 16):
                segmented = [ViTokenizer.tokenize(t) for t in texts[start_index:start_index + 16]]
                batch = tokenizer(segmented, return_tensors='pt', padding=True,
                                  truncation=True, max_length=config['max_length']).to(device)
                chunks.append(torch.sigmoid(model(**batch).logits.float()).cpu().numpy())
        probabilities = np.concatenate(chunks)
    prediction = binary_predictions(probabilities, selected['threshold'])
    submission = pd.DataFrame(prediction, columns=LABELS)
    submission.insert(0, 'id', test['id'].to_numpy())
    path = output_dir / 'submission.csv'
    submission.to_csv(path, index=False, encoding='utf-8')
    if scorer.kiem_tra(str(path), str(data_dir / 'test_blind.csv')):
        raise ValueError('Submission failed instructor format checks')
    dump_json(output_dir / 'submission_metadata.json', {
        'model': selected['model'], 'rows': len(submission),
        'prediction_pipeline_seconds': time.perf_counter() - start,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    })
    print('Saved submission.csv; no test text displayed.')
    return path
