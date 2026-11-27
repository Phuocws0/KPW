"""Chấm checkpoint đã lưu trên OOF fold 1; không có bước huấn luyện."""
from pathlib import Path
import gc
import hashlib
import io
import json
import re
import time
import unicodedata
import zipfile

import numpy as np
import pandas as pd

ASPECTS = ['nhan_vien', 'sach_se', 'vi_tri', 'phong', 'gia_tri', 'an_uong', 'tien_nghi']
LABELS = [f'{a}_{s}' for a in ASPECTS for s in ['nhac', 'khen', 'che']]
FOCUS = ['vi_tri_che', 'gia_tri_che', 'tien_nghi_khen', 'tien_nghi_che']
MODEL_NAME = 'pair_base256_vncore_tienich'


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(text))).strip()


def signature(frame):
    return hashlib.sha256(frame[['id', 'clean'] + LABELS].to_csv(index=False).encode()).hexdigest()


def probabilities(values, n):
    values = np.asarray(values)
    if (values.shape != (n, 21) or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()):
        raise ValueError('Xác suất phải hữu hạn, trong [0, 1], shape (n, 21).')
    return values


def binary(values):
    p = probabilities(values, len(values))
    result = (p >= .5).astype(int).reshape(-1, 7, 3)
    result[:, :, 0] |= result[:, :, 1] | result[:, :, 2]
    return result.reshape(-1, 21)


def main_f1(truth, predicted):
    t = np.asarray(truth).reshape(-1, 7, 3)[:, :, 1:].astype(bool)
    p = np.asarray(predicted).reshape(-1, 7, 3)[:, :, 1:].astype(bool)
    tp = (t & p).sum(axis=0)
    den = t.sum(axis=0) + p.sum(axis=0)
    valid = den > 0
    return float((2 * tp[valid] / den[valid]).mean()) if valid.any() else float('nan')


def read_reference(payload):
    prefix = MODEL_NAME + '/'
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.testzip() is not None:
            raise ValueError('Gói đối chứng không toàn vẹn.')
        run = json.loads(archive.read(prefix + 'run.json'))
        split = json.loads(archive.read(prefix + 'fold_0/split.json'))
        values = np.load(io.BytesIO(archive.read(prefix + 'fold_0/oof.npy')), allow_pickle=False)
    train, val = split['train_ids'], split['oof_ids']
    if (run['labels'] != LABELS or not train or not val or set(train) & set(val)
            or len(train) != len(set(train)) or len(val) != len(set(val))
            or split['config'] != run['config']):
        raise ValueError('Thứ tự nhãn hoặc split đối chứng không hợp lệ.')
    return {'run': run, 'split': split, 'oof': probabilities(values, len(val)),
            'reference_sha256': hashlib.sha256(payload).hexdigest()}


def find_data(root):
    root = Path(root)
    preferred = [root / 'train.csv', root / 'Data/train.csv',
                 root / 'Data_ABSA_forStudent/Data/train.csv']
    found = [p for p in preferred if p.is_file()]
    if not found:
        import os
        for current, directories, files in os.walk(root, followlinks=False):
            current = Path(current)
            directories[:] = [d for d in directories if d not in
                              {'drive', 'sample_data', 'node_modules', '__pycache__'}
                              and not d.startswith('.') and not (current / d).is_symlink()]
            if len(current.relative_to(root).parts) >= 6:
                directories[:] = []
            if 'train.csv' in files:
                found.append(current / 'train.csv')
    if len(found) != 1:
        raise FileNotFoundError('Cần một train.csv trong /content. Điền DATA_PATH nếu có nhiều bản. '
                                + ', '.join(map(str, found)))
    return found[0]


def validation_frame(path, reference, expected_sha256):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('train.csv khác bản gốc đã dùng. Không dùng file đã sửa nhãn.')
    frame = pd.read_csv(path, dtype={'id': str}, keep_default_na=False)
    if list(frame.columns) != ['id', 'text'] + LABELS or frame['id'].duplicated().any():
        raise ValueError('Cấu trúc dữ liệu không đúng.')
    frame['clean'] = frame['text'].map(normalize)
    split, run = reference['split'], reference['run']
    dev_ids = set(split['train_ids']) | set(split['oof_ids'])
    dev = frame[frame['id'].isin(dev_ids)]
    if signature(dev) != run['dev_hash'] or signature(frame[~frame['id'].isin(dev_ids)]) != run['holdout_hash']:
        raise ValueError('Dữ liệu, nhãn hoặc thứ tự khác lần chạy đối chứng.')
    return frame.set_index('id', drop=False).loc[split['oof_ids']].copy()


def has_weights(directory):
    directory = Path(directory)
    return (directory / 'config.json').is_file() and any((directory / name).is_file() for name in
        ['model.safetensors', 'model.safetensors.index.json', 'pytorch_model.bin', 'pytorch_model.bin.index.json'])


def inspect_model(directory, reference):
    directory = Path(directory)
    run = json.loads((directory / 'run.json').read_text())
    split = json.loads((directory / 'fold_0/split.json').read_text())
    expected = reference['run']
    for key in ['config', 'labels', 'aspects', 'dev_hash', 'holdout_hash', 'source']:
        if run.get(key) != expected.get(key):
            raise ValueError(f'Thư mục model khác đối chứng ở {key}.')
    if split != reference['split']:
        raise ValueError('Fold 1 không đúng split hoặc thứ tự ID.')
    records = []
    for path in sorted((directory / 'fold_0/checkpoints').glob('checkpoint-*')):
        state = path / 'trainer_state.json'
        if not has_weights(path) or not state.is_file():
            continue
        values = json.loads(state.read_text())
        epoch = values.get('epoch')
        if epoch is None:
            continue
        records.append({'path': str(path), 'epoch': float(epoch),
                        'global_step': int(values['global_step'])})
    older = [r for r in records if r['epoch'] < expected['config']['epochs'] - .01]
    if not older:
        raise FileNotFoundError('Không còn checkpoint trước epoch cuối. Notebook dừng, không train lại.')
    previous = max(older, key=lambda r: r['global_step'])
    final = directory / 'fold_0/model'
    if not has_weights(final):
        completed = [r for r in records if abs(r['epoch'] - expected['config']['epochs']) < .01]
        if not completed:
            raise FileNotFoundError('Thiếu model cuối để kiểm tra khớp OOF.')
        final = Path(max(completed, key=lambda r: r['global_step'])['path'])
    return records, previous, final


def snapshot_identity(paths):
    # Checkpoint được coi là bất biến. Ghi kích thước/mtime để không dùng nhầm cache.
    result = {}
    for directory in paths:
        directory = Path(directory)
        for path in sorted(directory.iterdir()):
            if path.is_file() and (path.suffix in {'.safetensors', '.bin', '.json', '.txt', '.bpe'}):
                if path.name in {'optimizer.pt', 'scheduler.pt', 'training_args.bin'}:
                    continue
                stat = path.stat()
                result[str(path)] = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    return result


def evaluate_saved(reference, frame, previous, final_model, output_root, predictor):
    if frame['id'].tolist() != reference['split']['oof_ids']:
        raise ValueError('Validation không đúng thứ tự ID.')
    old = reference['oof']
    manifest = {'reference_sha256': reference['reference_sha256'],
                'validation_hash': signature(frame), 'checkpoint': previous,
                'files': snapshot_identity([previous['path'], final_model]),
                'predictor_version': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    output = Path(output_root) / key
    output.mkdir(parents=True, exist_ok=True)
    dump_json(output / 'evaluation_manifest.json', manifest)
    anchor_file = output / 'anchor_check.json'
    if not anchor_file.is_file():
        count = min(32, len(frame))
        print(f'Kiểm tra model cuối trên {count} review trước khi chấm checkpoint.', flush=True)
        anchor = probabilities(predictor(final_model, frame['clean'].tolist()[:count],
                                         reference['run']), count)
        maximum = float(np.abs(anchor - old[:count]).max())
        if maximum > .005:
            raise ValueError(f'Model cuối không khớp OOF (lệch tối đa {maximum:.6f}). '
                             'Kiểm tra trọng số, tokenizer và môi trường; chưa chấm checkpoint.')
        dump_json(anchor_file, {'n_reviews': count, 'max_probability_difference': maximum})
    path = output / 'previous_oof.npy'
    started = time.perf_counter()
    if not path.is_file():
        p = probabilities(predictor(previous['path'], frame['clean'].tolist(), reference['run']), len(frame))
        temp = path.with_suffix('.npy.tmp')
        with temp.open('wb') as stream:
            np.save(stream, p)
        temp.replace(path)
        dump_json(output / 'timing.json', {'inference_seconds': time.perf_counter() - started})
    p = probabilities(np.load(path, allow_pickle=False), len(frame))
    truth, old_y = frame[LABELS].to_numpy(dtype=int), binary(old)
    old_score = main_f1(truth, old_y)
    comparisons, labels = [], []
    for name, values in [(f"epoch_{previous['epoch']:g}", p), ('trung_binh_50_50', (p + old) / 2)]:
        predicted = binary(values)
        rng = np.random.default_rng(42)
        deltas = []
        for _ in range(1000):
            indices = rng.integers(0, len(frame), len(frame))
            deltas.append(main_f1(truth[indices], predicted[indices]) - main_f1(truth[indices], old_y[indices]))
        low, high = map(float, np.percentile(deltas, [2.5, 97.5]))
        comparisons.append({'phuong_an': name, 'ABSA_F1': main_f1(truth, predicted),
                            'chenh_lech_voi_epoch_cuoi': main_f1(truth, predicted) - old_score,
                            'CI95_duoi': low, 'CI95_tren': high})
        for j, label in enumerate(LABELS):
            if label.endswith('_nhac'):
                continue
            row = {'phuong_an': name, 'nhan': label, 'nhan_yeu': label in FOCUS}
            for prefix, value in [('cuoi', old_y[:, j]), ('moi', predicted[:, j])]:
                y, pred = truth[:, j].astype(bool), value.astype(bool)
                tp, fp, fn = (y & pred).sum(), (~y & pred).sum(), (y & ~pred).sum()
                row.update({f'TP_{prefix}': int(tp), f'bo_sot_{prefix}': int(fn), f'bao_nham_{prefix}': int(fp),
                            f'F1_{prefix}': float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.})
            row['chenh_lech_F1'] = row['F1_moi'] - row['F1_cuoi']
            labels.append(row)
    report = {'n_validation': len(frame), 'final_epoch': reference['run']['config']['epochs'],
              'previous_epoch': previous['epoch'], 'final_epoch_F1': old_score,
              'comparisons': comparisons, 'training_started': False, 'threshold': .5,
              'note': 'Chỉ chấm trên OOF fold 1, chưa chấm holdout hoặc test. Chọn phương án trên fold này là bước sàng lọc.'}
    dump_json(output / 'report.json', report)
    pd.DataFrame(labels).to_csv(output / 'label_comparison.csv', index=False, encoding='utf-8-sig')
    dump_json(output / 'validation_ids.json', reference['split']['oof_ids'])
    return output, report


class SavedPredictor:
    def __init__(self, segmenter, fallback_tokenizer):
        self.segmenter = segmenter
        self.fallback_tokenizer = Path(fallback_tokenizer)
        self.review_cache = {}
        self.aspect_cache = {}

    def __call__(self, model_path, texts, run):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from tqdm.auto import tqdm
        if not torch.cuda.is_available():
            raise RuntimeError('Chọn GPU để chấm nhanh. Notebook không huấn luyện model.')
        texts = list(texts)
        if not texts:
            return np.empty((0, 21))
        for text in texts:
            if text not in self.review_cache:
                self.review_cache[text] = ' '.join(self.segmenter.word_segment(normalize(text)))
        aspects = tuple(run['aspects'])
        if aspects not in self.aspect_cache:
            self.aspect_cache[aspects] = [' '.join(self.segmenter.word_segment(normalize(a))) for a in aspects]
        segmented_aspects = self.aspect_cache[aspects]
        reviews = [self.review_cache[t] for t in texts for _ in aspects]
        paired_aspects = segmented_aspects * len(texts)
        model_path = Path(model_path)
        tokenizer_path = model_path if (model_path / 'vocab.txt').is_file() else self.fallback_tokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=False, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).to('cuda')
        if model.config.num_labels != 3:
            del model
            torch.cuda.empty_cache()
            raise ValueError('Cần model pair có ba đầu ra nhắc/khen/chê.')
        model.eval()
        chunks = []
        config = run['config']
        try:
            with torch.inference_mode():
                for start in tqdm(range(0, len(reviews), config['eval_batch_size']), desc=model_path.name):
                    end = start + config['eval_batch_size']
                    batch = tokenizer(reviews[start:end], text_pair=paired_aspects[start:end],
                                      padding=True, truncation='only_first', max_length=config['max_length'],
                                      return_tensors='pt').to('cuda')
                    chunks.append(torch.sigmoid(model(**batch).logits.float()).cpu().numpy())
            return probabilities(np.concatenate(chunks).reshape(len(texts), 21), len(texts))
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
