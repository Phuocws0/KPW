"""Xuất CSV bằng ensemble 3 fold đã train; không gán nhãn bằng LLM."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time

import numpy as np
import pandas as pd

import absa_pipeline as base
import absa_advanced as advanced


def validate_members(root, model_name):
    root = Path(root).resolve()
    if Path(model_name).name != model_name or model_name in {'.', '..'}:
        raise ValueError('Tên model phải là tên một thư mục trong lần chạy.')
    directory = root / model_name
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('Chưa hoàn tất cả 3 fold. Chờ mục 6 chạy xong rồi xuất CSV.')
    manifest = json.loads(manifest_path.read_text())
    members = manifest.get('members', [])
    if manifest.get('kind') != 'phobert_pair' or len(members) != 3:
        raise ValueError('Cần manifest PhoBERT pair đủ ba fold.')
    if not np.isclose(sum(float(m['weight']) for m in members), 1.):
        raise ValueError('Tổng trọng số ba fold phải bằng 1.')
    if any(not np.isclose(float(m['weight']), 1 / 3) for m in members):
        raise ValueError('Bản này dùng trung bình đều ba fold, không chỉnh trọng số bằng test.')
    if not np.array_equal(np.asarray(manifest.get('thresholds')), np.full(21, .5)):
        raise ValueError('Bản nộp chính dùng ngưỡng 0.5 đã chọn trước.')
    folders, identities = [], []
    for fold, member in enumerate(members):
        folder = (root / member['path']).resolve()
        expected = (directory / f'fold_{fold}/model').resolve()
        if folder != expected or not folder.is_relative_to(root):
            raise ValueError('Đường dẫn model không đúng fold hoặc nằm ngoài lần chạy.')
        complete = folder.parent / 'fit_complete.json'
        if not complete.is_file() or not (folder / 'config.json').is_file():
            raise FileNotFoundError(f'Thiếu model hoàn tất của fold {fold + 1}.')
        fitted = json.loads(complete.read_text())
        if fitted.get('epochs', 0) < 3.99 or fitted.get('averaged_epochs') != [3, 4]:
            raise ValueError('Model chưa đúng recipe trung bình epoch 3 và 4.')
        weights = [p for p in folder.iterdir() if p.is_file() and
                   (p.suffix == '.safetensors' or p.name.startswith('pytorch_model'))]
        if not weights:
            raise FileNotFoundError(f'Thiếu trọng số fold {fold + 1}.')
        identity = {p.name: {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                    for p in folder.iterdir() if p.is_file()}
        folders.append(folder)
        identities.append(identity)
    return directory, manifest, folders, identities


def export_csv(root, model_name, test_path, predictor, checker, expected_aspects):
    directory, manifest, folders, identities = validate_members(root, model_name)
    if manifest.get('aspects') != list(expected_aspects):
        raise ValueError('Mô tả khía cạnh không khớp model. Chạy lại cell setup của đúng notebook.')
    test_path = Path(test_path)
    test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    test = pd.read_csv(test_path, dtype={'id': str}, keep_default_na=False)
    if (list(test.columns) != ['id', 'text'] or len(test) != 732 or test['id'].duplicated().any()
            or test['id'].eq('').any() or test['text'].map(base.normalize).eq('').any()):
        raise ValueError('test_blind.csv cần đúng 732 dòng, cột id/text, không trùng ID hoặc thiếu nội dung.')
    texts = test['text'].map(base.normalize).tolist()
    identity = {'manifest_sha256': hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest(),
                'model_files': identities, 'test_sha256': test_hash,
                'exporter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = directory / 'test_inference' / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    base.dump_json(cache / 'identity.json', identity)
    probabilities = np.zeros((len(test), 21), dtype=float)
    started = time.perf_counter()
    for fold, (member, model) in enumerate(zip(manifest['members'], folders)):
        path = cache / f'fold_{fold}.npy'
        if not path.is_file():
            print(f'Suy luận test bằng fold {fold + 1}/3; không hiển thị nội dung review.', flush=True)
            values = advanced.check_probabilities(predictor(model, texts, member['config']), len(test))
            advanced.save_array(path, values)
        values = advanced.check_probabilities(np.load(path, allow_pickle=False), len(test))
        probabilities += float(member['weight']) * values
    advanced.check_probabilities(probabilities, len(test))
    predictions = base.binary_predictions(probabilities, .5)
    submission = pd.DataFrame(predictions, columns=base.LABELS)
    submission.insert(0, 'id', test['id'].to_numpy())
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = directory / 'submission_exports' / timestamp
    output.mkdir(parents=True)
    pending = output / 'submission_pending.csv'
    submission.to_csv(pending, index=False, encoding='utf-8')
    if checker.kiem_tra(str(pending), str(test_path)):
        raise ValueError('CSV chưa qua kiểm tra định dạng; chưa tạo submission.csv.')
    if hashlib.sha256(test_path.read_bytes()).hexdigest() != test_hash:
        raise ValueError('File test gốc thay đổi trong lúc chạy.')
    destination = output / 'submission.csv'
    pending.replace(destination)
    base.dump_json(output / 'submission_metadata.json', {
        'rows': len(submission), 'columns': len(submission.columns), 'threshold': .5,
        'test_sha256': test_hash, 'manifest_sha256': identity['manifest_sha256'],
        'submission_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
        'inference_seconds_this_call': time.perf_counter() - started,
        'cache': str(cache), 'trained_models': [str(p) for p in folders],
        'training_started': False, 'test_text_displayed': False,
        'format_checked': True, 'uploaded_to_leaderboard': False})
    return destination
