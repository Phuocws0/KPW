"""Chạy fold 1 ViT5 Large và lấy báo cáo từ Kaggle về KPW."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from subprocess import TimeoutExpired
import time
import zipfile

from kaggle_vit5 import GPU_IMAGE, kaggle, json_bytes


ROOT = Path(__file__).resolve().parent
STAGE = ROOT / '.kaggle-vit5-large'
INPUT = ROOT / '.kaggle-vit5/dataset/kpw_vit5_inputs.zip'
OUT = ROOT / 'ket_qua_vit5_large_evidence_fold1_v1'
NOTEBOOK = 'submission_vit5_large_evidence_fold1_v1.ipynb'
SLUG = 'kpw-vit5-large-evidence-fold1-v1'


def prepare(owner, offline=False):
    paths = {name: ROOT / name for name in ('absa_vit5_large_evidence.py', 'absa_pipeline.py',
        'absa_advanced.py', 'absa_pair_evidence_data500.py', 'absa_pair_v2_rdrop.py')}
    paths['score_absa.py'] = ROOT / 'Data_ABSA_forStudent/Data/score_absa.py'
    paths['vit5_base.npy'] = ROOT / 'vit5_fold1_du_doan_fold1.npy'
    wheels = ROOT / '.kaggle-vit5/assets/wheels'
    paths.update({f'wheels/{path.name}': path for path in wheels.glob('*.whl')})
    if offline:
        upstream = STAGE / 'assets/vit5-large'
        with (upstream / 'pytorch_model.bin').open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != '7280b94e09c9413d78d33f985255d29368cb7510e65a09b77b64fbc60f7ef5f6':
                raise ValueError('Checkpoint local khác trọng số do VietAI công bố.')
        encoder = STAGE / 'assets/vit5-large-encoder'
        if (encoder / 'model.safetensors').is_file():
            for name in ('config.json', 'model.safetensors', 'spiece.model', 'tokenizer.json',
                         'tokenizer_config.json', 'special_tokens_map.json'):
                paths[f'vit5-large/{name}'] = encoder / name
        else:
            for name in ('config.json', 'spiece.model', 'tokenizer.json', 'pytorch_model.bin'):
                paths[f'vit5-large/{name}'] = upstream / name

    with zipfile.ZipFile(INPUT) as previous:
        files = {name: previous.read(name) for name in ('official_fold1.csv', 'phobert_fold1.npy')}
        split = json.loads(previous.read('split.json'))
        files['split.json'] = json_bytes({key: split[key] for key in ('train_ids', 'oof_ids')})
        expected = json.loads(previous.read('kpw_vit5_inputs.json'))
    with (ROOT / 'Data_ABSA_forStudent/Data/train.csv').open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['train_csv_sha256']:
            raise ValueError('Train gốc khác bản đã dùng ở fold 1 trước.')
    hashes = {name: hashlib.sha256(payload).hexdigest() for name, payload in files.items()}
    for name, path in paths.items():
        with path.open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = json_bytes({'sha256': hashes})
    digest = hashlib.sha256(manifest).hexdigest()
    dataset = f'{owner}/kpw-vit5-large-fold1-{digest[:12]}'
    dataset_dir, kernel_dir = STAGE / 'dataset', STAGE / 'kernel'
    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = STAGE / 'fingerprint'
    package = dataset_dir / 'kpw_vit5_large_inputs.zip'
    if not package.exists() or not fingerprint.exists() or fingerprint.read_text() != digest:
        pending = STAGE / 'bundle.part'
        with zipfile.ZipFile(pending, 'w') as archive:
            for name, payload in files.items():
                archive.writestr(name, payload, compress_type=zipfile.ZIP_DEFLATED)
            for name, path in paths.items():
                archive.write(path, name)
            archive.writestr('kpw_vit5_large_inputs.json', manifest)
        pending.replace(package)
        fingerprint.write_text(digest)
    (dataset_dir / 'dataset-metadata.json').write_bytes(json_bytes({
        'id': dataset, 'title': dataset.split('/')[1], 'licenses': [{'name': 'other'}],
        'description': 'Private validation and training inputs for ABSA fold 1. Source licenses apply.',
    }))
    nb = json.loads((ROOT / NOTEBOOK).read_bytes())
    setup = next(cell for cell in nb['cells'] if cell['id'] == 'setup')
    setup['source'] = ''.join(setup['source']).replace('EXPECTED_SHA = None', f'EXPECTED_SHA = {digest!r}').splitlines(keepends=True)
    (kernel_dir / NOTEBOOK).write_bytes(json_bytes(nb))
    (kernel_dir / 'kernel-metadata.json').write_bytes(json_bytes({
        'id': f'{owner}/{SLUG}', 'title': 'KPW ViT5 Large Evidence Fold1 V1', 'code_file': NOTEBOOK,
        'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'machine_shape': 'NvidiaTeslaT4', 'enable_gpu': True, 'enable_internet': not offline,
        'docker_image': GPU_IMAGE, 'dataset_sources': [dataset], 'competition_sources': [], 'kernel_sources': [],
    }))
    return dataset


def status(kernel):
    response = kaggle('kernels', 'status', kernel, check=False)
    match = re.search(r'has status "(?:KernelWorkerStatus\.)?(\w+)"', response.stdout)
    return match.group(1).upper() if match else None


def start(owner, offline):
    kernel = f'{owner}/{SLUG}'
    current = status(kernel)
    if current in ('QUEUED', 'PENDING', 'RUNNING', 'COMPLETE'):
        print(f'{kernel}: {current}', flush=True)
        return
    dataset = prepare(owner, offline)
    listed = kaggle('datasets', 'list', '--mine', '--search', dataset.split('/')[1], '-v')
    if not any(row.get('ref') == dataset for row in csv.DictReader(io.StringIO(listed.stdout))):
        uploaded = kaggle('datasets', 'create', '-p', STAGE / 'dataset', '-q', timeout=1800)
        if 'private Dataset is being created' not in uploaded.stdout:
            raise RuntimeError(uploaded.stdout.strip() or uploaded.stderr.strip())
    for _ in range(60):
        response = kaggle('datasets', 'status', dataset, '--format', 'json', check=False)
        if response.returncode == 0 and json.loads(response.stdout)['status'] == 'ready':
            break
        time.sleep(5)
    else:
        raise RuntimeError(f'Dataset chưa sẵn sàng: {dataset}')
    response = kaggle('kernels', 'push', '-p', STAGE / 'kernel', '--accelerator', 'NvidiaTeslaT4', '-t', '43200')
    if 'successfully pushed' not in response.stdout or 'not valid dataset sources' in response.stdout:
        raise RuntimeError(response.stdout.strip() or response.stderr.strip())
    print(response.stdout.strip(), flush=True)


def download(kernel):
    OUT.mkdir(exist_ok=True)
    kaggle('kernels', 'output', kernel, '-p', OUT, '--file-pattern', r'(^|/)bao_cao\.zip$')
    with zipfile.ZipFile(OUT / 'bao_cao.zip') as archive:
        if 'ket_qua_fold1.json' not in archive.namelist() or archive.testzip() is not None:
            raise ValueError('Báo cáo Kaggle bị thiếu hoặc bị lỗi.')
        for name in archive.namelist():
            if Path(name).name != name:
                raise ValueError('Tên file trong báo cáo không hợp lệ.')
            (OUT / name).write_bytes(archive.read(name))
    print((OUT / 'ket_qua_fold1.json').read_text(), flush=True)
    log = kaggle('kernels', 'logs', kernel)
    (OUT / 'kaggle.log').write_text(log.stdout, encoding='utf-8')
    print('Đang tải checkpoint và tokenizer.', flush=True)
    kaggle('kernels', 'output', kernel, '-p', OUT, '--file-pattern', r'^model/[^/]+$', timeout=1800)
    model = OUT / 'model'
    required = ('config.json', 'model.safetensors', 'tokenizer_config.json')
    if any(not (model / name).is_file() for name in required) or not any(
        (model / name).is_file() for name in ('tokenizer.json', 'spiece.model')
    ):
        raise ValueError(f'Thiếu checkpoint hoặc tokenizer trong {model}.')

    source = OUT / 'source'
    source.mkdir(exist_ok=True)
    with zipfile.ZipFile(STAGE / 'dataset/kpw_vit5_large_inputs.zip') as package:
        for name in package.namelist():
            if Path(name).name == name and (name.endswith('.py') or name == 'kpw_vit5_large_inputs.json'):
                (source / name).write_bytes(package.read(name))
    for name in (NOTEBOOK, 'kernel-metadata.json'):
        shutil.copy2(STAGE / 'kernel' / name, source / name)
    (OUT / 'download_complete.json').write_bytes(json_bytes({
        'kernel': kernel, 'summary': 'ket_qua_fold1.json', 'model': model.name,
        'weights_bytes': (model / 'model.safetensors').stat().st_size,
    }))
    print(f'Đã lưu báo cáo, log, mã chạy và model tại {OUT}', flush=True)


def watch(kernel):
    printed = None
    fallback = OUT / 'offline_retry.log'
    for _ in range(800):
        current = status(kernel)
        if current and current != printed:
            print(f'{kernel}: {current}', flush=True)
            printed = current
        if current == 'COMPLETE':
            for delay in (0, 20, 60):
                time.sleep(delay)
                try:
                    download(kernel)
                    return
                except (OSError, ValueError, RuntimeError, TimeoutExpired, zipfile.BadZipFile) as exc:
                    print(f'Lỗi khi tải kết quả: {exc}', flush=True)
            raise RuntimeError('Đã hết lượt tải kết quả từ Kaggle.')
        if current in ('ERROR', 'CANCELLED', 'FAILED'):
            OUT.mkdir(exist_ok=True)
            log = kaggle('kernels', 'logs', kernel, check=False)
            body = log.stdout or log.stderr
            (OUT / 'kaggle_error.log').write_text(body, encoding='utf-8')
            lower = body.lower()
            download_failed = 'localentrynotfounderror' in lower or ('huggingface.co' in lower and any(
                message in lower for message in ('connectionerror', 'readtimeout', 'name resolution',
                                                  'network is unreachable', 'couldn\'t connect')))
            if current == 'ERROR' and download_failed and not fallback.exists():
                fallback.write_text('Tải checkpoint từ Hugging Face bị lỗi. Thử một lần với gói offline.\n',
                                    encoding='utf-8')
                print(fallback.read_text().strip(), flush=True)
                start(kernel.split('/')[0], offline=True)
                time.sleep(60)
                continue
            raise RuntimeError(f'{current}: {OUT / "kaggle_error.log"}')
        time.sleep(60)
    raise TimeoutError('Hết thời gian theo dõi Kaggle.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start', 'status', 'logs', 'output', 'watch'))
    parser.add_argument('--owner', default='phuoctv123')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    kernel = f'{args.owner}/{SLUG}'
    if args.command == 'start':
        start(args.owner, args.offline)
    elif args.command == 'watch':
        watch(kernel)
    elif args.command == 'output':
        download(kernel)
    else:
        print(kaggle('kernels', args.command, kernel).stdout)
