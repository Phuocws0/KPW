"""Chuẩn bị, chạy và lấy báo cáo fold 1 PhoBERT trên Kaggle."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import zipfile

from kaggle_vit5 import CLI, GPU_IMAGE, json_bytes, kaggle


ROOT = Path(__file__).resolve().parent
STAGE = ROOT / '.kaggle-phobert-large'
SHARED_ASSETS = STAGE / 'assets'
OUTPUT = ROOT / 'ket_qua_phobert_large_data500_fold1_v1'
NOTEBOOK = 'submission_phobert_large_data500_fold1_v1.ipynb'
SLUG = 'kpw-phobert-large-data500-fold1-v1'
TITLE = 'KPW PhoBERT Large Data500 Fold1 V1'
MODEL_NAME = 'vinai/phobert-large'
EXTRA_MODULES = ()
WITH_HOLDOUT = False
OFFLINE_ASSETS = None
REVISION = '70e2cfcd3cce29c970aee4954ea34a32bb30afdc'
WEIGHT_SHA256 = '4be3329449abd3a6865d7936625f1474187b15b59a67c2fecb5a639226a94d6f'
BASE_RUN = ROOT / 'ket_qua_evidence_data500_clean_v2_v1/ket_qua_evidence_data500_clean_v2_v1'
BASELINE = BASE_RUN / 'pair_phobert_v2_rdrop_evidence_data500_clean_v2_v1/fold_0'


def prepare(owner, offline=False):
    staging_dataset = STAGE / 'dataset'
    staging_notebook = STAGE / 'kernel'
    staging_dataset.mkdir(parents=True, exist_ok=True)
    staging_notebook.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'Data_ABSA_forStudent/Data'
    baseline_input = json.loads((BASE_RUN / 'data_manifest.json').read_text())
    original_hashes = baseline_input['original_files']
    for name, expected in original_hashes.items():
        with (source / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'{name} khác với dữ liệu của lần chạy đối chứng.')

    split = json.loads((BASELINE / 'split.json').read_text())
    ids = split['train_ids'] + split['oof_ids']
    if len(ids) != 3750 or len(set(ids)) != 3750:
        raise ValueError('Danh sách ID fold 1 không hợp lệ.')
    with (source / 'train.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = {row['id']: row for row in reader}
    extracted = io.StringIO(newline='')
    writer = csv.DictWriter(extracted, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(rows[rid] for rid in ids)

    paths = {'split.json': BASELINE / 'split.json', 'phobert_fold1.npy': BASELINE / 'oof.npy',
             'score_absa.py': source / 'score_absa.py',
             'data500_clean_v2.csv': ROOT / 'du_lieu_bo_sung_v2/data500_clean_v2.csv'}
    payload = {'official_fold1.csv': extracted.getvalue().encode()}
    held_metadata = {}
    if WITH_HOLDOUT:
        reference = ROOT / 'ket_qua_phobert_vit5_holdout_v1'
        held_ids = json.loads((reference / 'holdout_ids.json').read_text())
        if len(held_ids) != 938 or len(set(held_ids)) != 938 or set(held_ids) != rows.keys() - set(ids):
            raise ValueError('ID holdout khác split đã chốt.')
        held = io.StringIO(newline='')
        writer = csv.DictWriter(held, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows[rid] for rid in held_ids)
        payload['holdout.csv'] = held.getvalue().encode()
        paths['base_v2_holdout.npy'] = reference / 'phobert_holdout.npy'
        scores = json.loads((reference / 'bao_cao_ensemble_holdout.json').read_text())['ABSA_F1']
        held_metadata = {'holdout_hash': baseline_input['holdout_hash'], 'baseline_holdout_f1': scores['phobert_base_v2_clean']}
    for name in ('absa_phobert_large.py', 'absa_pipeline.py', 'absa_advanced.py', 'absa_pair_v2_rdrop.py',
                 'absa_pair_evidence_data500.py', 'absa_evidence_head.py', *EXTRA_MODULES):
        paths[name] = ROOT / name
    for root in (ROOT / '.kaggle-vit5/assets', SHARED_ASSETS):
        for path in (root / 'wheels').glob('*.whl'):
            paths[path.relative_to(root).as_posix()] = path
    for name in ('vncorenlp/VnCoreNLP-1.2.jar',
                 'vncorenlp/models/wordsegmenter/vi-vocab', 'vncorenlp/models/wordsegmenter/wordsegmenter.rdr'):
        paths[name] = SHARED_ASSETS / name
    jre = SHARED_ASSETS / 'jre.tar.gz'
    if jre.is_file():
        # Kaggle giải nén đệ quy các file có đuôi .tar.gz khi tạo dataset.
        paths['java_runtime.bin'] = jre
    model_dir = MODEL_NAME.rsplit('/', 1)[-1]
    if offline:
        for name in ('config.json', 'vocab.txt', 'bpe.codes', 'pytorch_model.bin'):
            paths[f'{model_dir}/{name}'] = (OFFLINE_ASSETS or STAGE / 'assets') / model_dir / name
    files = {name: hashlib.sha256(content).hexdigest() for name, content in payload.items()}
    for name, path in paths.items():
        with path.open('rb') as stream:
            files[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if files['data500_clean_v2.csv'] != baseline_input['extra_csv_sha256']:
        raise ValueError('Data500 khác bản dùng cho PhoBERT Base v2.')
    if offline and files[f'{model_dir}/pytorch_model.bin'] != WEIGHT_SHA256:
        raise ValueError('Trọng số PhoBERT offline không khớp phiên bản VinAI.')
    meta = json_bytes({'revision': REVISION, 'model_name': MODEL_NAME, 'original_sha256': original_hashes, 'files': files,
        **held_metadata,
        'baseline_f1': json.loads((BASELINE / 'oof_report.json').read_text())['ABSA_F1']})
    digest = hashlib.sha256(meta).hexdigest()
    dataset = f'{owner}/kpw-{model_dir}-fold1-{digest[:12]}'
    print(f'Đã chốt dữ liệu và checkpoint: {dataset}', flush=True)
    bundle = staging_dataset / 'kpw_large_inputs.zip'
    fingerprint = STAGE / 'archive_sha256.txt'
    if not bundle.is_file() or not fingerprint.is_file() or fingerprint.read_text() != digest:
        pending = STAGE / 'large_inputs.tmp'
        with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_STORED) as archive:
            for name, path in paths.items():
                archive.write(path, name)
            for name, content in payload.items():
                archive.writestr(name, content, compress_type=zipfile.ZIP_DEFLATED)
            archive.writestr('kpw_large_inputs.json', meta)
        pending.replace(bundle)
        fingerprint.write_text(digest)
    (staging_dataset / 'dataset-metadata.json').write_bytes(json_bytes({
        'id': dataset, 'title': dataset.split('/')[1], 'licenses': [{'name': 'other'}],
        'description': 'Private fold 1 inputs for PhoBERT. Original licenses apply.',
    }))
    notebook = json.loads((ROOT / NOTEBOOK).read_text())
    setup = next(cell for cell in notebook['cells'] if cell['id'] == 'setup')
    setup['source'] = ''.join(setup['source']).replace('EXPECTED_SHA = None', f'EXPECTED_SHA = {digest!r}').splitlines(keepends=True)
    (staging_notebook / NOTEBOOK).write_bytes(json_bytes(notebook))
    (staging_notebook / 'kernel-metadata.json').write_bytes(json_bytes({
        'id': f'{owner}/{SLUG}', 'title': TITLE, 'code_file': NOTEBOOK,
        'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'enable_gpu': True, 'enable_internet': not offline, 'machine_shape': 'NvidiaTeslaT4',
        'docker_image': GPU_IMAGE, 'dataset_sources': [dataset],
        'competition_sources': [], 'kernel_sources': [],
    }))
    return dataset, digest


def start(owner, offline=False):
    kernel = f'{owner}/{SLUG}'
    current = kaggle('kernels', 'status', kernel, check=False)
    if current.returncode == 0 and re.search(r'\.(QUEUED|PENDING|RUNNING|COMPLETE)"', current.stdout):
        print(current.stdout.strip())
        return
    dataset, _ = prepare(owner, offline)
    listed = kaggle('datasets', 'list', '--mine', '--search', dataset.split('/')[1], '-v')
    if not any(row.get('ref') == dataset for row in csv.DictReader(io.StringIO(listed.stdout))):
        print('Đang upload gói private lên Kaggle.', flush=True)
        uploaded = kaggle('datasets', 'create', '-p', STAGE / 'dataset', '-q', timeout=1800)
        print(uploaded.stdout.strip(), flush=True)
        if 'private Dataset is being created' not in uploaded.stdout:
            raise RuntimeError(uploaded.stdout.strip() or uploaded.stderr.strip())
    for _ in range(60):
        response = kaggle('datasets', 'status', dataset, '--format', 'json', check=False)
        if response.returncode == 0 and json.loads(response.stdout)['status'] == 'ready':
            break
        time.sleep(5)
    else:
        raise RuntimeError(f'Dataset chưa sẵn sàng: {dataset}')
    mounted = kaggle('datasets', 'files', dataset, '--format', 'json', '--page-size', '200')
    names = {item['name'] for item in json.loads(mounted.stdout)}
    with zipfile.ZipFile(STAGE / 'dataset/kpw_large_inputs.zip') as archive:
        expected = set(archive.namelist())
    if 'kpw_large_inputs.zip' not in names and not expected.issubset(names):
        missing = ', '.join(sorted(expected - names))
        raise ValueError(f'Dataset Kaggle thiếu file sau khi upload: {missing}')
    response = kaggle('kernels', 'push', '-p', STAGE / 'kernel', '--accelerator', 'NvidiaTeslaT4', '-t', '43200')
    print(response.stdout.strip(), flush=True)
    if 'successfully pushed' not in response.stdout or 'not valid dataset sources' in response.stdout:
        raise RuntimeError(response.stdout.strip() or response.stderr.strip())
    print(kaggle('kernels', 'status', kernel).stdout.strip(), flush=True)


def download(kernel):
    OUTPUT.mkdir(exist_ok=True)
    print(kaggle('kernels', 'output', kernel, '-p', OUTPUT,
                 '--file-pattern', r'(^|/)(bao_cao\.zip|[^/]+\.log)$').stdout.strip(), flush=True)
    with zipfile.ZipFile(OUTPUT / 'bao_cao.zip') as archive:
        required = {'ket_qua_fold1.json', 'so_sanh_14_nhan.csv', 'so_sanh_4_nhan.csv',
                    'recall_khen_che.csv', 'bat_du_ca_khen_va_che.csv', 'oof.npy'}
        if WITH_HOLDOUT:
            required.update(('bao_cao_holdout.json', 'holdout_ids.json', 'holdout.npy'))
        if not required.issubset(archive.namelist()) or archive.testzip() is not None:
            raise ValueError('ZIP kết quả thiếu file hoặc bị lỗi.')
        for info in archive.infolist():
            if Path(info.filename).name != info.filename:
                raise ValueError('Tên file trong báo cáo không hợp lệ.')
            (OUTPUT / info.filename).write_bytes(archive.read(info))
    print((OUTPUT / 'ket_qua_fold1.json').read_text(), flush=True)
    logs = kaggle('kernels', 'logs', kernel).stdout
    (OUTPUT / 'kaggle.log').write_text(logs, encoding='utf-8')
    print('Đang tải trọng số đã train và tokenizer.', flush=True)
    kaggle('kernels', 'output', kernel, '-p', OUTPUT, '--file-pattern', r'^fold_1/model/[^/]+$', timeout=1800)
    model = OUTPUT / 'fold_1/model'
    expected = ('config.json', 'model.safetensors', 'vocab.txt', 'bpe.codes', 'tokenizer_config.json')
    if not all((model / name).is_file() for name in expected):
        raise ValueError(f'Thiếu checkpoint hoặc tokenizer trong {model}.')
    sources = OUTPUT / 'source'
    sources.mkdir(exist_ok=True)
    with zipfile.ZipFile(STAGE / 'dataset/kpw_large_inputs.zip') as archive:
        for name in archive.namelist():
            if Path(name).name == name and (name.endswith('.py') or name == 'kpw_large_inputs.json'):
                (sources / name).write_bytes(archive.read(name))
    for name in (NOTEBOOK, 'kernel-metadata.json'):
        shutil.copy2(STAGE / 'kernel' / name, sources / name)
    (OUTPUT / 'download_complete.json').write_bytes(json_bytes({
        'kernel': kernel, 'summary': 'ket_qua_fold1.json', 'model': 'fold_1/model',
        'weights_bytes': (model / 'model.safetensors').stat().st_size,
    }))
    print(f'Đã lưu toàn bộ kết quả tại {OUTPUT}', flush=True)


def refresh_session_if_needed():
    if os.environ.get('KAGGLE_API_TOKEN'):
        return
    credentials = Path.home() / '.kaggle/credentials.json'
    if not credentials.is_file():
        return
    expiry = json.loads(credentials.read_text()).get('access_token_expiration')
    if expiry and datetime.fromisoformat(expiry) > datetime.now(timezone.utc) + timedelta(minutes=5):
        return
    cli = Path(os.environ.get('KPW_KAGGLE_CLI') or CLI)
    python = cli.with_name('python')
    if not python.is_file():
        return
    code = ('from kagglesdk.kaggle_client import KaggleClient\n'
            'from kagglesdk.kaggle_creds import KaggleCredentials\n'
            'with KaggleClient() as client:\n'
            '    credentials = KaggleCredentials.load(client)\n'
            '    if credentials is not None:\n'
            '        credentials.refresh_access_token()\n')
    result = subprocess.run([str(python), '-c', code], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, timeout=30)
    if result.returncode == 0:
        print('Đã gia hạn phiên Kaggle.', flush=True)


def watch(kernel):
    status = None
    live = None
    for _ in range(780):
        try:
            refresh_session_if_needed()
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        try:
            state = kaggle('kernels', 'status', kernel, check=False, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            time.sleep(60)
            continue
        line = state.stdout.strip() if state.returncode == 0 else ''
        if line and line != status:
            print(line, flush=True)
            status = line
        if '.RUNNING"' in line and (live is None or live.poll() is not None):
            OUTPUT.mkdir(exist_ok=True)
            executable = os.environ.get('KPW_KAGGLE_CLI') or (str(CLI) if CLI.is_file() else shutil.which('kaggle'))
            if executable:
                with (OUTPUT / 'kaggle_live.log').open('ab') as log:
                    live = subprocess.Popen([executable, 'kernels', 'logs', '--follow', kernel],
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        if '.COMPLETE"' in line:
            for delay in (0, 20, 60):
                time.sleep(delay)
                try:
                    download(kernel)
                    return
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, zipfile.BadZipFile) as exc:
                    print(f'Lỗi khi tải: {exc}', flush=True)
            raise RuntimeError('Đã hết lượt tải kết quả.')
        if any(f'.{name}"' in line for name in ('ERROR', 'CANCELLED', 'FAILED')):
            log = kaggle('kernels', 'logs', kernel, check=False)
            OUTPUT.mkdir(exist_ok=True)
            body = log.stdout or log.stderr
            (OUTPUT / 'kaggle_error.log').write_text(body, encoding='utf-8')
            lower = body.lower()
            fallback = OUTPUT / 'offline_retry.log'
            download_failed = 'localentrynotfounderror' in lower or ('huggingface.co' in lower and any(
                phrase in lower for phrase in ('connectionerror', 'readtimeout', 'name resolution',
                                                'network is unreachable', 'couldn\'t connect')))
            if '.ERROR"' in line and download_failed and not fallback.exists():
                fallback.write_text('Thử lại với checkpoint offline.\n', encoding='utf-8')
                start(kernel.split('/')[0], offline=True)
                time.sleep(60)
                continue
            raise RuntimeError(f'Kaggle báo lỗi. Xem {OUTPUT / "kaggle_error.log"}')
        time.sleep(60)
    raise TimeoutError('Hết thời gian theo dõi Kaggle.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start', 'status', 'logs', 'output', 'watch'))
    parser.add_argument('owner', nargs='?', default='phuoctv123')
    parser.add_argument('--offline', action='store_true')
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--focus', action='store_true', help='Chạy PhoBERT Base v2 với trọng số loss theo nhãn.')
    variant.add_argument('--clauses', action='store_true', help='Chạy PhoBERT Base v2 với đầu đọc theo vế.')
    args = parser.parse_args()
    if args.focus or args.clauses:
        STAGE = ROOT / '.kaggle-phobert-focus'
        OUTPUT = ROOT / 'ket_qua_phobert_base_v2_focus_fold1_v1'
        NOTEBOOK = 'submission_phobert_base_v2_focus_fold1_v1.ipynb'
        SLUG = 'kpw-phobert-base-v2-focus-fold1-v1'
        TITLE = 'KPW PhoBERT Base v2 Focus Fold1 V1'
        MODEL_NAME = 'vinai/phobert-base-v2'
        EXTRA_MODULES = ('absa_phobert_focus.py',)
        REVISION = '86cd7fd4c148980922ac11a2cf5e257f2ba639e1'
        WEIGHT_SHA256 = '7ba09eb4c244a5b3a49ad76d52d129ac085b61f5c6287de7f99508b02be589f9'
    if args.clauses:
        OFFLINE_ASSETS = STAGE / 'assets'
        STAGE = ROOT / '.kaggle-phobert-clauses'
        OUTPUT = ROOT / 'ket_qua_phobert_base_v2_clauses_fold1_v1'
        NOTEBOOK = 'submission_phobert_base_v2_clauses_fold1_v1.ipynb'
        SLUG = 'kpw-phobert-base-v2-clauses-fold1-v1'
        TITLE = 'KPW PhoBERT Base v2 Clauses Fold1 V1'
        EXTRA_MODULES = (*EXTRA_MODULES, 'absa_phobert_clauses.py')
        WITH_HOLDOUT = True
    kernel = f'{args.owner}/{SLUG}'
    if args.command == 'start':
        start(args.owner, args.offline)
    elif args.command == 'output':
        download(kernel)
    elif args.command == 'watch':
        watch(kernel)
    else:
        print(kaggle('kernels', args.command, kernel).stdout)
