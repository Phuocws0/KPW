"""Chuẩn bị dữ liệu, chạy fold ViT5 và lấy kết quả bằng Kaggle CLI."""

import argparse
import csv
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


ROOT = Path(__file__).resolve().parent
TITLE = 'KPW ViT5 Clean v2 Fold 1 GPU v174'
KERNEL = 'kpw-vit5-clean-v2-fold-1-gpu-v174'
GPU_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
NOTEBOOK = 'submission_vit5_data500_clean_v2_fold1.ipynb'
RUN = ROOT / 'ket_qua_evidence_data500_clean_v2_v1/ket_qua_evidence_data500_clean_v2_v1'
BASELINE = RUN / 'pair_phobert_v2_rdrop_evidence_data500_clean_v2_v1/fold_0'
OUTPUT = ROOT / 'ket_qua_vit5_data500_clean_v2_fold1'
CLI = Path.home() / '.local/share/kpw-kaggle/venv/bin/kaggle'


def json_bytes(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + '\n').encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(username, stage):
    stage = Path(stage)
    data_dir, kernel_dir = stage / 'dataset', stage / 'kernel'
    data_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    base_manifest = json.loads((RUN / 'data_manifest.json').read_bytes())
    fit = json.loads((BASELINE / 'fit_complete.json').read_bytes())
    baseline_report = json.loads((BASELINE / 'oof_report.json').read_bytes())
    split = json.loads((BASELINE / 'split.json').read_bytes())
    official_path = ROOT / 'Data_ABSA_forStudent/Data/train.csv'
    extra_path = ROOT / 'du_lieu_bo_sung_v2/data500_clean_v2.csv'
    extra = extra_path.read_bytes()
    if (sha(official_path.read_bytes()) != base_manifest['original_files']['train.csv']
            or sha(extra) != base_manifest['extra_csv_sha256']):
        raise ValueError('Dữ liệu khác bản PhoBERT Clean v2 đã train.')

    ids = split['train_ids'] + split['oof_ids']
    if len(ids) != 3750 or len(set(ids)) != len(ids):
        raise ValueError('Split PhoBERT có ID sai hoặc trùng.')
    with official_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = {row['id']: row for row in reader}
    if not set(ids) <= rows.keys():
        raise ValueError('Thiếu ID của fold 1 trong train.csv.')
    selected = io.StringIO(newline='')
    writer = csv.DictWriter(selected, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows[rid] for rid in ids)

    files = {
        'official_fold1.csv': selected.getvalue().encode(),
        'du_lieu_them.csv': extra,
        'split.json': (BASELINE / 'split.json').read_bytes(),
        'phobert_fold1.npy': (BASELINE / 'oof.npy').read_bytes(),
    }
    for name in ['absa_pipeline.py', 'absa_advanced.py', 'absa_pair_v2_rdrop.py',
                 'absa_pair_evidence_data500.py', 'absa_vit5.py']:
        files[name] = (ROOT / name).read_bytes()
    assets = ROOT / '.kaggle-vit5/assets'
    if not (assets / 'vit5-base/pytorch_model.bin').is_file():
        raise FileNotFoundError('Thiếu bộ ViT5 offline trong .kaggle-vit5/assets/vit5-base.')
    for path in sorted(assets.rglob('*')):
        if path.is_file():
            files[path.relative_to(assets).as_posix()] = path.read_bytes()
    manifest = {'phobert_train_hash': fit['effective_train_hash'], 'phobert_f1': baseline_report['ABSA_F1'],
                'train_csv_sha256': base_manifest['original_files']['train.csv'],
                'files': {name: sha(data) for name, data in files.items()}}
    manifest_bytes = json_bytes(manifest)
    manifest_sha = sha(manifest_bytes)
    files['kpw_vit5_inputs.json'] = manifest_bytes
    slug = f'kpw-vit5-fold1-{manifest_sha[:12]}'
    dataset = f'{username}/{slug}'
    with zipfile.ZipFile(data_dir / 'kpw_vit5_inputs.zip', 'w') as archive:
        for name, data in files.items():
            compression = zipfile.ZIP_STORED if name.endswith(('.bin', '.whl')) else zipfile.ZIP_DEFLATED
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=compression)
    (data_dir / 'dataset-metadata.json').write_bytes(json_bytes({
        'id': dataset, 'title': slug, 'licenses': [{'name': 'other'}],
        'description': 'Private ABSA fold 1 inputs. Original source terms apply. No new license is granted.',
    }))
    nb = json.loads((ROOT / NOTEBOOK).read_bytes())
    setup = next(cell for cell in nb['cells'] if cell['id'] == 'dataset')
    code = ''.join(setup['source']).replace("EXPECTED_INPUTS_SHA256 = None",
                                          f"EXPECTED_INPUTS_SHA256 = {manifest_sha!r}", 1)
    setup['source'] = code.splitlines(keepends=True)
    (kernel_dir / NOTEBOOK).write_bytes(json_bytes(nb))
    kernel = f'{username}/{KERNEL}'
    (kernel_dir / 'kernel-metadata.json').write_bytes(json_bytes({
        'id': kernel, 'title': TITLE, 'code_file': NOTEBOOK, 'language': 'python',
        'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
        'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
        'docker_image': GPU_IMAGE,
        'dataset_sources': [dataset], 'competition_sources': [], 'kernel_sources': [],
    }))
    return dataset, kernel


def kaggle(*args, check=True, timeout=300):
    executable = os.environ.get('KPW_KAGGLE_CLI') or (str(CLI) if CLI.is_file() else shutil.which('kaggle'))
    if not executable:
        raise RuntimeError('Cần cài Kaggle CLI hoặc đặt KPW_KAGGLE_CLI.')
    result = subprocess.run([executable, *map(str, args)], text=True, capture_output=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip())
    return result


def start(username, stage):
    dataset, kernel = prepare(username, stage)
    current = kaggle('kernels', 'status', kernel, check=False)
    if not current.returncode and re.search(
        r'has status "(?:KernelWorkerStatus\.)?(queued|pending|running)"', current.stdout, re.I
    ):
        print(current.stdout.strip())
        return
    listed = kaggle('datasets', 'list', '--mine', '--search', dataset.split('/')[1], '-v')
    existing = any(row.get('ref') == dataset for row in csv.DictReader(io.StringIO(listed.stdout)))
    if not existing:
        data_dir = stage / 'dataset'
        if {p.name for p in data_dir.iterdir()} != {'dataset-metadata.json', 'kpw_vit5_inputs.zip'}:
            raise ValueError('Thư mục upload có file ngoài hai file đã chuẩn bị.')
        response = kaggle('datasets', 'create', '-p', data_dir, '-q')
        if 'private Dataset is being created' not in response.stdout:
            raise RuntimeError(response.stdout.strip() or response.stderr.strip())
        print(response.stdout.strip(), flush=True)
    print(f'Đợi dataset sẵn sàng: {dataset}', flush=True)
    deadline = time.monotonic() + 180
    while True:
        status = kaggle('datasets', 'status', dataset, '--format', 'json', check=False)
        if not status.returncode:
            state = json.loads(status.stdout)['status']
            if state == 'ready':
                break
            if state in {'failed', 'error', 'deleted'}:
                raise RuntimeError(f'Dataset có trạng thái {state}: {dataset}')
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Dataset chưa sẵn sàng: {dataset}. Chạy lại start để dùng lại dataset.')
        time.sleep(5)

    response = kaggle('kernels', 'push', '-p', stage / 'kernel', '--accelerator', 'NvidiaTeslaT4', '-t', '14400')
    if 'successfully pushed' not in response.stdout or 'not valid dataset sources' in response.stdout:
        raise RuntimeError(response.stdout.strip() or response.stderr.strip())
    print(response.stdout.strip())
    print(kaggle('kernels', 'status', kernel).stdout.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'start', 'status', 'logs', 'output'))
    parser.add_argument('username', help='Tên Kaggle trong URL tài khoản, không phải email.')
    parser.add_argument('--stage', type=Path, default=ROOT / '.kaggle-vit5')
    args = parser.parse_args()
    username = args.username.lower()
    if not re.fullmatch('[a-z0-9][a-z0-9_-]*', username):
        parser.error('Tên tài khoản Kaggle sai định dạng.')
    if args.command == 'prepare':
        dataset, kernel = prepare(username, args.stage)
        print(f'Đã chuẩn bị {dataset} và {kernel} trong {args.stage}')
    elif args.command == 'start':
        start(username, args.stage)
    else:
        kernel = f'{username}/{KERNEL}'
        options = ['-p', OUTPUT, '--file-pattern', r'^bao_cao\.zip$'] if args.command == 'output' else []
        print(kaggle('kernels', args.command, kernel, *options).stdout.strip())
        if args.command == 'output':
            target = OUTPUT / 'bao_cao.zip'
            with zipfile.ZipFile(target) as archive:
                if 'ket_qua_fold1.json' not in archive.namelist() or archive.testzip() is not None:
                    raise ValueError('ZIP kết quả thiếu báo cáo hoặc bị lỗi.')
            print(target)


if __name__ == '__main__':
    main()
