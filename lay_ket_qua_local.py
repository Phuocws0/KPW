"""Lấy ZIP nhỏ đã đính kèm trong output notebook VS Code về folder máy."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import time
import zipfile

ROOT = Path(__file__).resolve().parent
DATA500_NOTEBOOK = ROOT / 'submission_phobert_v2_rdrop_evidence_data500_cv3_v1.ipynb'
DATA500_STEM = 'ket_qua_evidence_data500_cv3_v1'
DATA500_MODEL = 'pair_phobert_v2_rdrop_evidence_data500_cv3_v1'
MIME_TYPES = ['application/vnd.kpw.cv3-results+json', 'application/vnd.kpw.submission+json', 'application/vnd.kpw.oof-archive+json',
              'application/vnd.kpw.checkpoint-results+json']


def attachment(notebook, mime_types=None):
    book = json.loads(Path(notebook).read_text(encoding='utf-8'))
    found = []
    for cell in book.get('cells', []):
        for output in cell.get('outputs', []):
            data = output.get('data', {})
            for mime in (MIME_TYPES if mime_types is None else mime_types):
                if mime in data:
                    found.append(data[mime])
    if not found:
        return None
    value = found[-1]
    if not isinstance(value, dict):
        raise ValueError('Output đính kèm không đúng cấu trúc.')
    filename = value['filename']
    if Path(filename).name != filename or '\\' in filename or not filename.endswith('.zip'):
        raise ValueError('Tên ZIP không hợp lệ.')
    if len(value['base64']) > 140_000_000:
        raise ValueError('Output quá lớn. Không đính kèm trọng số model vào notebook.')
    payload = base64.b64decode(value['base64'], validate=True)
    if hashlib.sha256(payload).hexdigest() != value['sha256']:
        raise ValueError('Hash ZIP không khớp. Lưu lại notebook sau khi xuất kết quả.')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP không toàn vẹn.')
    return filename, payload


def save_attachment(notebook, output_dir, extract=False, mime_types=None):
    found = attachment(notebook, mime_types)
    if found is None:
        return None
    filename, payload = found
    return save_zip(filename, payload, output_dir, extract)


def save_zip(filename, payload, output_dir, extract=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    if destination.exists() and destination.read_bytes() != payload:
        destination = destination.with_name(destination.stem + '_' + hashlib.sha256(payload).hexdigest()[:10] + '.zip')
    if destination.exists() and destination.read_bytes() != payload:
        raise FileExistsError('Đã có ZIP khác tại đường dẫn cần lưu.')
    if not destination.exists():
        temporary = destination.with_suffix('.zip.tmp')
        temporary.write_bytes(payload)
        temporary.replace(destination)
    if extract:
        directory = output_dir / destination.stem
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if sum(info.file_size for info in archive.infolist()) > 200_000_000:
                raise ValueError('Dữ liệu giải nén quá lớn cho gói phân tích.')
            for info in archive.infolist():
                relative = PurePosixPath(info.filename)
                if (relative.is_absolute() or '..' in relative.parts or '\\' in info.filename
                        or stat.S_ISLNK(info.external_attr >> 16)):
                    raise ValueError('Đường dẫn không hợp lệ trong ZIP.')
                path = directory.joinpath(*relative.parts)
                if info.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                data = archive.read(info)
                if path.exists() and path.read_bytes() != data:
                    raise FileExistsError(f'Giữ nguyên file local đã có thay đổi: {path}')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    return destination


def data500_download(downloads):
    downloads = Path(downloads)
    candidates = [p for p in downloads.glob(f'{DATA500_STEM}*.zip') if p.is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime_ns, default=None)


def save_data500_zip(path, output_dir, extract):
    payload = Path(path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if f'{DATA500_MODEL}/fold_scores.csv' not in archive.namelist() or archive.testzip() is not None:
            raise ValueError(f'ZIP sai notebook hoặc lỗi: {path}')
    return save_zip(f'{DATA500_STEM}.zip', payload, output_dir, extract)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--extract', action='store_true', help='Giải nén thêm các bảng và xác suất.')
    parser.add_argument('--watch', action='store_true', help='Chờ notebook được lưu sau khi xuất kết quả.')
    parser.add_argument('--submission', action='store_true', help='Chỉ lấy ZIP chứa submission.csv, bỏ qua ZIP phân tích.')
    parser.add_argument('--data500', action='store_true', help='Lấy ZIP kết quả notebook evidence + 500 review.')
    parser.add_argument('--zip', type=Path, help='ZIP đã tải từ Colab web. Dùng với --data500.')
    args = parser.parse_args()
    if args.zip is not None and not args.data500:
        parser.error('--zip cần đi cùng --data500.')
    if args.submission and args.data500:
        parser.error('--data500 hiện dùng để lấy ZIP báo cáo.')
    notebook = args.notebook or (DATA500_NOTEBOOK if args.data500 else ROOT / 'submission_phobert_v2_rdrop_cv3_v1.ipynb')
    output = args.out or ROOT / ('ket_qua_evidence_data500_cv3_v1' if args.data500 else 'ket_qua_phobert_v2_cv3')
    if args.watch:
        location = 'notebook đã lưu hoặc Downloads' if args.data500 else 'output notebook đã lưu'
        print(f'Đang chờ ZIP trong {location}. Ctrl+C để dừng.', flush=True)
    while True:
        try:
            browser_zip = args.zip or (data500_download(Path.home() / 'Downloads') if args.data500 else None)
            mime_types = ['application/vnd.kpw.submission+json'] if args.submission else None
            if args.data500:
                mime_types = ['application/vnd.kpw.cv3-results+json']
            if args.zip or (browser_zip and (not notebook.is_file() or
                    browser_zip.stat().st_mtime_ns > notebook.stat().st_mtime_ns)):
                destination = save_data500_zip(browser_zip, output, args.extract)
            else:
                destination = save_attachment(notebook, output, args.extract, mime_types)
                if destination is None and browser_zip is not None:
                    destination = save_data500_zip(browser_zip, output, args.extract)
        except json.JSONDecodeError:
            if not args.watch:
                raise
            destination = None  # Notebook đang được VS Code ghi dở; đọc lại sau.
        if destination is not None:
            print('Đã lưu ZIP local:', destination)
            if args.extract:
                print('Đã giải nén:', output / destination.stem)
            return
        if not args.watch:
            raise SystemExit('Chưa có ZIP kết quả. Chạy cell lưu ZIP, lưu notebook hoặc tải ZIP về Downloads rồi chạy lại.')
        time.sleep(5)


if __name__ == '__main__':
    main()
