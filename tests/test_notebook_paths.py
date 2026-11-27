"""Check the actual path resolver embedded in the notebook without a Colab VM."""
import ast
import json
import hashlib
import os
from pathlib import Path

import pytest


@pytest.fixture
def resolve():
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'submission.ipynb').read_text())
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == 'resolve_data_dir':
                namespace = {'Path': Path, 'os': os}
                exec(compile(ast.Module(body=[node], type_ignores=[]), '<resolver>', 'exec'), namespace)
                return namespace['resolve_data_dir']
    raise AssertionError('Notebook has no path resolver')


@pytest.mark.parametrize('relative', ['.', 'Data', 'Data_ABSA_forStudent/Data',
                                     'KPW/Data_ABSA_forStudent/Data'])
def test_uploaded_directory_layouts(resolve, tmp_path, relative):
    directory = tmp_path / relative
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'train.csv').touch()
    (directory / 'score_absa.py').touch()
    assert resolve(tmp_path) == directory


def test_missing_or_ambiguous_upload_is_explained(resolve, tmp_path):
    with pytest.raises(FileNotFoundError, match='Upload to Colab'):
        resolve(tmp_path)
    (tmp_path / 'train.csv').touch()
    with pytest.raises(FileNotFoundError, match='thiếu score_absa.py'):
        resolve(tmp_path)
    (tmp_path / 'score_absa.py').touch()
    other = tmp_path / 'other'
    other.mkdir()
    for name in ('train.csv', 'score_absa.py'):
        (other / name).touch()
    with pytest.raises(RuntimeError, match='nhiều bộ dữ liệu'):
        resolve(tmp_path)


def test_does_not_scan_drive_hidden_or_symlinked_directories(resolve, tmp_path):
    for name in ('drive', '.cache', 'external'):
        directory = tmp_path / name
        directory.mkdir()
        (directory / 'train.csv').touch()
        (directory / 'score_absa.py').touch()
    (tmp_path / 'link').symlink_to(tmp_path / 'external', target_is_directory=True)
    # The visible external folder is discoverable, the symlink does not duplicate it.
    assert resolve(tmp_path) == tmp_path / 'external'
    (tmp_path / 'external/train.csv').unlink()
    with pytest.raises(FileNotFoundError, match='Chưa tìm thấy'):
        resolve(tmp_path)


def test_output_folder_changes_only_when_runtime_changes(tmp_path):
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'submission.ipynb').read_text())
    node = next(node for cell in notebook['cells'] if cell['cell_type'] == 'code'
                for node in ast.parse(''.join(cell['source'])).body
                if isinstance(node, ast.FunctionDef) and node.name == 'select_output_dir')
    namespace = {'Path': Path, 'json': json, 'hashlib': hashlib}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<output resolver>', 'exec'), namespace)
    choose = namespace['select_output_dir']
    original = tmp_path / 'run_cv_001'
    old_settings = {'packages': {'transformers': 'old'}, 'source_sha256': {'pipeline': 'old'}}
    new_settings = {'packages': {'transformers': 'new'}, 'source_sha256': {'pipeline': 'new'}}
    assert choose(original, old_settings) == original
    (original / 'runtime_lock.json').write_text(json.dumps(old_settings))
    (original / 'model.safetensors').write_bytes(b'previous weights')
    assert choose(original, old_settings) == original
    updated = choose(original, new_settings)
    assert updated != original and updated.parent == original.parent
    assert updated.is_dir()
    (updated / 'runtime_lock.json').write_text(json.dumps(new_settings))
    assert choose(original, new_settings) == updated
    assert (original / 'model.safetensors').read_bytes() == b'previous weights'
    assert json.loads((original / 'runtime_lock.json').read_text()) == old_settings
