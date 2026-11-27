"""Kiểm tra thứ tự cặp và dữ liệu ngoài fold bằng dữ liệu giả."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import absa_pair as paired
import absa_pipeline as base
import absa_advanced as advanced


def test_pair_encoding_preserves_aspect_order_and_mixed_sentiment():
    y = np.zeros((2, 21), dtype=int)
    y[0, :3] = 1
    y[1, -3:] = 1
    frame = pd.DataFrame(y, columns=base.LABELS)
    frame['clean'] = ['review a', 'review b']
    captured = {}

    def tokenizer(reviews, **kwargs):
        captured.update(reviews=reviews, **kwargs)
        return {'input_ids': [[i] for i in range(len(reviews))]}

    dataset, labels = paired.encode_frame(frame, tokenizer, list, {'max_length': 256})
    assert len(dataset) == 14
    assert captured['reviews'] == ['review a'] * 7 + ['review b'] * 7
    assert captured['text_pair'] == paired.ASPECT_TEXTS * 2
    assert captured['truncation'] == 'only_first'
    np.testing.assert_array_equal(labels[0], [1, 1, 1])
    np.testing.assert_array_equal(paired.unpack_pairs(labels, 2), y)
    assert dataset[7]['input_ids'] == [7]
    with pytest.raises(ValueError):
        paired.unpack_pairs(labels[:-1], 2)


def test_pair_cv_keeps_whole_reviews_out_of_training_and_resumes(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 2, (90, 7, 3))
    labels[:, :, 0] |= labels[:, :, 1] | labels[:, :, 2]
    frame = pd.DataFrame(labels.reshape(90, 21), columns=base.LABELS)
    frame['id'] = [str(i) for i in range(90)]
    frame['clean'] = frame['text'] = ['synthetic ' + i for i in frame['id']]
    dev, holdout = frame.iloc[:60].copy(), frame.iloc[60:].copy()
    source = Path(base.__file__).parent / 'Data_ABSA_forStudent/Data/score_absa.py'
    (tmp_path / 'score_absa.py').write_bytes(source.read_bytes())
    calls = []
    monkeypatch.setattr(paired, 'run_settings', lambda config: {'config': config})
    monkeypatch.setattr(advanced, 'Segmenter', lambda config: list)
    lookup = {row['clean']: row[base.LABELS].to_numpy(dtype=float) * .8 + .1
              for _, row in frame.iterrows()}

    def fit(train, folder, config, segmenter):
        assert not set(train['id']) & set(holdout['id'])
        calls.append(set(train['id']))
        return {'training_seconds': 1.}

    def predict(model_dir, texts, config, segmenter):
        folder = Path(model_dir).parent
        split = json.loads((folder / 'split.json').read_text())
        expected = [f'synthetic {i}' for i in split['oof_ids']]
        if list(texts) == expected:
            assert not set(split['oof_ids']) & set(split['train_ids'])
        else:
            assert list(texts) == holdout['clean'].tolist()
        return np.array([lookup[text] for text in texts])

    monkeypatch.setattr(paired, 'fit', fit)
    monkeypatch.setattr(paired, 'predict', predict)
    real_scorer = base.load_scorer

    def quick_scorer(path):
        scorer = real_scorer(path)
        scorer.bootstrap = lambda *args: (0., 1.)
        scorer.show = lambda *args: None
        return scorer

    monkeypatch.setattr(base, 'load_scorer', quick_scorer)
    config = {'seed': 42, 'max_length': 256}
    table = paired.train_cv(dev, holdout, tmp_path, 'pair_test', config)
    assert len(calls) == 3
    assert np.allclose(table['ABSA_F1'], 1.)
    np.testing.assert_allclose(np.load(tmp_path / 'pair_test/oof.npy'),
                               np.array([lookup[t] for t in dev['clean']]))
    monkeypatch.setattr(paired, 'predict', lambda *args: pytest.fail('Đã có xác suất được lưu'))
    paired.train_cv(dev, holdout, tmp_path, 'pair_test', config)
    changed = dev.copy()
    changed.iloc[0, changed.columns.get_loc('clean')] = 'changed'
    with pytest.raises(ValueError, match='Run differs'):
        paired.train_cv(changed, holdout, tmp_path, 'pair_test', config)


def test_versioned_notebook_contains_current_module_and_manual_entry_points():
    root = Path(paired.__file__).parent
    book = json.loads((root / 'submission_phobert_pair_v3.ipynb').read_text())
    cells = {c['id']: c for c in book['cells']}
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
    tree = ast.parse(''.join(cells['pair-setup-code']['source']))
    source = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and any(
                      isinstance(t, ast.Name) and t.id == 'PAIR_SOURCE' for t in node.targets))
    assert source == Path(paired.__file__).read_text()
    for key in ['pair-setup-code', 'pair-sanity-code', 'pair-cv-code']:
        assert cells[key]['execution_count'] is None
        assert not cells[key]['outputs']
