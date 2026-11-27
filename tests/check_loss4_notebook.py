"""Kiểm tra loss và OOF đối chứng, không tải model hoặc huấn luyện."""
import ast
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import absa_pipeline as base
import absa_advanced as advanced
import absa_pair_loss4_v1 as pair


def literal(source, name):
    return next(ast.literal_eval(n.value) for n in ast.parse(source).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name
                                                    for t in n.targets))


class Tensor(np.ndarray):
    def float(self):
        return self.astype(np.float32).view(Tensor)

    @property
    def device(self):
        return 'cpu'


def tensor(values, **kwargs):
    return np.asarray(values, dtype=kwargs.get('dtype')).view(Tensor)


def bce(logits, target, reduction, pos_weight):
    assert reduction == 'none'
    return (1 - target) * np.logaddexp(0, logits) + pos_weight * target * np.logaddexp(0, -logits)


TORCH = types.SimpleNamespace(
    as_tensor=tensor, tensor=tensor, float32=np.float32, long=np.int64,
    nn=types.SimpleNamespace(functional=types.SimpleNamespace(binary_cross_entropy_with_logits=bce)))


class LossNotebookChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = json.loads((ROOT / 'submission_phobert_pair_tien_ich_loss4_v1.ipynb').read_text())
        cls.config = dict(task='pair', loss_mode='focus', focus_weight=1.5,
                          focus_labels=pair.FOCUS_LABELS, weighted_loss=False, max_length=256)

    def test_notebook_embeds_source_and_stops_after_one_fold(self):
        for cell in self.book['cells']:
            self.assertNotIn('pair_base256_vncore_ranhgioi_doclap', ''.join(cell['source']))
            self.assertNotIn('run_ranh_gioi_doc_lap_v1', ''.join(cell['source']))
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell.get('id', 'cell'), 'exec')
                if cell['execution_count'] is None:
                    self.assertEqual(cell['outputs'], [])
        self.assertEqual(literal(''.join(self.book['cells'][10]['source']), 'PAIR_SOURCE'),
                         (ROOT / 'absa_pair_loss4_v1.py').read_text())
        self.assertFalse(literal(''.join(self.book['cells'][14]['source']), 'CONTINUE_FULL_CV'))

    def test_only_four_polarity_tasks_receive_higher_weights(self):
        weights = pair.focus_loss_weights(self.config).ravel()
        for j, label in enumerate(base.LABELS):
            self.assertEqual(weights[j], 1.5 if label in pair.FOCUS_LABELS else 1.)
        np.testing.assert_array_equal(pair.focus_loss_weights({}), np.ones((7, 3)))
        for override in [dict(task='review'), dict(weighted_loss=True),
                         dict(focus_labels=['phong_nhac']), dict(focus_labels=['no_label']),
                         dict(focus_labels=[]), dict(focus_weight=float('nan'))]:
            with self.assertRaises(ValueError):
                pair.focus_loss_weights({**self.config, **override})

    def test_export_contains_predictions_and_ids_without_model_or_reviews(self):
        source = next(''.join(c['source']) for c in self.book['cells']
                      if c.get('id') == 'loss4-export-code')
        function = next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'export_pilot_results')
        scope = dict(Path=Path, json=json, zipfile=zipfile, np=np)
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'export', 'exec'), scope)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / 'candidate'
            (model / 'fold_0').mkdir(parents=True)
            config = {'seed': 42, 'loss_mode': 'focus'}
            base.dump_json(model / 'run.json', {'config': config})
            base.dump_json(model / 'fold_0/split.json',
                           {'config': config, 'train_ids': ['a'], 'oof_ids': ['b', 'c']})
            probabilities = np.full((2, 21), .3)
            np.save(model / 'fold_0/oof.npy', probabilities)
            (model / 'model.safetensors').write_bytes(b'never include weights')
            (model / 'train.csv').write_text('never include raw reviews')
            destination = root / 'results.zip'
            report = scope['export_pilot_results'](model, destination)
            self.assertEqual(report['n_validation'], 2)
            with zipfile.ZipFile(destination) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()), {'candidate/run.json',
                    'candidate/fold_0/split.json', 'candidate/fold_0/oof.npy'})
                np.testing.assert_array_equal(np.load(io.BytesIO(archive.read('candidate/fold_0/oof.npy'))),
                                              probabilities)
            probabilities[0, 0] = float('nan')
            np.save(model / 'fold_0/oof.npy', probabilities)
            with self.assertRaises(ValueError):
                scope['export_pilot_results'](model, destination)

    def test_shuffled_batch_keeps_correct_weights_and_labels(self):
        rng = np.random.default_rng(7)
        labels = rng.integers(0, 2, (3, 21))
        frame = pd.DataFrame(labels, columns=base.LABELS)
        frame['clean'] = ['sample a', 'sample b', 'sample c']
        def tokenizer(reviews, **kwargs):
            return {'input_ids': [[i, 1] for i in range(len(reviews))]}
        dataset, encoded_labels = pair.encode_frame(frame, tokenizer, list, self.config)
        np.testing.assert_array_equal(encoded_labels.reshape(3, 21), labels)
        indices = [20, 0, 8, 5, 13]
        features = [dataset[i] for i in indices]
        fit = next(n for n in ast.parse((ROOT / 'absa_pair_loss4_v1.py').read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == 'fit')
        collate = next(n for n in fit.body if isinstance(n, ast.FunctionDef) and n.name == 'collate')
        def padding(rows):
            self.assertTrue(all(set(row) == {'input_ids'} for row in rows))
            return {'input_ids': tensor([row['input_ids'] for row in rows])}
        scope = dict(np=np, torch=TORCH, config=self.config, padding=padding)
        exec(compile(ast.Module(body=[collate], type_ignores=[]), 'collate', 'exec'), scope)
        batch = scope['collate'](features)
        np.testing.assert_array_equal(batch['aspect_index'], np.array(indices) % 7)
        np.testing.assert_array_equal(batch['labels'], labels.reshape(-1, 3)[indices])

    def test_loss_matches_weighted_bce_without_passing_metadata_to_model(self):
        rng = np.random.default_rng(4)
        logits = tensor(rng.normal(size=(6, 3)))
        y = tensor(rng.integers(0, 2, (6, 3)))
        indices = np.array([6, 0, 4, 2, 6, 1])
        inputs = {'input_ids': tensor(np.ones((6, 2))), 'labels': y, 'aspect_index': indices}
        def model(**kwargs):
            self.assertEqual(set(kwargs), {'input_ids'})
            return types.SimpleNamespace(logits=logits)
        with patch.dict(sys.modules, {'torch': TORCH}):
            actual, _ = pair.model_loss(model, inputs, self.config, np.ones(3))
            plain, _ = pair.model_loss(model, inputs, {}, np.ones(3))
        table = pair.focus_loss_weights(self.config)
        raw = np.logaddexp(0, np.asarray(logits, dtype=np.float32)) - y * logits.float()
        self.assertAlmostEqual(float(actual), float((raw * table[indices]).mean() / table.mean()), places=6)
        self.assertAlmostEqual(float(plain), float(raw.mean()), places=6)
        # Cùng trọng số nhân cho lỗi dương và âm của cùng một nhiệm vụ.
        self.assertEqual(table[6, 2], 1.5)
        self.assertEqual(table[6, 1], 1.5)

    def test_embedded_reference_matches_original_data_and_ids(self):
        setup = ''.join(self.book['cells'][2]['source'])
        payload = base64.b64decode(literal(setup, 'REFERENCE_ZIP_B64'), validate=True)
        self.assertEqual(hashlib.sha256(payload).hexdigest(), literal(setup, 'REFERENCE_ZIP_SHA256'))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive, tempfile.TemporaryDirectory() as temp:
            prefix = 'pair_base256_vncore_tienich/'
            self.assertEqual(set(archive.namelist()), {prefix + suffix for suffix in
                             ['run.json', 'fold_0/split.json', 'fold_0/oof.npy']})
            for name in archive.namelist():
                path = Path(temp) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
            run = json.loads(archive.read(prefix + 'run.json'))
            split = json.loads(archive.read(prefix + 'fold_0/split.json'))
            raw = pd.read_csv(ROOT / 'Data_ABSA_forStudent/Data/train.csv', dtype={'id': str},
                              keep_default_na=False)
            raw['clean'] = raw['text'].map(base.normalize)
            ids = set(split['train_ids']) | set(split['oof_ids'])
            dev = raw[raw['id'].isin(ids)].copy()
            holdout = raw[~raw['id'].isin(ids)].copy()
            self.assertEqual(len(dev), 3750)
            self.assertEqual(advanced.signature(dev), run['dev_hash'])
            self.assertEqual(advanced.signature(holdout), run['holdout_hash'])
            reader = next(n for n in ast.parse(''.join(self.book['cells'][12]['source'])).body
                          if isinstance(n, ast.FunctionDef) and n.name == 'read_pilot_reference')
            scope = dict(Path=Path, json=json, hashlib=hashlib, advanced=advanced,
                         absa=base, paired=pair, holdout=holdout,
                         pilot_config={**run['config'], **self.config}, np=np)
            exec(compile(ast.Module(body=[reader], type_ignores=[]), 'reference_reader', 'exec'), scope)
            folder = Path(temp) / prefix
            values, _ = scope['read_pilot_reference'](folder, dev, split['train_ids'],
                                                      split['oof_ids'][::-1])
            original = np.load(io.BytesIO(archive.read(prefix + 'fold_0/oof.npy')))
            np.testing.assert_array_equal(values, original[::-1])
            truth = dev.set_index('id').loc[split['oof_ids'], base.LABELS].to_numpy()
            self.assertAlmostEqual(base.main_f1(truth, base.binary_predictions(original)),
                                   0.8779431322305479, places=12)
            with self.assertRaises(ValueError):
                scope['read_pilot_reference'](folder, dev, split['train_ids'], split['oof_ids'][:-1])
            changed = dev.copy()
            changed.loc[changed.index[0], base.LABELS[0]] ^= 1
            with self.assertRaises(ValueError):
                scope['read_pilot_reference'](folder, changed, split['train_ids'], split['oof_ids'])
        recorded = json.loads((ROOT / 'phan_tich_oof_tien_ich_v1/ket_qua_phan_tich_nguong.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT / 'Data_ABSA_forStudent/Data/train.csv').read_bytes()).hexdigest(),
                         recorded['train_sha256'])

    def test_pilot_reads_reference_before_fit_and_reuses_saved_predictions(self):
        setup = ''.join(self.book['cells'][2]['source'])
        payload = base64.b64decode(literal(setup, 'REFERENCE_ZIP_B64'))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive, tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in archive.namelist():
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(name))
            prefix = 'pair_base256_vncore_tienich/'
            run = json.loads(archive.read(prefix + 'run.json'))
            split = json.loads(archive.read(prefix + 'fold_0/split.json'))
            reference = np.load(io.BytesIO(archive.read(prefix + 'fold_0/oof.npy')))
            raw = pd.read_csv(ROOT / 'Data_ABSA_forStudent/Data/train.csv', dtype={'id': str},
                              keep_default_na=False)
            raw['clean'] = raw['text'].map(base.normalize)
            ids = set(split['train_ids']) | set(split['oof_ids'])
            dev = raw[raw['id'].isin(ids)].reset_index(drop=True)
            held = raw[~raw['id'].isin(ids)].copy()
            positions = {rid: index for index, rid in enumerate(dev['id'])}
            train_rows = np.array([positions[rid] for rid in split['train_ids']])
            val_rows = np.array([positions[rid] for rid in split['oof_ids']])
            class Splitter:
                def __init__(self, **kwargs):
                    pass
                def split(self, *args):
                    yield train_rows, val_rows
            stratifiers = types.ModuleType('iterstrat.ml_stratifiers')
            stratifiers.MultilabelStratifiedKFold = Splitter
            display = types.ModuleType('IPython.display')
            display.display = lambda *args, **kwargs: None
            calls = []
            def fit(train, folder, config, segmenter):
                self.assertEqual(set(train['id']), set(split['train_ids']))
                self.assertFalse(set(train['id']) & set(held['id']))
                path = folder / 'fit_complete.json'
                if not path.exists():
                    calls.append('fit')
                    base.dump_json(path, {'training_seconds': 0.})
                return {'training_seconds': 0.}
            def predict(folder, texts, config, segmenter):
                self.assertEqual(list(texts), dev.iloc[val_rows]['clean'].tolist())
                calls.append('predict')
                return reference.copy()
            def no_full_cv(*args, **kwargs):
                self.fail('Mục 7 đang tắt nhưng vẫn gọi train_cv.')
            paired = types.SimpleNamespace(
                __file__=pair.__file__, ASPECT_TEXTS=pair.ASPECT_TEXTS, FOCUS_LABELS=pair.FOCUS_LABELS,
                run_settings=lambda config: {'config': config}, fit=fit, predict=predict, train_cv=no_full_cv)
            name = 'pair_base256_vncore_tienich_loss4_v1'
            settings = {**run['config'], **self.config}
            output = root / 'new_run'
            scope = dict(OUT=output, REFERENCE_ROOT=root, DRIVE_ROOT=root, N_FOLDS=3,
                         dev=dev, holdout=held, paired=paired, absa=base, advanced=advanced,
                         PAIR_ENABLED=[name], PAIR_EXPERIMENTS={name: settings}, hashlib=hashlib)
            pilot = ''.join(self.book['cells'][12]['source'])
            with patch.dict(sys.modules, {'iterstrat': types.ModuleType('iterstrat'),
                                         'iterstrat.ml_stratifiers': stratifiers,
                                         'IPython': types.ModuleType('IPython'), 'IPython.display': display}), \
                    patch.object(advanced, 'Segmenter', lambda config: list), \
                    contextlib.redirect_stdout(io.StringIO()):
                exec(compile(pilot, 'pilot', 'exec'), scope)
                exec(compile(pilot, 'pilot', 'exec'), scope)
                exec(compile(''.join(self.book['cells'][14]['source']), 'continue', 'exec'), scope)
                self.assertEqual(calls, ['fit', 'predict'])
                self.assertEqual(scope['pilot_comparison']['delta_ABSA_F1'], 0.)
                self.assertFalse(scope['pilot_comparison']['recommend_continue'])
                scope['full_cv_ready'] = lambda: False
                for index in [16, 18, 20, 22, 24]:
                    exec(compile(''.join(self.book['cells'][index]['source']), 'skip_full_cv', 'exec'), scope)
                self.assertEqual(calls, ['fit', 'predict'])
                # Sai dữ liệu phải bị chặn trước cả fit, kể cả khi đã có cache.
                scope['dev'] = dev.copy()
                scope['dev'].loc[0, base.LABELS[0]] ^= 1
                with self.assertRaises(ValueError):
                    exec(compile(pilot, 'pilot', 'exec'), scope)
                self.assertEqual(calls, ['fit', 'predict'])


if __name__ == '__main__':
    unittest.main()
