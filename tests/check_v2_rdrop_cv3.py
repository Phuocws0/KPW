"""Kiểm tra công thức, sửa nhãn, chia fold và cache bằng dữ liệu giả; không train."""
import ast
import base64
import contextlib
import copy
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
import absa_pair_v2_rdrop as paired
import absa_pipeline as base
import absa_advanced as advanced


class Tensor(np.ndarray):
    def float(self): return self.astype(np.float32).view(Tensor)
    @property
    def device(self): return 'cpu'
    def is_floating_point(self): return np.issubdtype(self.dtype, np.floating)
    def mul_(self, value): self[...] *= value; return self
    def add_(self, value, alpha=1.): self[...] += alpha * value; return self
    def to(self, **kwargs): return self.astype(kwargs.get('dtype', self.dtype)).view(Tensor)


def tensor(value, **kwargs):
    return np.asarray(value, dtype=kwargs.get('dtype')).view(Tensor)


def bce(logit, target):
    return ((1 - target) * np.logaddexp(0, logit) + target * np.logaddexp(0, -logit)).mean()


TORCH = types.SimpleNamespace(
    no_grad=contextlib.nullcontext, sigmoid=lambda x: 1 / (1 + np.exp(-x)),
    nn=types.SimpleNamespace(functional=types.SimpleNamespace(binary_cross_entropy_with_logits=bce)))


class FullCVChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = ROOT / 'Data_ABSA_forStudent/Data'
        cls.file_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in cls.data_dir.iterdir() if p.is_file()}
        with zipfile.ZipFile(ROOT / 'oof_tham_chieu_tien_ich_v1.zip') as z:
            prefix = 'pair_base256_vncore_tienich/'
            cls.reference = {
                'run': json.loads(z.read(prefix + 'run.json')),
                'splits': [json.loads(z.read(prefix + f'fold_{f}/split.json')) for f in range(3)],
                'oof': np.load(io.BytesIO(z.read(prefix + 'oof.npy'))),
                'holdout': np.load(io.BytesIO(z.read(prefix + 'holdout.npy')))}
        frame = pd.read_csv(cls.data_dir / 'train.csv', dtype={'id': str}, keep_default_na=False)
        frame['clean'] = frame['text'].map(base.normalize)
        ids = set(cls.reference['splits'][0]['train_ids']) | set(cls.reference['splits'][0]['oof_ids'])
        cls.dev = frame[frame['id'].isin(ids)].reset_index(drop=True)
        cls.holdout = frame[~frame['id'].isin(ids)].copy()
        cls.config = dict(seed=42, model_name='vinai/phobert-base-v2', task='pair', max_length=256,
                          batch_size=2, eval_batch_size=8, gradient_accumulation_steps=8,
                          epochs=4, learning_rate=2e-5, weighted_loss=False, rdrop_alpha=1.,
                          average_last_two=True, apply_train_patches=True,
                          label_patch_sha256=paired.PATCH_SHA256)

    @classmethod
    def tearDownClass(cls):
        for name, expected in cls.file_hashes.items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise AssertionError('File dataset gốc thay đổi: ' + name)

    def test_training_patches_are_copy_only_and_exclude_each_fold_validation(self):
        original_dev = self.dev.copy(deep=True)
        original_holdout = self.holdout.copy(deep=True)
        for split in self.reference['splits']:
            train = self.dev.set_index('id', drop=False).loc[split['train_ids']].copy()
            before = train.copy(deep=True)
            corrected = paired.apply_training_patches(train, self.config)
            pd.testing.assert_frame_equal(train, before)
            self.assertEqual(corrected['id'].tolist(), train['id'].tolist())
            for item in paired.TRAIN_PATCHES:
                if item['id'] in set(split['train_ids']):
                    for name, change in item['changes'].items():
                        self.assertEqual(corrected.loc[item['id'], name], change['after'])
                else:
                    self.assertNotIn(item['id'], set(corrected['id']))
        pd.testing.assert_frame_equal(self.dev, original_dev)
        pd.testing.assert_frame_equal(self.holdout, original_holdout)
        bad = self.dev.copy()
        bad.loc[bad.id.eq('train_3550'), 'text'] += ' changed'
        with self.assertRaises(ValueError):
            paired.apply_training_patches(bad, self.config)
        unchanged = paired.apply_training_patches(self.dev, {**self.config, 'apply_train_patches': False})
        pd.testing.assert_frame_equal(unchanged, self.dev)

    def test_rdrop_matches_symmetric_bernoulli_kl_and_eval_is_one_pass(self):
        first = tensor([[1., -2., .3], [.5, .7, -1.]])
        second = tensor([[-.2, -1., .9], [.1, -.2, -1.4]])
        target = tensor([[1., 0., 1.], [1., 1., 0.]])
        class Model:
            training = True
            def __init__(self): self.calls = 0
            def __call__(self, **features):
                self.calls += 1
                self_features = set(features)
                if self_features != {'input_ids'}: raise AssertionError(self_features)
                return types.SimpleNamespace(logits=first if self.calls % 2 else second)
        model = Model()
        inputs = {'input_ids': tensor([0, 1]), 'labels': target}
        with patch.dict(sys.modules, {'torch': TORCH}):
            actual, _ = paired.regularized_loss(model, inputs, 1.)
        p, q = 1 / (1 + np.exp(-first)), 1 / (1 + np.exp(-second))
        kl_pq = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
        kl_qp = q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))
        expected = .5 * (bce(first, target) + bce(second, target)) + .5 * (kl_pq + kl_qp).mean()
        self.assertAlmostEqual(float(actual), float(expected), places=6)
        self.assertEqual(model.calls, 2)
        model.training, model.calls = False, 0
        with patch.dict(sys.modules, {'torch': TORCH}):
            evaluation, _ = paired.regularized_loss(model, inputs, 1.)
        self.assertEqual(model.calls, 1)
        self.assertAlmostEqual(float(evaluation), float(bce(first, target)), places=6)

    def test_checkpoint_average_preserves_integer_buffers(self):
        state = {'weight': tensor([2., 6.]), 'buffer': tensor([4], dtype=int)}
        earlier = {'weight': tensor([6., 2.]), 'buffer': tensor([2], dtype=int)}
        with patch.dict(sys.modules, {'torch': TORCH}):
            paired.average_models(types.SimpleNamespace(state_dict=lambda: state),
                                  types.SimpleNamespace(state_dict=lambda: earlier))
        np.testing.assert_allclose(state['weight'], [4., 4.])
        np.testing.assert_array_equal(state['buffer'], [4])

    def test_prepare_does_not_write_inside_original_dataset_folder(self):
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in self.data_dir.rglob('*') if p.is_file()}
        raw = pd.read_csv(self.data_dir / 'train.csv', dtype={'id': str}, keep_default_na=False)
        dev_ids = set(self.dev['id'])
        dev_rows = np.flatnonzero(raw['id'].isin(dev_ids))
        held_rows = np.flatnonzero(~raw['id'].isin(dev_ids))
        class ShuffleSplit:
            def __init__(self, **kwargs): pass
            def split(self, *args): yield dev_rows, held_rows
        stratifiers = types.ModuleType('iterstrat.ml_stratifiers')
        stratifiers.MultilabelStratifiedShuffleSplit = ShuffleSplit
        old = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules,
                    {'iterstrat': types.ModuleType('iterstrat'), 'iterstrat.ml_stratifiers': stratifiers}), \
                    contextlib.redirect_stdout(io.StringIO()):
                dev, held, scorer = base.prepare(self.data_dir, Path(temporary))
                self.assertEqual(advanced.signature(dev), self.reference['run']['dev_hash'])
                self.assertEqual(advanced.signature(held), self.reference['run']['holdout_hash'])
        finally:
            sys.dont_write_bytecode = old
        after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in self.data_dir.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_pair_labels_allow_simultaneous_praise_and_criticism(self):
        labels = np.zeros((2, 21), dtype=int)
        labels[0, :3] = 1
        frame = pd.DataFrame(labels, columns=base.LABELS)
        frame['clean'] = ['one', 'two']
        captured = {}
        def tokenize(reviews, **kwargs):
            captured.update(reviews=reviews, **kwargs)
            return {'input_ids': [[i] for i in range(len(reviews))]}
        dataset = paired.encode_frame(frame, tokenize, list, self.config)
        self.assertEqual(len(dataset), 14)
        self.assertEqual(captured['reviews'], ['one'] * 7 + ['two'] * 7)
        self.assertEqual(captured['text_pair'], paired.ASPECT_TEXTS * 2)
        np.testing.assert_array_equal(dataset[0]['labels'], [1, 1, 1])

    def run_flow(self, root, stop_once=False):
        id_position = {rid: i for i, rid in enumerate(self.dev['id'])}
        fold_indices = [(np.array([id_position[x] for x in split['train_ids']]),
                         np.array([id_position[x] for x in split['oof_ids']])) for split in self.reference['splits']]
        class Splitter:
            def __init__(self, **kwargs): pass
            def split(self, *args): return iter(fold_indices)
        stratifiers = types.ModuleType('iterstrat.ml_stratifiers')
        stratifiers.MultilabelStratifiedKFold = Splitter
        calls, events = [], []
        state = {'interrupt': stop_once}
        all_rows = pd.concat([self.dev, self.holdout])
        lookup = {row['clean']: row[base.LABELS].to_numpy(dtype=float) * .8 + .1
                  for _, row in all_rows.iterrows()}
        original_scorer = base.load_scorer
        def scorer(path):
            instance = original_scorer(path)
            instance.bootstrap = lambda *args: (.99, 1.)
            instance.show = lambda *args: None
            return instance
        def fit(frame, folder, config, segmenter):
            if (folder / 'fit_complete.json').is_file():
                return json.loads((folder / 'fit_complete.json').read_text())
            if folder.name == 'fold_1' and state['interrupt']:
                state['interrupt'] = False
                raise InterruptedError('simulated interruption')
            self.assertFalse(set(frame.id) & set(self.holdout.id))
            fold = int(folder.name[-1])
            self.assertEqual(set(frame.id), set(self.reference['splits'][fold]['train_ids']))
            corrected = paired.apply_training_patches(frame, config, folder)
            self.assertFalse(set(corrected.id) & set(self.reference['splits'][fold]['oof_ids']))
            result = {'training_seconds': 1.}
            base.dump_json(folder / 'fit_complete.json', result)
            calls.append(folder.name)
            events.append(('fit', folder.name))
            return result
        def predict(path, texts, config, segmenter):
            texts = list(texts)
            is_holdout = texts == self.holdout['clean'].tolist()
            events.append(('holdout' if is_holdout else 'oof', Path(path).parent.name))
            if is_holdout:
                self.assertEqual(len(calls), 3)
            return np.array([lookup[text] for text in texts])
        (root / 'score_absa.py').write_bytes((self.data_dir / 'score_absa.py').read_bytes())
        with patch.dict(sys.modules, {'iterstrat': types.ModuleType('iterstrat'),
                                     'iterstrat.ml_stratifiers': stratifiers}), \
                patch.object(paired, 'run_settings', lambda config: {'config': config, 'source': {}}), \
                patch.object(advanced, 'Segmenter', lambda config: list), \
                patch.object(paired, 'fit', fit), patch.object(paired, 'predict', predict), \
                patch.object(base, 'load_scorer', scorer), contextlib.redirect_stdout(io.StringIO()):
            if stop_once:
                with self.assertRaises(InterruptedError):
                    paired.train_cv(self.dev, self.holdout, root, 'new', self.config, reference=self.reference)
                self.assertEqual(calls, ['fold_0'])
            result = paired.train_cv(self.dev, self.holdout, root, 'new', self.config, reference=self.reference)
            self.assertEqual(calls, ['fold_0', 'fold_1', 'fold_2'])
            self.assertTrue(np.allclose(result['ABSA_F1'], 1.))
            np.testing.assert_allclose(np.load(root / 'new/oof.npy'),
                                       np.array([lookup[text] for text in self.dev['clean']]))
            before = list(events)
            paired.train_cv(self.dev, self.holdout, root, 'new', self.config, reference=self.reference)
            self.assertEqual(events, before)
            manifest = json.loads((root / 'new/manifest.json').read_text())
            self.assertEqual(manifest['thresholds'], [.5] * 21)

    def test_full_three_fold_flow_and_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.run_flow(Path(temporary))

    def test_interruption_resumes_without_retraining_completed_fold(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.run_flow(Path(temporary), stop_once=True)

    def test_notebook_starts_full_cv_and_embeds_current_sources(self):
        book = json.loads((ROOT / 'submission_phobert_v2_rdrop_cv3_v1.ipynb').read_text())
        sources = {'PIPELINE_SOURCE': ROOT / 'absa_pipeline.py', 'ADVANCED_SOURCE': ROOT / 'absa_advanced.py',
                   'PAIR_SOURCE': ROOT / 'absa_pair_v2_rdrop.py'}
        setup = {}
        for cell in book['cells']:
            if cell['cell_type'] != 'code': continue
            tree = ast.parse(''.join(cell['source']))
            self.assertEqual(cell['outputs'], [])
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                            setup[target.id] = ast.literal_eval(node.value)
        self.assertIs(setup['RUN_FULL_CV'], True)
        self.assertEqual(setup['EXPECTED_TRAIN_SHA256'], self.file_hashes[str(self.data_dir / 'train.csv')])
        for name, path in sources.items(): self.assertEqual(setup[name], path.read_text())
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(setup['REFERENCE_B64']))) as archive:
            values = np.load(io.BytesIO(archive.read('pair_base256_vncore_tienich/oof.npy')))
            np.testing.assert_array_equal(values, self.reference['oof'])


if __name__ == '__main__':
    unittest.main()
