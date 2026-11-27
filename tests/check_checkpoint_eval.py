"""Kiểm tra metric, split, checkpoint, cache và thứ tự suy luận; không train."""
import ast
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
import absa_checkpoint_eval as cp
import absa_pipeline as base


class CheckpointChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        buffer = io.BytesIO()
        with zipfile.ZipFile(ROOT / 'oof_tham_chieu_tien_ich_v1.zip') as archive:
            with zipfile.ZipFile(buffer, 'w') as subset:
                for name in ['run.json', 'fold_0/split.json', 'fold_0/oof.npy']:
                    full = cp.MODEL_NAME + '/' + name
                    subset.writestr(full, archive.read(full))
        cls.reference = cp.read_reference(buffer.getvalue())
        cls.data = ROOT / 'Data_ABSA_forStudent/Data/train.csv'
        cls.hash = hashlib.sha256(cls.data.read_bytes()).hexdigest()
        cls.frame = cp.validation_frame(cls.data, cls.reference, cls.hash)

    def fixture(self, root):
        directory = root / cp.MODEL_NAME
        cp.dump_json(directory / 'run.json', self.reference['run'])
        cp.dump_json(directory / 'fold_0/split.json', self.reference['split'])
        for epoch in [2, 3, 4]:
            path = directory / f'fold_0/checkpoints/checkpoint-{epoch * 100}'
            cp.dump_json(path / 'trainer_state.json', {'epoch': epoch, 'global_step': epoch * 100})
            cp.dump_json(path / 'config.json', {'num_labels': 3})
            (path / 'model.safetensors').write_bytes(b'fixture, not real weights')
        final = directory / 'fold_0/model'
        cp.dump_json(final / 'config.json', {'num_labels': 3})
        (final / 'model.safetensors').write_bytes(b'fixture final weights')
        return directory

    def test_metric_matches_instructor_scorer(self):
        scorer = base.load_scorer(ROOT / 'Data_ABSA_forStudent/Data/score_absa.py')
        truth = self.frame[cp.LABELS].to_numpy(dtype=int)
        pred = cp.binary(self.reference['oof'])
        _, actual = scorer.to_arrays(pd.DataFrame(truth, columns=cp.LABELS))
        _, predicted = scorer.to_arrays(pd.DataFrame(pred, columns=cp.LABELS))
        self.assertAlmostEqual(cp.main_f1(truth, pred), scorer.core_score(actual, predicted), places=12)
        self.assertAlmostEqual(cp.main_f1(truth, pred), .8779431322305479, places=12)

    def test_data_is_original_and_validation_is_aligned(self):
        self.assertEqual(len(self.frame), 1250)
        self.assertEqual(self.frame['id'].tolist(), self.reference['split']['oof_ids'])
        self.assertFalse(set(self.frame['id']) & set(self.reference['split']['train_ids']))
        with self.assertRaises(ValueError):
            cp.validation_frame(self.data, self.reference, 'wrong checksum')
        self.assertEqual(hashlib.sha256(self.data.read_bytes()).hexdigest(), self.hash)

    def test_selects_previous_epoch_and_rejects_changed_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = self.fixture(Path(temporary))
            records, previous, final = cp.inspect_model(directory, self.reference)
            self.assertEqual(previous['epoch'], 3.)
            self.assertEqual(len(records), 3)
            run = json.loads((directory / 'run.json').read_text())
            run['config']['learning_rate'] *= 2
            cp.dump_json(directory / 'run.json', run)
            with self.assertRaises(ValueError):
                cp.inspect_model(directory, self.reference)

    def test_evaluation_only_predicts_validation_and_uses_cache(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            directory = self.fixture(root)
            _, previous, final = cp.inspect_model(directory, self.reference)
            calls = []
            def predictor(path, texts, run):
                self.assertEqual(texts, self.frame['clean'].tolist()[:len(texts)])
                calls.append((str(path), len(texts)))
                return self.reference['oof'][:len(texts)].copy()
            out, report = cp.evaluate_saved(self.reference, self.frame, previous, final, root / 'results', predictor)
            self.assertEqual([n for _, n in calls], [32, 1250])
            self.assertFalse(report['training_started'])
            self.assertTrue((out / 'label_comparison.csv').is_file())
            self.assertTrue(all(abs(r['chenh_lech_voi_epoch_cuoi']) < 1e-12 for r in report['comparisons']))
            cp.evaluate_saved(self.reference, self.frame, previous, final, root / 'results', predictor)
            self.assertEqual(len(calls), 2)
            with self.assertRaises(ValueError):
                cp.evaluate_saved(self.reference, self.frame.iloc[::-1], previous, final, root / 'results', predictor)

    def test_anchor_mismatch_stops_before_full_inference(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            _, previous, final = cp.inspect_model(self.fixture(root), self.reference)
            calls = []
            def predictor(path, texts, run):
                calls.append(len(texts))
                return np.clip(self.reference['oof'][:len(texts)] + .2, 0, 1)
            with self.assertRaisesRegex(ValueError, 'không khớp OOF'):
                cp.evaluate_saved(self.reference, self.frame, previous, final, root / 'results', predictor)
            self.assertEqual(calls, [32])

    def test_pair_inference_keeps_review_aspect_order(self):
        class Tensor(np.ndarray):
            def float(self): return self
            def cpu(self): return self
            def numpy(self): return np.asarray(self)
        class Batch(dict):
            def to(self, device): return self
        capture = {'reviews': [], 'aspects': []}
        class Tokenizer:
            @classmethod
            def from_pretrained(cls, *args, **kwargs): return cls()
            def __call__(self, reviews, text_pair, **kwargs):
                begin = len(capture['reviews'])
                capture['reviews'].extend(reviews)
                capture['aspects'].extend(text_pair)
                self_kwargs = kwargs
                if self_kwargs['truncation'] != 'only_first': raise AssertionError('Wrong truncation')
                return Batch(input_ids=np.arange(begin, begin + len(reviews)))
        class Model:
            config = types.SimpleNamespace(num_labels=3)
            @classmethod
            def from_pretrained(cls, *args, **kwargs): return cls()
            def to(self, device): return self
            def eval(self): pass
            def __call__(self, input_ids):
                logits = np.stack([input_ids / 20, (input_ids + 1) / 20, (input_ids + 2) / 20], axis=1)
                return types.SimpleNamespace(logits=logits.view(Tensor))
        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None),
            inference_mode=contextlib.nullcontext,
            sigmoid=lambda value: (1 / (1 + np.exp(-value))).view(Tensor))
        transformers = types.SimpleNamespace(AutoTokenizer=Tokenizer, AutoModelForSequenceClassification=Model)
        tqdm = types.SimpleNamespace(tqdm=lambda iterable, **kwargs: iterable)
        segmenter = types.SimpleNamespace(word_segment=lambda text: [text])
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules,
             {'torch': torch, 'transformers': transformers, 'tqdm.auto': tqdm}):
            predictor = cp.SavedPredictor(segmenter, temporary)
            result = predictor(temporary, ['review A', 'review B'], self.reference['run'])
        self.assertEqual(capture['reviews'], ['review A'] * 7 + ['review B'] * 7)
        self.assertEqual(capture['aspects'], self.reference['run']['aspects'] * 2)
        expected = np.stack([np.arange(14) / 20, (np.arange(14) + 1) / 20, (np.arange(14) + 2) / 20], axis=1)
        np.testing.assert_allclose(result, (1 / (1 + np.exp(-expected))).reshape(2, 21))

    def test_notebook_contains_no_training_call_and_embeds_current_helper(self):
        notebook = json.loads((ROOT / 'submission_phobert_danh_gia_checkpoint_v1.ipynb').read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            tree = ast.parse(''.join(cell['source']))
            self.assertIsNone(cell['execution_count'])
            self.assertEqual(cell['outputs'], [])
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, {'fit', 'train', 'train_cv', 'finetune'})
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE'
                                                       for t in node.targets):
                    self.assertEqual(ast.literal_eval(node.value), (ROOT / 'absa_checkpoint_eval.py').read_text())


if __name__ == '__main__':
    unittest.main()
