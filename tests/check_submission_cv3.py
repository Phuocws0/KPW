"""Kiểm tra xuất bài bằng dữ liệu test giả, không đọc test_blind.csv thật."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import absa_submission_cv3 as submit
import absa_pipeline as base
import absa_pair_v2_rdrop as paired


class SubmissionChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.name = 'new_model'
        self.directory = self.root / self.name
        members = []
        for fold in range(3):
            path = self.directory / f'fold_{fold}/model'
            path.mkdir(parents=True)
            (path / 'model.safetensors').write_bytes(b'fake weights, not trained')
            base.dump_json(path / 'config.json', {'num_labels': 3})
            base.dump_json(path.parent / 'fit_complete.json', {'epochs': 4., 'averaged_epochs': [3, 4]})
            members.append({'path': f'{self.name}/fold_{fold}/model', 'weight': 1 / 3,
                            'config': {'fold': fold}})
        self.manifest = {'kind': 'phobert_pair', 'members': members, 'thresholds': [.5] * 21,
                         'aspects': paired.ASPECT_TEXTS}
        base.dump_json(self.directory / 'manifest.json', self.manifest)
        self.test = self.root / 'synthetic_test.csv'
        pd.DataFrame({'id': [f'fake_test_{i}' for i in range(732)],
                      'text': [f'synthetic input {i}' for i in range(732)]}).to_csv(self.test, index=False)
        self.original_hash = hashlib.sha256(self.test.read_bytes()).hexdigest()
        scorer_path = self.root / 'score_absa.py'
        scorer_path.write_bytes((ROOT / 'Data_ABSA_forStudent/Data/score_absa.py').read_bytes())
        self.scorer = base.load_scorer(scorer_path)
        self.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def predictor(self, path, texts, config):
        self.calls.append(config['fold'])
        self.assertEqual(len(texts), 732)
        p = np.full((732, 21), .1)
        p[:, 1:3] = [.8, .6, .7][config['fold']]
        return p

    def export(self, checker=None):
        with contextlib.redirect_stdout(io.StringIO()) as capture:
            result = submit.export_csv(self.root, self.name, self.test, self.predictor,
                                        checker or self.scorer, paired.ASPECT_TEXTS)
        self.assertNotIn('synthetic input', capture.getvalue())
        return result

    def test_official_format_binary_constraints_order_and_cache(self):
        path = self.export()
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        self.assertEqual(list(df.columns), ['id'] + base.LABELS)
        self.assertEqual(len(df), 732)
        self.assertEqual(df['id'].tolist(), [f'fake_test_{i}' for i in range(732)])
        self.assertTrue(df[base.LABELS].isin(['0', '1']).all().all())
        self.assertTrue(df['nhan_vien_nhac'].eq('1').all())
        self.assertTrue(df['nhan_vien_khen'].eq('1').all())
        self.assertTrue(df['nhan_vien_che'].eq('1').all())
        self.assertEqual(self.calls, [0, 1, 2])
        self.export()
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertEqual(hashlib.sha256(self.test.read_bytes()).hexdigest(), self.original_hash)

    def test_incomplete_training_stops_before_prediction(self):
        (self.directory / 'fold_1/fit_complete.json').unlink()
        with self.assertRaises(FileNotFoundError): self.export()
        self.assertEqual(self.calls, [])

    def test_bad_test_ids_or_size_stop_before_prediction(self):
        df = pd.read_csv(self.test)
        df.loc[1, 'id'] = df.loc[0, 'id']
        df.to_csv(self.test, index=False)
        with self.assertRaises(ValueError): self.export()
        self.assertEqual(self.calls, [])
        df.iloc[:731].to_csv(self.test, index=False)
        with self.assertRaises(ValueError): self.export()

    def test_no_silent_threshold_or_model_path_change(self):
        self.manifest['thresholds'][1] = .4
        base.dump_json(self.directory / 'manifest.json', self.manifest)
        with self.assertRaises(ValueError): self.export()
        self.manifest['thresholds'] = [.5] * 21
        self.manifest['members'][0]['path'] = '../outside/model'
        base.dump_json(self.directory / 'manifest.json', self.manifest)
        with self.assertRaises(ValueError): self.export()
        self.assertEqual(self.calls, [])

    def test_format_failure_does_not_publish_submission(self):
        with self.assertRaises(ValueError):
            self.export(types.SimpleNamespace(kiem_tra=lambda *args: 1))
        self.assertEqual(list(self.directory.rglob('submission.csv')), [])

    def test_notebook_submission_cell_is_inference_only(self):
        book = json.loads((ROOT / 'xuat_submission_phobert_v2_cv3.ipynb').read_text())
        cell = next(c for c in book['cells'] if c.get('id') == 'submit-only-code-code')
        tree = ast.parse(''.join(cell['source']))
        source = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'SUBMISSION_EXPORT_SOURCE' for t in node.targets))
        self.assertEqual(source, (ROOT / 'absa_submission_cv3.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, {'fit', 'train', 'train_cv'})


if __name__ == '__main__':
    unittest.main()
