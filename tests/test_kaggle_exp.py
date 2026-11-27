"""Unit & CPU smoke tests cho module thử nghiệm Kaggle và notebook submission_kaggle_exp_v1.ipynb."""

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForSequenceClassification, XLMRobertaModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import absa_kaggle_exp as exp
import absa_pair_v2_rdrop as rdrop
import absa_pipeline as base


class _TinyRobertaTokenizer(PreTrainedTokenizerFast):
    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return [self.bos_token_id] + list(token_ids_0) + [self.eos_token_id]
        return [self.bos_token_id] + list(token_ids_0) + [self.eos_token_id, self.eos_token_id] + list(token_ids_1) + [self.eos_token_id]


def _make_tiny_tokenizer(pair_subclass: bool = False):
    vocab = {'<pad>': 0, '<s>': 1, '</s>': 2, '<unk>': 3}
    for idx in range(4, 120):
        vocab[f'w{idx}'] = idx
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single='<s> $A </s>',
        pair='<s> $A </s> </s> $B </s>',
        special_tokens=[('<s>', 1), ('</s>', 2)],
    )
    cls = _TinyRobertaTokenizer if pair_subclass else PreTrainedTokenizerFast
    return cls(
        tokenizer_object=tok,
        bos_token='<s>',
        eos_token='</s>',
        pad_token='<pad>',
        unk_token='<unk>',
    )


def _synthetic_frame(n: int, prefix: str = 'rev') -> pd.DataFrame:
    rng = np.random.default_rng(123)
    y = (rng.random((n, 7, 3)) > 0.65).astype(int)
    y[:, :, 0] |= y[:, :, 1] | y[:, :, 2]
    df = pd.DataFrame(y.reshape(n, 21), columns=base.LABELS)
    texts = [' '.join(f'w{(i + j) % 90 + 4}' for j in range(6 + (i % 25))) for i in range(n)]
    df.insert(0, 'clean', texts)
    df.insert(0, 'text', texts)
    df.insert(0, 'id', [f'{prefix}_{i}' for i in range(n)])
    return df


class KaggleExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_presets_and_config_validation(self):
        for preset in exp.PRESETS:
            cfg = exp.build_config(preset)
            self.assertEqual(cfg['preset'], preset)
            self.assertIn(cfg['architecture'], {'aspect_query', 'pair_cls'})
            self.assertEqual(cfg['label_patch_sha256'], rdrop.PATCH_SHA256)
        cfg = exp.build_config('bge_m3_joint_512', folds=[0, 1], use_data500=True, epochs=3)
        self.assertEqual(cfg['folds'], [0, 1])
        self.assertTrue(cfg['use_data500'])
        self.assertEqual(cfg['epochs'], 3)
        with self.assertRaises(ValueError):
            exp.build_config('unknown_preset')
        with self.assertRaises(ValueError):
            exp.build_config('bge_m3_joint_512', folds=[0, 0])
        with self.assertRaises(ValueError):
            exp.build_config('bge_m3_joint_512', data500_weight=-0.1)

    def test_truncate_head_tail_preserves_prefix_and_suffix(self):
        tokens = list(range(100))
        kept_short = exp.truncate_head_tail(tokens[:20], budget=30)
        self.assertEqual(kept_short, tokens[:20])
        kept = exp.truncate_head_tail(tokens, budget=20, head_ratio=0.65)
        self.assertEqual(len(kept), 20)
        self.assertEqual(kept[:13], list(range(13)))
        self.assertEqual(kept[13:], list(range(93, 100)))

    def test_encode_reviews_and_pairs_head_tail(self):
        tokenizer = _make_tiny_tokenizer(pair_subclass=True)
        long_text = ' '.join(f'w{4 + (i % 80)}' for i in range(60))
        short_text = 'w4 w5 w6'
        rows, stats = exp.encode_reviews_head_tail([long_text, short_text], tokenizer, max_length=24)
        self.assertEqual(stats['n_texts'], 2)
        self.assertEqual(stats['truncated_count'], 1)
        self.assertEqual(len(rows[0]['input_ids']), 24)
        self.assertLessEqual(len(rows[1]['input_ids']), 24)

        pair_rows, pair_stats = exp.encode_pairs_head_tail(
            [long_text, short_text], ['w10 w11', 'w12 w13'], tokenizer, max_length=24
        )
        self.assertEqual(pair_stats['truncated_count'], 1)
        self.assertEqual(len(pair_rows[0]['input_ids']), 24)
        self.assertEqual(len(pair_rows[0]['attention_mask']), 24)
        asp_ids = tokenizer('w10 w11', add_special_tokens=False)['input_ids']
        # Token khía cạnh ở cuối cặp luôn được giữ nguyên dù review dài vượt khung.
        self.assertEqual(pair_rows[0]['input_ids'][-(len(asp_ids) + 1):-1], asp_ids)

        phobert_tok_dir = ROOT / '.kaggle-phobert-large/assets/phobert-base-v2-tokenizer'
        if phobert_tok_dir.is_dir():
            from transformers import AutoTokenizer
            ptok = AutoTokenizer.from_pretrained(phobert_tok_dir, local_files_only=True, use_fast=False)
            long_vn = ' '.join(['khách_sạn rất đẹp ở đầu bài'] * 30 + ['nhưng cuối bài phòng hơi ồn'] * 30)
            p_rows, p_stats = exp.encode_pairs_head_tail([long_vn], ['phòng'], ptok, max_length=64)
            self.assertEqual(p_stats['truncated_count'], 1)
            self.assertEqual(len(p_rows[0]['input_ids']), 64)
            tail_decoded = ptok.decode(p_rows[0]['input_ids'])
            self.assertIn('ồn', tail_decoded)
            self.assertIn('đầu bài', tail_decoded)

    def test_prepare_fold_train_data_patches_and_data500_controls(self):
        official = _synthetic_frame(4, 'orig')
        patch = rdrop.TRAIN_PATCHES[0]
        # Khớp đúng ID & text hash cho patch đầu tiên để xác minh patch chạy sạch.
        row = pd.read_csv(ROOT / 'Data_ABSA_forStudent/Data/train.csv', dtype={'id': str})
        target = row.loc[row['id'] == patch['id']].iloc[0].copy()
        target['clean'] = base.normalize(target['text'])
        official = pd.concat([official, pd.DataFrame([target])], ignore_index=True)

        extra = _synthetic_frame(4, 'extra')
        extra[base.LABELS] = 0
        # Row 0 có trung tính (nhac=1, khen=0, che=0); Row 1 có khen.
        extra.loc[0, 'tien_nghi_nhac'] = 1
        extra.loc[1, ['phong_nhac', 'phong_khen']] = 1
        extra.loc[1, 'tien_nghi_nhac'] = 1  # Một khía cạnh trung tính đi cùng một lời khen.

        cfg_no_extra = exp.build_config('visobert_joint_512', use_data500=False)
        tr_df, tr_w = exp.prepare_fold_train_data(official, extra, cfg_no_extra, audit_dir=self.root / 'a1')
        self.assertEqual(len(tr_df), len(official))
        np.testing.assert_allclose(tr_w, np.ones(len(official)))
        patched_row = tr_df.loc[tr_df['id'] == patch['id']].iloc[0]
        for label, ch in patch['changes'].items():
            self.assertEqual(int(patched_row[label]), ch['after'])
        # Frame gốc không bị đột biến.
        orig_row = official.loc[official['id'] == patch['id']].iloc[0]
        for label, ch in patch['changes'].items():
            self.assertEqual(int(orig_row[label]), ch['before'])

        cfg_weighted = exp.build_config(
            'visobert_joint_512', use_data500=True, data500_weight=0.5, data500_drop_neutral=True
        )
        tr_df2, tr_w2 = exp.prepare_fold_train_data(official, extra, cfg_weighted)
        self.assertEqual(len(tr_df2), len(official) + 3)
        self.assertNotIn('extra_0', set(tr_df2['id']))
        np.testing.assert_allclose(tr_w2[-3:], np.full(3, 0.5))

    def test_aspect_query_forward_llrd_and_weighted_rdrop(self):
        tiny_cfg = XLMRobertaConfig(
            vocab_size=128, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
        )
        backbone = XLMRobertaModel(tiny_cfg)
        model = exp.AspectQueryABSA(backbone, num_aspects=7, num_heads=4, head_dropout=0.1)
        x = torch.randint(4, 100, (3, 12))
        mask = torch.ones_like(x)
        logits = model(x, mask)
        self.assertEqual(logits.shape, (3, 21))

        groups = exp.build_llrd_optimizer_params(model, backbone_lr=2e-5, head_lr=1e-4, weight_decay=0.01, llrd_decay=0.9)
        lrs = {round(g['lr'], 9) for g in groups}
        self.assertIn(round(1e-4, 9), lrs)
        self.assertIn(round(2e-5, 9), lrs)
        self.assertIn(round(2e-5 * 0.9, 9), lrs)
        self.assertIn(round(2e-5 * (0.9 ** 2), 9), lrs)

        model.train()
        batch = {
            'input_ids': x,
            'attention_mask': mask,
            'labels': torch.randint(0, 2, (3, 21)).float(),
            'sample_weight': torch.tensor([1.0, 0.5, 1.0]),
        }
        loss, out = exp.compute_weighted_rdrop_loss(model, batch, rdrop_alpha=1.0, label_smoothing=0.02)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(out.shape, (3, 21))
        loss.backward()

    def test_cpu_smoke_fit_and_predict_roundtrip_and_reload(self):
        tok = _make_tiny_tokenizer()
        tiny_cfg = XLMRobertaConfig(
            vocab_size=128, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
        )

        def fake_build(cfg, seed):
            torch.manual_seed(seed)
            return exp.AspectQueryABSA(XLMRobertaModel(tiny_cfg), num_aspects=7, num_heads=4), tok

        cfg = exp.build_config(
            'bge_m3_joint_512',
            model_name='tiny_xlmr',
            max_length=32,
            batch_size=4,
            gradient_accumulation_steps=1,
            eval_batch_size=4,
            epochs=2,
            average_last_two=True,
            gradient_checkpointing=False,
            allow_cpu=True,
            log_steps=1,
        )
        train_df = _synthetic_frame(8, 'tr')
        weights = np.ones(len(train_df), dtype=np.float32)
        fold_dir = self.root / 'fold_0'

        with mock.patch.object(exp, '_build_training_model', side_effect=fake_build):
            info = exp.fit_fold(train_df, weights, fold_dir, cfg, lambda xs: xs, seed=42)
        self.assertEqual(info['averaged_epochs'], [1, 2])
        self.assertTrue((fold_dir / 'fit_complete.json').is_file())
        self.assertTrue((fold_dir / 'model' / 'model.safetensors').is_file())

        probs = exp.predict_fold(fold_dir / 'model', train_df['clean'].tolist()[:5], cfg, lambda xs: xs)
        self.assertEqual(probs.shape, (5, 21))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

        # Gọi lại fit_fold phải tái sử dụng checkpoint đã xong mà không train lại.
        with mock.patch.object(exp, '_build_training_model', side_effect=AssertionError('Không được train lại')):
            cached = exp.fit_fold(train_df, weights, fold_dir, cfg, lambda xs: xs, seed=42)
        self.assertEqual(cached['epochs'], 2)

    def test_bucketed_batch_sampler_covers_all_indices(self):
        sampler = exp.BucketedBatchSampler([10, 50, 12, 80, 14, 20, 7], batch_size=3, seed=42, mega_mult=2)
        batches = list(sampler)
        seen = [idx for b in batches for idx in b]
        self.assertEqual(sorted(seen), list(range(7)))

    def test_diagnostics_and_oof_calibration_no_leakage(self):
        df_oof = _synthetic_frame(20, 'oof')
        df_oof.loc[0, 'clean'] = ' '.join(['khach san sach'] * 40)  # >80w, không dấu
        df_oof.loc[1, 'clean'] = ' '.join(['khách sạn sạch'] * 90)  # >160w, có dấu
        df_hold = _synthetic_frame(12, 'hold')

        truth_oof = df_oof[base.LABELS].to_numpy(dtype=float)
        probs_oof = np.clip(truth_oof * 0.7 + 0.15, 0.05, 0.95)
        truth_hold = df_hold[base.LABELS].to_numpy(dtype=float)
        probs_hold = np.clip(truth_hold * 0.7 + 0.15, 0.05, 0.95)

        diag = exp.compute_slice_diagnostics(df_oof, probs_oof)
        self.assertGreater(diag['ABSA_F1'], 0.9)
        self.assertEqual(diag['slices']['no_accent']['n'], 20 - 1)  # df_oof synthetic dùng w4.. không dấu trừ row 1
        self.assertEqual(diag['slices']['accented']['n'], 1)
        self.assertEqual(diag['slices']['len_gt_160w']['n'], 1)

        base_oof = np.full_like(probs_oof, 0.4)
        base_hold = np.full_like(probs_hold, 0.4)
        cal = exp.evaluate_oof_calibration_and_blend(
            df_oof, probs_oof, df_hold, probs_hold, baseline_oof=base_oof, baseline_holdout=base_hold
        )
        self.assertAlmostEqual(cal['new_holdout_f1_05'], 1.0)
        self.assertIn('baseline_comparison', cal)
        self.assertGreater(cal['baseline_comparison']['delta_new_vs_base_holdout'], 0.2)

    def test_baseline_requires_the_saved_row_order(self):
        oof = self.root / 'oof.npy'
        holdout = self.root / 'holdout.npy'
        np.save(oof, np.full((2, 21), 0.2))
        np.save(holdout, np.full((2, 21), 0.7))
        split = self.root / 'split.json'
        split.write_text(json.dumps({'oof_ids': ['val-a', 'val-b']}))
        held_ids = self.root / 'holdout_ids.json'
        held_ids.write_text(json.dumps(['held-a', 'held-b']))
        inputs = {'phobert_fold1_npy': oof, 'base_v2_holdout_npy': holdout,
                  'split_json': split, 'baseline_holdout_ids': held_ids}
        _, values = exp.load_baseline(inputs, ['val-a', 'val-b'], ['held-a', 'held-b'])
        np.testing.assert_allclose(values, 0.7)
        with self.assertRaisesRegex(ValueError, 'Thứ tự ID'):
            exp.load_baseline(inputs, ['val-a', 'val-b'], ['held-b', 'held-a'])

    def test_constant_data500_weight_does_not_cancel_within_batch(self):
        class ZeroLogits(torch.nn.Module):
            def forward(self, input_ids, attention_mask):
                return torch.zeros((len(input_ids), 21))

        batch = {'input_ids': torch.ones((2, 12), dtype=torch.long),
                 'attention_mask': torch.ones((2, 12)), 'labels': torch.zeros((2, 21))}
        full, _ = exp.compute_weighted_rdrop_loss(ZeroLogits(), batch, rdrop_alpha=0)
        batch['sample_weight'] = torch.full((2,), 0.5)
        weighted, _ = exp.compute_weighted_rdrop_loss(ZeroLogits(), batch, rdrop_alpha=0)
        self.assertAlmostEqual(weighted.item(), 0.5 * full.item())

    def test_notebook_valid_json_and_code_bundle_exact_sync(self):
        nb_path = ROOT / 'submission_kaggle_exp_v1.ipynb'
        self.assertTrue(nb_path.is_file(), 'Thiếu submission_kaggle_exp_v1.ipynb')
        raw_text = nb_path.read_text(encoding='utf-8')
        self.assertNotIn('test_blind.csv', raw_text)
        nb = json.loads(raw_text)
        self.assertEqual(nb['nbformat'], 4)
        cells = {c['id']: c for c in nb['cells']}
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))

        setup_ns = {}
        setup_tree = ast.parse(''.join(cells['setup']['source']))
        assigns = [
            n for n in setup_tree.body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in {'CODE_SHA256', 'CODE_BUNDLE_B64'}
        ]
        self.assertEqual(len(assigns), 2)
        exec(compile(ast.Module(body=assigns, type_ignores=[]), '<setup>', 'exec'), setup_ns)
        code_sha = setup_ns['CODE_SHA256']
        bundle_b64 = setup_ns['CODE_BUNDLE_B64']
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(bundle_b64))) as zf:
            self.assertEqual(set(zf.namelist()), set(exp.BUNDLE_MODULES))
            for name in exp.BUNDLE_MODULES:
                disk_bytes = (ROOT / name).read_bytes()
                zip_bytes = zf.read(name)
                self.assertEqual(zip_bytes, disk_bytes, f'Bundle lệch với {name} trên đĩa')
                self.assertEqual(hashlib.sha256(zip_bytes).hexdigest(), code_sha[name])

    def test_pair_cls_cpu_smoke_roundtrip(self):
        tok = _make_tiny_tokenizer()
        tiny_cfg = XLMRobertaConfig(
            vocab_size=128, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
            num_labels=3, problem_type='multi_label_classification',
        )

        def fake_build(cfg, seed):
            torch.manual_seed(seed)
            return XLMRobertaForSequenceClassification(tiny_cfg), tok

        cfg = exp.build_config(
            'phobert_v2_pair_clean',
            model_name='tiny_xlmr_pair',
            segmenter='raw',
            max_length=32,
            batch_size=7,
            gradient_accumulation_steps=1,
            eval_batch_size=7,
            epochs=2,
            average_last_two=True,
            allow_cpu=True,
            log_steps=2,
        )
        train_df = _synthetic_frame(4, 'pair')
        weights = np.ones(len(train_df), dtype=np.float32)
        fold_dir = self.root / 'pair_fold_0'

        with mock.patch.object(exp, '_build_training_model', side_effect=fake_build):
            info = exp.fit_fold(train_df, weights, fold_dir, cfg, lambda xs: ['w4 w5'] * len(xs), seed=42)
        self.assertEqual(info['n_dataset_items'], 28)
        probs = exp.predict_fold(fold_dir / 'model', train_df['clean'].tolist(), cfg, lambda xs: ['w4 w5'] * len(xs))
        self.assertEqual(probs.shape, (4, 21))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_resolve_kaggle_inputs_rejects_unsafe_zip_and_finds_files(self):
        data_dir = self.root / 'kaggle_ds'
        data_dir.mkdir()
        (data_dir / 'train.csv').write_text('id,text\n', encoding='utf-8')
        (data_dir / 'score_absa.py').write_text('# scorer\n', encoding='utf-8')
        resolved = exp.resolve_kaggle_inputs([data_dir], extract_dir=self.root / 'extract')
        self.assertEqual(resolved['train_csv'], data_dir / 'train.csv')
        self.assertEqual(resolved['score_absa'], data_dir / 'score_absa.py')

        bad_zip = self.root / 'bad.zip'
        with zipfile.ZipFile(bad_zip, 'w') as zf:
            zf.writestr('../escape.txt', b'x')
        with self.assertRaises(ValueError):
            exp._safe_extract_zip(bad_zip, self.root / 'safe_out')


if __name__ == '__main__':
    unittest.main()
