"""Module thử nghiệm Kaggle ABSA: Aspect-Query 512 token, Head+Tail, LLRD, R-Drop và đối chứng sạch."""

from __future__ import annotations

import argparse
import base64
import copy
import gc
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

import absa_advanced as advanced
import absa_pair_evidence_data500 as evidence
import absa_pair_v2_rdrop as rdrop
import absa_pipeline as base


PRESETS = {
    'bge_m3_joint_512': {
        'model_name': 'BAAI/bge-m3',
        'revision': '5617a9f61b028005a4858fdac845db406aefb181',
        'architecture': 'aspect_query',
        'segmenter': 'raw',
        'max_length': 512,
        'batch_size': 2,
        'gradient_accumulation_steps': 8,
        'eval_batch_size': 8,
        'epochs': 5,
        'backbone_lr': 2e-5,
        'head_lr': 1e-4,
        'llrd_decay': 0.93,
        'rdrop_alpha': 1.0,
        'gradient_checkpointing': True,
        'average_last_two': True,
        'head_dropout': 0.15,
        'num_heads': 8,
    },
    'xlmr_large_joint_512': {
        'model_name': 'FacebookAI/xlm-roberta-large',
        'architecture': 'aspect_query',
        'segmenter': 'raw',
        'max_length': 512,
        'batch_size': 2,
        'gradient_accumulation_steps': 8,
        'eval_batch_size': 8,
        'epochs': 5,
        'backbone_lr': 1.5e-5,
        'head_lr': 1e-4,
        'llrd_decay': 0.93,
        'rdrop_alpha': 1.0,
        'gradient_checkpointing': True,
        'average_last_two': True,
        'head_dropout': 0.15,
        'num_heads': 8,
    },
    'visobert_joint_512': {
        'model_name': 'uitnlp/visobert',
        'architecture': 'aspect_query',
        'segmenter': 'raw',
        'max_length': 512,
        'batch_size': 8,
        'gradient_accumulation_steps': 2,
        'eval_batch_size': 16,
        'epochs': 5,
        'backbone_lr': 3e-5,
        'head_lr': 1.5e-4,
        'llrd_decay': 0.95,
        'rdrop_alpha': 1.0,
        'gradient_checkpointing': False,
        'average_last_two': True,
        'head_dropout': 0.15,
        'num_heads': 8,
    },
    'phobert_v2_joint_256': {
        'model_name': 'vinai/phobert-base-v2',
        'architecture': 'aspect_query',
        'segmenter': 'vncorenlp',
        'max_length': 256,
        'batch_size': 8,
        'gradient_accumulation_steps': 2,
        'eval_batch_size': 16,
        'epochs': 5,
        'backbone_lr': 2.5e-5,
        'head_lr': 1e-4,
        'llrd_decay': 0.95,
        'rdrop_alpha': 1.0,
        'gradient_checkpointing': False,
        'average_last_two': True,
        'head_dropout': 0.15,
        'num_heads': 8,
    },
    'phobert_v2_pair_clean': {
        'model_name': 'vinai/phobert-base-v2',
        'architecture': 'pair_cls',
        'segmenter': 'vncorenlp',
        'max_length': 256,
        'batch_size': 4,
        'gradient_accumulation_steps': 4,
        'eval_batch_size': 16,
        'epochs': 4,
        'backbone_lr': 2e-5,
        'head_lr': 2e-5,
        'llrd_decay': 1.0,
        'rdrop_alpha': 1.0,
        'gradient_checkpointing': False,
        'average_last_two': True,
        'head_dropout': 0.1,
        'num_heads': 8,
    },
}

BUNDLE_MODULES = (
    'absa_pipeline.py',
    'absa_advanced.py',
    'absa_pair_v2_rdrop.py',
    'absa_pair_evidence_data500.py',
    'absa_kaggle_exp.py',
)


def build_config(preset_name: str = 'bge_m3_joint_512', **overrides) -> dict:
    """Xây cấu hình đầy đủ từ preset và kiểm tra ràng buộc hợp lệ."""
    if preset_name not in PRESETS:
        raise ValueError(f'Preset không hỗ trợ: {preset_name}. Chọn trong {sorted(PRESETS)}')
    cfg = {
        'preset': preset_name,
        **PRESETS[preset_name],
        'seed': 42,
        'folds': [0],
        'use_data500': False,
        'data500_weight': 0.5,
        'data500_drop_neutral': False,
        'apply_train_patches': True,
        'label_patch_sha256': rdrop.PATCH_SHA256,
        'warmup_ratio': 0.08,
        'weight_decay': 0.01,
        'label_smoothing': 0.0,
        'head_ratio': 0.65,
        'max_grad_norm': 1.0,
        'fp16': True,
        'log_steps': 25,
        'allow_cpu': False,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    if cfg['architecture'] not in {'aspect_query', 'pair_cls'}:
        raise ValueError(f"Kiến trúc không hợp lệ: {cfg['architecture']}")
    if cfg['segmenter'] not in {'raw', 'pyvi', 'vncorenlp'}:
        raise ValueError(f"Segmenter không hợp lệ: {cfg['segmenter']}")
    if cfg['max_length'] < 32 or cfg['batch_size'] < 1 or cfg['gradient_accumulation_steps'] < 1:
        raise ValueError('Tham số max_length / batch_size / accumulation phải dương.')
    if not (0.0 <= cfg['data500_weight'] <= 2.0):
        raise ValueError('data500_weight phải nằm trong [0.0, 2.0].')
    if not (0.0 <= cfg['label_smoothing'] < 0.2):
        raise ValueError('label_smoothing phải nằm trong [0.0, 0.2).')
    if not (0.0 < cfg['head_ratio'] < 1.0):
        raise ValueError('head_ratio phải nằm trong (0, 1).')
    folds = list(cfg['folds'])
    if not folds or len(set(folds)) != len(folds) or any(f not in {0, 1, 2} for f in folds):
        raise ValueError('folds phải là tập con không trùng của [0, 1, 2].')
    cfg['folds'] = folds
    return cfg


def collect_runtime_info() -> dict:
    """Ghi phiên bản các thư viện đang cài đặt mà không ép buộc package tùy chọn."""
    packages = {}
    for pkg in ('torch', 'transformers', 'accelerate', 'safetensors', 'numpy', 'pandas',
                'scikit-learn', 'iterative-stratification', 'py_vncorenlp', 'pyvi'):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        'packages': packages,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _safe_extract_zip(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f'Đường dẫn không an toàn trong zip: {member.filename}')
        archive.extractall(root)
    return root


def resolve_kaggle_inputs(search_roots=None, extract_dir: Path = Path('/kaggle/temp/kpw_inputs')) -> dict:
    """Tìm dataset KPW trong /kaggle/input hoặc thư mục local an toàn và chuẩn hóa đường dẫn."""
    if search_roots is not None:
        roots = [Path(p) for p in search_roots if Path(p).exists()]
    elif Path('/kaggle/input').exists() and any(Path('/kaggle/input').iterdir()):
        roots = [Path('/kaggle/input')]
    else:
        roots = [Path(p) for p in ('Data_ABSA_forStudent/Data', 'du_lieu_bo_sung_v2') if Path(p).exists()]
    if not roots:
        raise FileNotFoundError('Không tìm thấy thư mục input nào.')

    def scan(name: str):
        found = []
        for r in roots:
            for p in r.rglob(name):
                if not any(part.startswith('.') and part != '.' for part in p.parts):
                    found.append(p)
        return sorted(set(found))

    for zip_name in ('kpw_large_inputs.zip', 'kpw_vit5_inputs.zip'):
        zips = scan(zip_name)
        if len(zips) == 1 and not scan('official_fold1.csv'):
            extracted = _safe_extract_zip(zips[0], extract_dir)
            roots.insert(0, extracted)
            break

    def first_or_none(name: str):
        matches = scan(name)
        return matches[0] if matches else None

    score_files = scan('score_absa.py')
    if not score_files:
        raise FileNotFoundError('Thiếu score_absa.py trong dataset đầu vào.')

    resolved = {
        'score_absa': score_files[0],
        'train_csv': first_or_none('train.csv'),
        'official_fold1': first_or_none('official_fold1.csv'),
        'holdout_csv': first_or_none('holdout.csv'),
        'split_json': first_or_none('split.json'),
        'data500': first_or_none('data500_clean_v2.csv') or first_or_none('du_lieu_them.csv'),
        'wheels_dir': first_or_none('wheels'),
        'vncorenlp_dir': first_or_none('vncorenlp'),
        'java_bin': first_or_none('java_runtime.bin'),
        'phobert_fold1_npy': first_or_none('phobert_fold1.npy'),
        'base_v2_holdout_npy': first_or_none('base_v2_holdout.npy'),
        'baseline_holdout_ids': first_or_none('holdout_ids.json'),
    }
    if resolved['train_csv'] is None and (resolved['official_fold1'] is None or resolved['holdout_csv'] is None):
        raise FileNotFoundError('Cần gắn train.csv (hoặc bộ official_fold1.csv + holdout.csv).')
    return resolved


def make_text_segmenter(cfg: dict, inputs: dict | None = None):
    """Tạo segmenter cho văn bản; chế độ 'raw' trả nguyên bản text đã chuẩn hóa."""
    if cfg['segmenter'] == 'raw':
        return lambda texts: [base.normalize(t) for t in texts]
    seg_cfg = dict(cfg)
    if seg_cfg['segmenter'] == 'vncorenlp' and not seg_cfg.get('vncorenlp_dir'):
        if inputs and inputs.get('vncorenlp_dir'):
            seg_cfg['vncorenlp_dir'] = str(inputs['vncorenlp_dir'])
        else:
            raise FileNotFoundError('Preset dùng PhoBERT/VnCoreNLP nhưng thiếu thư mục vncorenlp.')
    return advanced.Segmenter(seg_cfg)


def load_dev_holdout_splits(inputs: dict, work_dir: Path, seed: int = 42, folds_requested=(0,)):
    """Tạo đúng cặp (dev 3750, holdout 938) và danh sách 3 fold không rò rỉ dữ liệu."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    scorer_path = Path(inputs['score_absa'])

    if inputs.get('train_csv') is not None:
        raw_dir = work_dir / '_split_stage'
        raw_dir.mkdir(parents=True, exist_ok=True)
        # Đặt train.csv & score_absa.py tạm cạnh nhau để gọi đúng base.prepare mà không đụng file gốc.
        for fname, src in (('train.csv', inputs['train_csv']), ('score_absa.py', scorer_path)):
            dst = raw_dir / fname
            target_src = Path(src).resolve()
            if dst.exists() or dst.is_symlink():
                if dst.resolve() != target_src:
                    dst.unlink()
                    dst.symlink_to(target_src)
            else:
                dst.symlink_to(target_src)
        dev, holdout, _ = base.prepare(raw_dir, work_dir / '_prepared_split', seed=seed, validation_size=0.2)
        dev = dev.reset_index(drop=True)
        holdout = holdout.reset_index(drop=True)
        splitter = MultilabelStratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        splits = []
        for tr_idx, va_idx in splitter.split(np.zeros(len(dev)), dev[base.LABELS].to_numpy()):
            splits.append({
                'train_ids': dev.iloc[tr_idx]['id'].tolist(),
                'oof_ids': dev.iloc[va_idx]['id'].tolist(),
            })
        if inputs.get('split_json') is not None:
            saved_split = json.loads(Path(inputs['split_json']).read_text())
            if (splits[0]['train_ids'] != saved_split['train_ids']
                    or splits[0]['oof_ids'] != saved_split['oof_ids']):
                raise ValueError('Fold 1 tự chia từ train.csv không khớp split.json đối chứng.')
    else:
        official = evidence.read_train(inputs['official_fold1'])
        holdout = evidence.read_train(inputs['holdout_csv'])
        if set(official['id']) & set(holdout['id']):
            raise ValueError('Dev và holdout bị trùng ID.')
        if list(folds_requested) != [0]:
            raise ValueError('Chạy nhiều fold (CV3) cần gắn file gốc train.csv để giữ đúng thứ tự 3 fold.')
        if inputs.get('split_json') is None:
            raise FileNotFoundError('Thiếu split.json kèm official_fold1.csv.')
        saved_split = json.loads(Path(inputs['split_json']).read_text())
        splits = [{'train_ids': saved_split['train_ids'], 'oof_ids': saved_split['oof_ids']}]
        fold_ids = splits[0]['train_ids'] + splits[0]['oof_ids']
        if len(set(fold_ids)) != len(fold_ids) or set(fold_ids) != set(official['id']):
            raise ValueError('Split fold 1 bị trùng ID hoặc khác với official_fold1.csv.')
        dev = official.reset_index(drop=True)

    extra_df = None
    if inputs.get('data500') is not None:
        extra_df = evidence.read_train(inputs['data500'])
        if set(extra_df['id']) & (set(dev['id']) | set(holdout['id'])):
            raise ValueError('Data500 bị trùng ID với dev/holdout.')
        if set(extra_df['clean']) & (set(dev['clean']) | set(holdout['clean'])):
            raise ValueError('Data500 bị trùng nội dung review với dev/holdout.')

    return dev, holdout, splits, scorer_path, extra_df


def prepare_fold_train_data(official_train: pd.DataFrame, extra_df: pd.DataFrame | None,
                            cfg: dict, audit_dir: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Áp dụng 3 patch sạch lên phần train gốc và ghép Data500 Clean v2 theo cấu hình."""
    patched = rdrop.apply_training_patches(official_train, cfg, audit_dir)
    weights = np.ones(len(patched), dtype=np.float32)

    if not cfg.get('use_data500') or extra_df is None or float(cfg.get('data500_weight', 0.0)) == 0.0:
        return patched.reset_index(drop=True), weights

    extra = extra_df.copy(deep=True).reset_index(drop=True)
    if cfg.get('data500_drop_neutral'):
        shaped = extra[base.LABELS].to_numpy(dtype=int).reshape(-1, len(base.ASPECTS), 3)
        only_neutral = shaped[:, :, 0].any(axis=1) & ~shaped[:, :, 1:].any(axis=(1, 2))
        extra = extra.loc[~only_neutral].reset_index(drop=True)

    extra_weights = np.full(len(extra), float(cfg['data500_weight']), dtype=np.float32)
    combined = pd.concat([patched, extra], ignore_index=True)
    all_weights = np.concatenate([weights, extra_weights])
    return combined, all_weights


def truncate_head_tail(token_ids: list[int], budget: int, head_ratio: float = 0.65) -> list[int]:
    """Cắt token giữ cả phần đầu và phần cuối review khi vượt quá budget."""
    if budget <= 0:
        raise ValueError('budget token phải lớn hơn 0.')
    if len(token_ids) <= budget:
        return list(token_ids)
    head_len = max(1, min(budget - 1, int(round(budget * head_ratio)))) if budget > 1 else 1
    tail_len = budget - head_len
    if tail_len == 0:
        return list(token_ids[:head_len])
    return list(token_ids[:head_len]) + list(token_ids[-tail_len:])


def encode_reviews_head_tail(texts: list[str], tokenizer, max_length: int,
                             head_ratio: float = 0.65) -> tuple[list[dict], dict]:
    """Encode review đơn lẻ với cắt đầu+đuôi và thống kê tỷ lệ cắt."""
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    if bos is None or eos is None or tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError('Preset cần tokenizer RoBERTa với cấu trúc <s> review </s>.')
    special_count = 2
    budget = max_length - special_count
    if budget <= 0:
        raise ValueError(f'max_length={max_length} quá nhỏ so với special tokens ({special_count}).')
    raw_ids = tokenizer(list(texts), add_special_tokens=False, truncation=False)['input_ids']
    lengths = np.array([len(ids) + special_count for ids in raw_ids], dtype=int)
    rows = []
    for ids in raw_ids:
        kept = truncate_head_tail(ids, budget, head_ratio=head_ratio)
        input_ids = [bos, *kept, eos]
        rows.append({'input_ids': input_ids, 'attention_mask': [1] * len(input_ids)})
    stats = {
        'n_texts': len(texts),
        'truncated_count': int((lengths > max_length).sum()),
        'truncated_ratio': float((lengths > max_length).mean()) if len(lengths) else 0.0,
        'p95_tokens': float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
        'max_tokens': int(lengths.max()) if len(lengths) else 0,
    }
    return rows, stats


def encode_pairs_head_tail(reviews: list[str], aspects: list[str], tokenizer,
                           max_length: int, head_ratio: float = 0.65) -> tuple[list[dict], dict]:
    """Encode các cặp (review, aspect) với cắt đầu+đuôi chỉ ở phía review."""
    if len(reviews) != len(aspects):
        raise ValueError('Số review và số aspect phải bằng nhau.')
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    if bos is None or eos is None or tokenizer.num_special_tokens_to_add(pair=True) != 4:
        raise ValueError('Preset cần tokenizer RoBERTa với cấu trúc <s> review </s></s> aspect </s>.')
    special_count = 4
    rev_raw = tokenizer(list(reviews), add_special_tokens=False, truncation=False)['input_ids']
    asp_raw = tokenizer(list(aspects), add_special_tokens=False, truncation=False)['input_ids']
    lengths = []
    rows = []
    truncated = 0
    for r_ids, a_ids in zip(rev_raw, asp_raw):
        total = len(r_ids) + len(a_ids) + special_count
        lengths.append(total)
        budget = max_length - len(a_ids) - special_count
        if len(r_ids) > budget:
            truncated += 1
        kept = truncate_head_tail(r_ids, budget, head_ratio=head_ratio)
        input_ids = [bos, *kept, eos, eos, *a_ids, eos]
        rows.append({'input_ids': input_ids, 'attention_mask': [1] * len(input_ids)})
    lengths_arr = np.array(lengths, dtype=int)
    stats = {
        'n_pairs': len(rows),
        'truncated_count': int(truncated),
        'truncated_ratio': float(truncated / len(rows)) if rows else 0.0,
        'p95_tokens': float(np.percentile(lengths_arr, 95)) if len(lengths_arr) else 0.0,
        'max_tokens': int(lengths_arr.max()) if len(lengths_arr) else 0,
    }
    return rows, stats


class _EncodedDataset(Dataset):
    def __init__(self, features: list[dict], labels: np.ndarray | None = None,
                 sample_weights: np.ndarray | None = None):
        self.features = features
        self.labels = None if labels is None else np.asarray(labels, dtype=np.float32)
        self.sample_weights = None if sample_weights is None else np.asarray(sample_weights, dtype=np.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        item = dict(self.features[index])
        if self.labels is not None:
            item['labels'] = self.labels[index]
        if self.sample_weights is not None:
            item['sample_weight'] = self.sample_weights[index]
        return item


class BucketedBatchSampler(Sampler):
    """Gom batch theo độ dài gần nhau trong mega-batch để giảm padding mà vẫn ngẫu nhiên."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, mega_mult: int = 50):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.mega_mult = mega_mult
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.lengths))
        mega = max(self.batch_size, self.batch_size * self.mega_mult)
        batches = []
        for start in range(0, len(order), mega):
            chunk = order[start:start + mega]
            chunk = chunk[np.argsort([self.lengths[i] for i in chunk], kind='mergesort')]
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start:b_start + self.batch_size].tolist())
        perm = rng.permutation(len(batches))
        for idx in perm:
            yield batches[idx]

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)


def _build_collate(pad_token_id: int, pad_to_multiple_of: int = 8):
    def collate(rows: list[dict]) -> dict:
        max_len = max(len(r['input_ids']) for r in rows)
        if pad_to_multiple_of and max_len % pad_to_multiple_of:
            max_len = ((max_len // pad_to_multiple_of) + 1) * pad_to_multiple_of
        input_ids = []
        attention_mask = []
        for r in rows:
            pad_len = max_len - len(r['input_ids'])
            input_ids.append(r['input_ids'] + [pad_token_id] * pad_len)
            attention_mask.append(r['attention_mask'] + [0] * pad_len)
        batch = {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        }
        if 'labels' in rows[0]:
            batch['labels'] = torch.tensor(np.stack([r['labels'] for r in rows]), dtype=torch.float32)
        if 'sample_weight' in rows[0]:
            batch['sample_weight'] = torch.tensor([r['sample_weight'] for r in rows], dtype=torch.float32)
        return batch

    return collate


class AspectQueryABSA(nn.Module):
    """Đầu đọc 7 truy vấn khía cạnh tương tác chéo (Aspect-Query Cross-Attention + Self-Attention + MSD)."""

    def __init__(self, backbone: nn.Module, num_aspects: int = 7, num_heads: int = 8, head_dropout: float = 0.15):
        super().__init__()
        self.backbone = backbone
        hidden_size = int(backbone.config.hidden_size)
        if hidden_size % num_heads != 0:
            num_heads = math.gcd(hidden_size, num_heads) or 1
        self.num_aspects = num_aspects
        self.aspect_queries = nn.Parameter(torch.randn(num_aspects, hidden_size) * 0.02)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=head_dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.aspect_self_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=head_dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.norm3 = nn.LayerNorm(hidden_size)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.classifier = nn.Linear(hidden_size * 2, 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        # Giữ phần attention cross-aspect và LayerNorm ở FP32 để tránh tràn/thiếu số học khi bật FP16 autocast.
        with torch.amp.autocast(hidden.device.type, enabled=False):
            h = hidden.float()
            cls = h[:, 0, :]
            key_padding_mask = ~attention_mask.bool()
            queries = self.aspect_queries.unsqueeze(0).expand(h.size(0), -1, -1)
            attended, _ = self.cross_attn(queries, h, h, key_padding_mask=key_padding_mask, need_weights=False)
            aspect_repr = self.norm1(queries + attended)
            interacted, _ = self.aspect_self_attn(aspect_repr, aspect_repr, aspect_repr, need_weights=False)
            aspect_repr = self.norm2(aspect_repr + interacted)
            aspect_repr = self.norm3(aspect_repr + self.ffn(aspect_repr))
            combined = torch.cat([aspect_repr, cls.unsqueeze(1).expand_as(aspect_repr)], dim=-1)
            logits = sum(self.classifier(drop(combined)) for drop in self.dropouts) / len(self.dropouts)
            return logits.reshape(h.size(0), self.num_aspects * 3)


def _layer_depth(param_name: str, num_layers: int) -> int | None:
    """Trả về độ sâu tính từ tầng encoder trên cùng (0 = trên cùng, num_layers = embedding), hoặc None cho head."""
    if not param_name.startswith('backbone.') and any(
        k in param_name for k in ('aspect_queries', 'cross_attn', 'aspect_self_attn', 'norm', 'ffn', 'classifier')
    ):
        return None
    marker = '.encoder.layer.'
    if marker in param_name:
        after = param_name.split(marker, 1)[1]
        layer_idx = int(after.split('.', 1)[0])
        return max(0, num_layers - 1 - layer_idx)
    if '.embeddings.' in param_name:
        return num_layers
    if 'classifier' in param_name:
        return None
    return 0


def build_llrd_optimizer_params(model: nn.Module, backbone_lr: float, head_lr: float,
                                weight_decay: float, llrd_decay: float) -> list[dict]:
    """Tạo nhóm tham số AdamW với Layer-wise Learning Rate Decay và không weight_decay cho bias/LayerNorm."""
    backbone = getattr(model, 'backbone', model)
    num_layers = int(getattr(backbone.config, 'num_hidden_layers', 12))
    no_decay = ('bias', 'LayerNorm.weight', 'LayerNorm.bias', 'norm1', 'norm2', 'norm3')
    grouped: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        depth = _layer_depth(name, num_layers)
        lr = head_lr if depth is None else backbone_lr * (llrd_decay ** depth)
        wd = 0.0 if any(tok in name for tok in no_decay) else weight_decay
        grouped.setdefault((lr, wd), []).append(param)
    return [{'params': params, 'lr': lr, 'weight_decay': wd} for (lr, wd), params in grouped.items()]


def compute_weighted_rdrop_loss(model: nn.Module, batch: dict, rdrop_alpha: float,
                                label_smoothing: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính BCE có trọng số theo mẫu cộng Bernoulli R-Drop consistency."""
    targets = batch['labels'].float()
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    weights = batch.get('sample_weight')
    inputs = {'input_ids': batch['input_ids'], 'attention_mask': batch['attention_mask']}

    def forward_logits():
        out = model(**inputs)
        return out.logits if hasattr(out, 'logits') else out

    logits_a = forward_logits().float()
    loss_a_elem = F.binary_cross_entropy_with_logits(logits_a, targets, reduction='none').mean(dim=-1)
    w = 1.0 if weights is None else weights.float()
    # Chuẩn hóa theo số mẫu để batch toàn Data500 vẫn có trọng số thấp hơn.
    loss_a = (loss_a_elem * w).mean()

    if not model.training or rdrop_alpha <= 0.0:
        return loss_a, logits_a

    logits_b = forward_logits().float()
    loss_b_elem = F.binary_cross_entropy_with_logits(logits_b, targets, reduction='none').mean(dim=-1)
    loss_b = (loss_b_elem * w).mean()
    kl_elem = 0.5 * ((logits_a.sigmoid() - logits_b.sigmoid()) * (logits_a - logits_b)).mean(dim=-1)
    kl = (kl_elem * w).mean()
    return 0.5 * (loss_a + loss_b) + rdrop_alpha * kl, logits_a


def _save_model_dir(model: nn.Module, tokenizer, model_dir: Path, cfg: dict):
    from safetensors.torch import save_model

    model_dir.mkdir(parents=True, exist_ok=True)
    if cfg['architecture'] == 'aspect_query':
        backbone_cfg = copy.deepcopy(model.backbone.config)
        backbone_cfg.kpw_exp_meta = {
            'architecture': 'aspect_query',
            'num_aspects': len(base.ASPECTS),
            'num_heads': cfg['num_heads'],
            'head_dropout': cfg['head_dropout'],
            'model_name': cfg['model_name'],
        }
        backbone_cfg.save_pretrained(model_dir)
        save_model(model, str(model_dir / 'model.safetensors'))
    else:
        model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)


def _load_model_dir(model_dir: Path, cfg: dict) -> tuple[nn.Module, object]:
    from safetensors.torch import load_model
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir)
    use_fast = 'phobert' not in cfg['model_name'].lower()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=use_fast)
    if cfg['architecture'] == 'aspect_query':
        backbone_cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        meta = getattr(backbone_cfg, 'kpw_exp_meta', None) or {}
        backbone = AutoModel.from_config(backbone_cfg)
        model = AspectQueryABSA(
            backbone,
            num_aspects=meta.get('num_aspects', len(base.ASPECTS)),
            num_heads=meta.get('num_heads', cfg['num_heads']),
            head_dropout=meta.get('head_dropout', cfg['head_dropout']),
        )
        missing, unexpected = load_model(model, str(model_dir / 'model.safetensors'), strict=False)
        if missing or unexpected:
            raise RuntimeError(f'Checkpoint aspect_query lệch key: missing={missing}, unexpected={unexpected}')
        return model, tokenizer
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    return model, tokenizer


def _build_training_model(cfg: dict, seed: int):
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(seed)
    use_fast = 'phobert' not in cfg['model_name'].lower()
    revision = cfg.get('revision') if cfg['model_name'] == PRESETS[cfg['preset']]['model_name'] else None
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], use_fast=use_fast, revision=revision)
    if cfg['architecture'] == 'aspect_query':
        backbone = AutoModel.from_pretrained(cfg['model_name'], revision=revision)
        if cfg.get('gradient_checkpointing'):
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model = AspectQueryABSA(backbone, num_aspects=len(base.ASPECTS),
                                num_heads=cfg['num_heads'], head_dropout=cfg['head_dropout'])
    else:
        options = {'num_labels': 3, 'problem_type': 'multi_label_classification',
                   'id2label': {0: 'nhac', 1: 'khen', 2: 'che'}, 'label2id': {'nhac': 0, 'khen': 1, 'che': 2}}
        model_cfg = AutoConfig.from_pretrained(cfg['model_name'], revision=revision, **options)
        model = AutoModelForSequenceClassification.from_pretrained(cfg['model_name'], config=model_cfg, revision=revision)
        if cfg.get('gradient_checkpointing'):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model, tokenizer


def fit_fold(train_df: pd.DataFrame, sample_weights: np.ndarray, folder: Path, cfg: dict, segmenter, seed: int) -> dict:
    """Huấn luyện 1 fold với Head+Tail, BucketedBatchSampler, LLRD, Cosine warmup, R-Drop và trung bình 2 epoch cuối."""
    from transformers import get_cosine_schedule_with_warmup

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    done_path = folder / 'fit_complete.json'
    if done_path.is_file() and (folder / 'model' / 'model.safetensors').is_file():
        return json.loads(done_path.read_text())

    if not torch.cuda.is_available() and not cfg.get('allow_cpu'):
        raise RuntimeError('Cần GPU CUDA để huấn luyện (hoặc bật allow_cpu=True cho smoke test).')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda') and bool(cfg.get('fp16', True))

    model, tokenizer = _build_training_model(cfg, seed)
    model.to(device)
    segmented_texts = segmenter(train_df['clean'].tolist())

    if cfg['architecture'] == 'aspect_query':
        encoded, tok_stats = encode_reviews_head_tail(
            segmented_texts, tokenizer, cfg['max_length'], head_ratio=cfg['head_ratio'])
        labels = train_df[base.LABELS].to_numpy(dtype=np.float32)
        weights = sample_weights.astype(np.float32)
    else:
        aspect_texts = segmenter(rdrop.ASPECT_TEXTS)
        reviews_rep = [r for r in segmented_texts for _ in aspect_texts]
        aspects_rep = aspect_texts * len(segmented_texts)
        encoded, tok_stats = encode_pairs_head_tail(
            reviews_rep, aspects_rep, tokenizer, cfg['max_length'], head_ratio=cfg['head_ratio'])
        labels = train_df[base.LABELS].to_numpy(dtype=np.float32).reshape(-1, 3)
        weights = np.repeat(sample_weights.astype(np.float32), len(aspect_texts))

    dataset = _EncodedDataset(encoded, labels=labels, sample_weights=weights)
    lengths = [len(x['input_ids']) for x in encoded]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    sampler = BucketedBatchSampler(lengths, cfg['batch_size'], seed=seed)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=_build_collate(pad_id))

    param_groups = build_llrd_optimizer_params(
        model, cfg['backbone_lr'], cfg['head_lr'], cfg['weight_decay'], cfg['llrd_decay'])
    optimizer = torch.optim.AdamW(param_groups)
    accum = cfg['gradient_accumulation_steps']
    epochs = int(cfg['epochs'])
    optim_steps_per_epoch = math.ceil(len(loader) / accum)
    total_optim_steps = epochs * optim_steps_per_epoch
    warmup_steps = max(1, int(round(total_optim_steps * cfg['warmup_ratio'])))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                num_training_steps=total_optim_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    prev_state = None
    history = []
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    print(f'Train bắt đầu: {len(dataset)} mẫu | {epochs} epoch | {total_optim_steps} bước optimizer | {tok_stats}',
          flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        sampler.set_epoch(epoch - 1)
        running_loss = 0.0
        window_size = min(accum, len(loader))
        accum_count = 0

        for step_idx, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss, _ = compute_weighted_rdrop_loss(
                    model, batch, cfg['rdrop_alpha'], label_smoothing=cfg['label_smoothing'])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Loss không hữu hạn ở epoch {epoch}, step {step_idx}.')

            running_loss += float(loss.detach().cpu())
            scaler.scale(loss / window_size).backward()
            accum_count += 1

            is_boundary = (accum_count == window_size) or (step_idx + 1 == len(loader))
            if is_boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                avg_loss = running_loss / accum_count
                running_loss = 0.0
                accum_count = 0
                remaining = len(loader) - (step_idx + 1)
                window_size = min(accum, remaining) if remaining > 0 else accum

                if global_step == 1 or global_step % cfg['log_steps'] == 0 or global_step == total_optim_steps:
                    elapsed = int(time.perf_counter() - started)
                    entry = {
                        'step': global_step,
                        'epoch': round(epoch - 1 + (step_idx + 1) / len(loader), 4),
                        'loss': round(avg_loss, 5),
                        'lr': float(scheduler.get_last_lr()[0]),
                        'elapsed_s': elapsed,
                    }
                    history.append(entry)
                    print(f"step {global_step}/{total_optim_steps} | epoch {entry['epoch']:.3f} | "
                          f"loss {avg_loss:.5f} | {elapsed}s", flush=True)

        if cfg.get('average_last_two') and epochs >= 2 and epoch == epochs - 1:
            prev_state = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    if prev_state is not None:
        print(f'Đang lấy trung bình trọng số epoch {epochs - 1} và {epochs}.', flush=True)
        averaged = {
            k: ((v.detach().cpu().float() + prev_state[k]) * 0.5).to(dtype=v.dtype)
            for k, v in model.state_dict().items()
        }
        model.load_state_dict(averaged, strict=True)
        del prev_state, averaged

    _save_model_dir(model, tokenizer, folder / 'model', cfg)
    peak_vram = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == 'cuda' else 0.0
    result = {
        'training_seconds': time.perf_counter() - started,
        'epochs': epochs,
        'averaged_epochs': [epochs - 1, epochs] if (cfg.get('average_last_two') and epochs >= 2) else [epochs],
        'peak_gpu_memory_gib': peak_vram,
        'tokenizer_stats': tok_stats,
        'n_train_rows': len(train_df),
        'n_dataset_items': len(dataset),
    }
    base.dump_json(folder / 'history.json', history)
    base.dump_json(done_path, result)
    del model, optimizer, scheduler, scaler, loader, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def predict_fold(model_dir: Path, texts: list[str], cfg: dict, segmenter) -> np.ndarray:
    """Suy luận xác suất (N, 21) với gom độ dài batch và khôi phục đúng thứ tự gốc."""
    texts = list(texts)
    if not texts:
        return np.empty((0, len(base.LABELS)), dtype=np.float32)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda') and bool(cfg.get('fp16', True))
    model, tokenizer = _load_model_dir(model_dir, cfg)
    model.to(device).eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    segmented = segmenter(texts)
    if cfg['architecture'] == 'aspect_query':
        encoded, _ = encode_reviews_head_tail(
            segmented, tokenizer, cfg['max_length'], head_ratio=cfg['head_ratio'])
    else:
        aspect_texts = segmenter(rdrop.ASPECT_TEXTS)
        encoded, _ = encode_pairs_head_tail(
            [r for r in segmented for _ in aspect_texts],
            aspect_texts * len(segmented),
            tokenizer, cfg['max_length'], head_ratio=cfg['head_ratio'],
        )

    order = np.argsort([len(row['input_ids']) for row in encoded], kind='mergesort')
    inverse = np.argsort(order)
    sorted_rows = [encoded[i] for i in order]
    collate = _build_collate(pad_id)
    batch_size = cfg['eval_batch_size']
    chunks = []

    try:
        with torch.inference_mode():
            for start in range(0, len(sorted_rows), batch_size):
                batch = collate(sorted_rows[start:start + batch_size])
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(**batch)
                logits = out.logits if hasattr(out, 'logits') else out
                chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
        sorted_probs = np.concatenate(chunks, axis=0)
        restored = sorted_probs[inverse]
        probs = restored if cfg['architecture'] == 'aspect_query' else rdrop.unpack_pairs(restored, len(texts))
        return advanced.check_probabilities(probs.astype(np.float32), len(texts))
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _has_vietnamese_diacritic(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def compute_slice_diagnostics(frame: pd.DataFrame, probabilities: np.ndarray,
                              threshold: float | np.ndarray = 0.5) -> dict:
    """Chẩn đoán điểm theo độ dài review, không dấu, mixed polarity và 14 nhãn."""
    truth = frame[base.LABELS].to_numpy(dtype=bool)
    pred = base.binary_predictions(probabilities, threshold)
    texts = frame['clean'].tolist() if 'clean' in frame.columns else frame['text'].map(base.normalize).tolist()
    word_counts = np.array([len(t.split()) for t in texts], dtype=int)
    accented = np.array([_has_vietnamese_diacritic(t) for t in texts], dtype=bool)

    def micro_f1(mask: np.ndarray) -> dict:
        if not mask.any():
            return {'n': 0, 'micro_f1': None}
        y_t = truth[mask][:, advanced.POLARITY]
        y_p = pred[mask][:, advanced.POLARITY]
        tp = int((y_t & y_p).sum())
        fp = int((~y_t & y_p).sum())
        fn = int((y_t & ~y_p).sum())
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
        return {'n': int(mask.sum()), 'micro_f1': float(f1), 'tp': tp, 'fp': fp, 'fn': fn}

    label_table = []
    for col in advanced.POLARITY:
        yt, yp = truth[:, col], pred[:, col]
        tp, fp, fn = int((yt & yp).sum()), int((~yt & yp).sum()), int((yt & ~yp).sum())
        denom = 2 * tp + fp + fn
        label_table.append({
            'nhan': base.LABELS[col],
            'TP': tp,
            'bo_sot': fn,
            'bao_nham': fp,
            'F1': (2.0 * tp / denom) if denom else 0.0,
        })

    mixed_rows = []
    for i, aspect in enumerate(base.ASPECTS):
        khen_col, che_col = 3 * i + 1, 3 * i + 2
        both = truth[:, khen_col] & truth[:, che_col]
        caught = int((both & pred[:, khen_col] & pred[:, che_col]).sum())
        mixed_rows.append({'khia_canh': aspect, 'n_mixed': int(both.sum()), 'caught_both': caught})

    weakest = sorted(label_table, key=lambda r: r['F1'])[:6]
    return {
        'ABSA_F1': float(base.main_f1(truth, pred)),
        'slices': {
            'len_le_80w': micro_f1(word_counts <= 80),
            'len_81_160w': micro_f1((word_counts > 80) & (word_counts <= 160)),
            'len_gt_160w': micro_f1(word_counts > 160),
            'accented': micro_f1(accented),
            'no_accent': micro_f1(~accented),
        },
        'weakest_6_labels': weakest,
        'all_14_labels': label_table,
        'mixed_polarity': mixed_rows,
    }


def evaluate_oof_calibration_and_blend(dev_eval_df: pd.DataFrame, oof_new: np.ndarray,
                                       holdout_df: pd.DataFrame, holdout_new: np.ndarray,
                                       baseline_oof: np.ndarray | None = None,
                                       baseline_holdout: np.ndarray | None = None) -> dict:
    """Chỉnh ngưỡng và trọng số trộn CHỈ trên OOF/Val rồi kiểm chứng một lần trên Holdout."""
    truth_oof = dev_eval_df[base.LABELS].to_numpy(dtype=bool)
    truth_hold = holdout_df[base.LABELS].to_numpy(dtype=bool)
    report = {
        'new_oof_f1_05': float(base.main_f1(truth_oof, base.binary_predictions(oof_new, 0.5))),
        'new_holdout_f1_05': float(base.main_f1(truth_hold, base.binary_predictions(holdout_new, 0.5))),
    }

    thresholds, _ = advanced.calibrate(truth_oof, oof_new)
    report['new_oof_tuned_threshold_f1_on_oof'] = float(
        base.main_f1(truth_oof, base.binary_predictions(oof_new, thresholds)))
    report['new_oof_tuned_threshold_f1_on_holdout'] = float(
        base.main_f1(truth_hold, base.binary_predictions(holdout_new, thresholds)))
    report['oof_thresholds'] = thresholds.tolist()

    if baseline_oof is not None and baseline_holdout is not None:
        if len(baseline_oof) != len(truth_oof) or len(baseline_holdout) != len(truth_hold):
            raise ValueError('Kích thước baseline OOF/Holdout không khớp dữ liệu đánh giá.')
        base_oof_f1 = float(base.main_f1(truth_oof, base.binary_predictions(baseline_oof, 0.5)))
        base_hold_f1 = float(base.main_f1(truth_hold, base.binary_predictions(baseline_holdout, 0.5)))

        best_w, best_oof_blend_f1 = 0.5, -1.0
        for w in np.linspace(0.0, 1.0, 21):
            blended_oof = w * oof_new + (1.0 - w) * baseline_oof
            score = float(base.main_f1(truth_oof, base.binary_predictions(blended_oof, 0.5)))
            if score > best_oof_blend_f1:
                best_oof_blend_f1 = score
                best_w = float(w)

        blend_50_oof = 0.5 * oof_new + 0.5 * baseline_oof
        blend_50_hold = 0.5 * holdout_new + 0.5 * baseline_holdout
        blend_best_oof = best_w * oof_new + (1.0 - best_w) * baseline_oof
        blend_best_hold = best_w * holdout_new + (1.0 - best_w) * baseline_holdout
        blend_thresh, _ = advanced.calibrate(truth_oof, blend_best_oof)

        report['baseline_comparison'] = {
            'baseline_oof_f1': base_oof_f1,
            'baseline_holdout_f1': base_hold_f1,
            'delta_new_vs_base_oof': report['new_oof_f1_05'] - base_oof_f1,
            'delta_new_vs_base_holdout': report['new_holdout_f1_05'] - base_hold_f1,
            'blend_50_50_oof_f1': float(base.main_f1(truth_oof, base.binary_predictions(blend_50_oof, 0.5))),
            'blend_50_50_holdout_f1': float(base.main_f1(truth_hold, base.binary_predictions(blend_50_hold, 0.5))),
            'oof_best_weight_new': best_w,
            'blend_best_oof_f1_05': best_oof_blend_f1,
            'blend_best_holdout_f1_05': float(base.main_f1(truth_hold, base.binary_predictions(blend_best_hold, 0.5))),
            'blend_best_holdout_oof_tuned_f1': float(
                base.main_f1(truth_hold, base.binary_predictions(blend_best_hold, blend_thresh))),
        }
    return report


def load_baseline(inputs: dict, oof_ids: list[str], holdout_ids: list[str]):
    oof_path, holdout_path = inputs.get('phobert_fold1_npy'), inputs.get('base_v2_holdout_npy')
    if not oof_path or not holdout_path:
        return None, None
    split_path, holdout_ids_path = inputs.get('split_json'), inputs.get('baseline_holdout_ids')
    if not split_path or not holdout_ids_path:
        print('Bỏ đối chiếu PhoBERT vì thiếu file ID đi kèm xác suất.', flush=True)
        return None, None
    if (json.loads(Path(split_path).read_text())['oof_ids'] != oof_ids
            or json.loads(Path(holdout_ids_path).read_text()) != holdout_ids):
        raise ValueError('Thứ tự ID dự đoán PhoBERT khác fold hoặc holdout đang chấm.')
    return (advanced.check_probabilities(np.load(oof_path, allow_pickle=False), len(oof_ids)),
            advanced.check_probabilities(np.load(holdout_path, allow_pickle=False), len(holdout_ids)))


def run_experiment(cfg: dict, inputs: dict, dev: pd.DataFrame, holdout: pd.DataFrame,
                   splits: list[dict], scorer_path: Path, extra_df: pd.DataFrame | None,
                   output_dir: Path) -> dict:
    """Chạy huấn luyện các fold được chọn, chấm OOF & Holdout bằng score_absa.py và đóng gói báo cáo."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    advanced.lock_json(output_dir / 'experiment_config.json', {'config': cfg, 'runtime': collect_runtime_info()})
    advanced.lock_json(output_dir / 'evaluation_inputs.json', {
        'dev': advanced.signature(dev), 'holdout': advanced.signature(holdout),
        'extra': advanced.signature(extra_df) if extra_df is not None and cfg['use_data500'] else None,
        'code': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                 for name in BUNDLE_MODULES},
    })
    baseline_oof, baseline_hold = (load_baseline(inputs, splits[0]['oof_ids'], holdout['id'].tolist())
                                   if cfg['folds'] == [0] else (None, None))

    segmenter = make_text_segmenter(cfg, inputs)
    scorer = base.load_scorer(scorer_path)
    dev_indexed = dev.set_index('id', drop=False)

    fold_reports = []
    oof_rows_indices = []
    oof_probs_list = []
    holdout_fold_probs = []
    id_to_pos = {rid: idx for idx, rid in enumerate(dev['id'])}

    for fold in cfg['folds']:
        split = splits[fold]
        fold_dir = output_dir / f'fold_{fold}'
        fold_dir.mkdir(parents=True, exist_ok=True)
        advanced.lock_json(fold_dir / 'split.json', split)

        official_train = dev_indexed.loc[split['train_ids']].reset_index(drop=True)
        val_df = dev_indexed.loc[split['oof_ids']].reset_index(drop=True)
        train_df, sample_weights = prepare_fold_train_data(official_train, extra_df, cfg, audit_dir=fold_dir)

        print(f"\n=== Preset {cfg['preset']} | Fold {fold + 1} | train={len(train_df)} | val={len(val_df)} ===",
              flush=True)
        fit_info = fit_fold(train_df, sample_weights, fold_dir, cfg, segmenter, seed=cfg['seed'] + fold)

        oof_path = fold_dir / 'oof.npy'
        if oof_path.is_file():
            val_probs = advanced.check_probabilities(np.load(oof_path, allow_pickle=False), len(val_df))
        else:
            val_probs = predict_fold(fold_dir / 'model', val_df['clean'].tolist(), cfg, segmenter)
            advanced.save_array(oof_path, val_probs)

        hold_path = fold_dir / 'holdout.npy'
        if hold_path.is_file():
            h_probs = advanced.check_probabilities(np.load(hold_path, allow_pickle=False), len(holdout))
        else:
            h_probs = predict_fold(fold_dir / 'model', holdout['clean'].tolist(), cfg, segmenter)
            advanced.save_array(hold_path, h_probs)

        val_pred = base.binary_predictions(val_probs, 0.5)
        sub_val = pd.DataFrame(val_pred, columns=base.LABELS)
        sub_val.insert(0, 'id', val_df['id'].to_numpy())
        val_scored = scorer.report(val_df[['id', *base.LABELS]].reset_index(drop=True), sub_val, n_boot=500)

        h_pred = base.binary_predictions(h_probs, 0.5)
        sub_h = pd.DataFrame(h_pred, columns=base.LABELS)
        sub_h.insert(0, 'id', holdout['id'].to_numpy())
        h_scored = scorer.report(holdout[['id', *base.LABELS]].reset_index(drop=True), sub_h, n_boot=500)

        fold_summary = {
            'fold': fold,
            'val_ABSA_F1': float(val_scored['ABSA_F1']),
            'holdout_ABSA_F1': float(h_scored['ABSA_F1']),
            'fit': fit_info,
        }
        base.dump_json(fold_dir / 'fold_report.json', fold_summary)
        fold_reports.append(fold_summary)
        oof_rows_indices.extend(id_to_pos[rid] for rid in split['oof_ids'])
        oof_probs_list.append(val_probs)
        holdout_fold_probs.append(h_probs)
        print(f"Fold {fold + 1}: val ABSA_F1={fold_summary['val_ABSA_F1']:.6f} | "
              f"holdout ABSA_F1={fold_summary['holdout_ABSA_F1']:.6f}", flush=True)

    eval_dev_df = dev.iloc[oof_rows_indices].reset_index(drop=True)
    eval_oof_probs = np.concatenate(oof_probs_list, axis=0)
    ens_holdout_probs = np.mean(np.stack(holdout_fold_probs, axis=0), axis=0)
    advanced.save_array(output_dir / 'oof_evaluated.npy', eval_oof_probs)
    advanced.save_array(output_dir / 'holdout_ensemble.npy', ens_holdout_probs)
    base.dump_json(output_dir / 'oof_evaluated_ids.json', eval_dev_df['id'].tolist())
    base.dump_json(output_dir / 'holdout_ids.json', holdout['id'].tolist())

    calibration_report = evaluate_oof_calibration_and_blend(
        eval_dev_df, eval_oof_probs, holdout, ens_holdout_probs,
        baseline_oof=baseline_oof, baseline_holdout=baseline_hold,
    )
    holdout_diag = compute_slice_diagnostics(holdout, ens_holdout_probs, 0.5)
    hold_pred = base.binary_predictions(ens_holdout_probs, 0.5)
    sub_ens = pd.DataFrame(hold_pred, columns=base.LABELS)
    sub_ens.insert(0, 'id', holdout['id'].to_numpy())
    official_holdout_report = scorer.report(holdout[['id', *base.LABELS]].reset_index(drop=True), sub_ens, n_boot=500)

    pd.DataFrame(holdout_diag['all_14_labels']).to_csv(
        output_dir / 'so_sanh_14_nhan_holdout.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(holdout_diag['mixed_polarity']).to_csv(
        output_dir / 'mixed_polarity_holdout.csv', index=False, encoding='utf-8-sig')

    summary = {
        'preset': cfg['preset'],
        'folds_run': cfg['folds'],
        'fold_reports': fold_reports,
        'calibration_and_blend': calibration_report,
        'holdout_official': official_holdout_report,
        'holdout_diagnostics': holdout_diag,
    }
    base.dump_json(output_dir / 'ket_qua_exp.json', summary)

    bundle_path = output_dir / 'bao_cao_exp.zip'
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for fname in ('experiment_config.json', 'evaluation_inputs.json', 'ket_qua_exp.json', 'oof_evaluated.npy', 'holdout_ensemble.npy',
                      'oof_evaluated_ids.json', 'holdout_ids.json', 'so_sanh_14_nhan_holdout.csv',
                      'mixed_polarity_holdout.csv'):
            fpath = output_dir / fname
            if fpath.is_file():
                bundle.write(fpath, fname)
        for fold in cfg['folds']:
            for fname in ('fold_report.json', 'history.json', 'train_label_changes.json', 'oof.npy', 'holdout.npy'):
                fpath = output_dir / f'fold_{fold}' / fname
                if fpath.is_file():
                    bundle.write(fpath, f'fold_{fold}/{fname}')

    return summary


def build_code_bundle(root: Path) -> str:
    """Nén 5 module lõi thành chuỗi base64 deterministic để nhúng vào notebook Kaggle."""
    root = Path(root)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in BUNDLE_MODULES:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, (root / name).read_bytes())
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def make_kaggle_notebook(root: Path, destination: Path | None = None) -> Path:
    """Tạo notebook Kaggle thử nghiệm đồng bộ 100% với bộ module Python hiện tại."""
    root = Path(root).resolve()
    target = Path(destination) if destination else (root / 'submission_kaggle_exp_v1.ipynb')
    bundle_b64 = build_code_bundle(root)
    manifest = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in BUNDLE_MODULES}

    cells = [
        {
            'cell_type': 'markdown',
            'id': 'intro',
            'metadata': {},
            'source': [
                '# Thử nghiệm ABSA với truy vấn khía cạnh\n',
                '\n',
                'So sánh một backbone với mốc PhoBERT trên cùng split.\n',
                '1. **Kiến trúc mới `AspectQueryABSA`** (mặc định `BAAI/bge-m3` / `XLM-R-large` / `ViSoBERT`, **512 token**):\n',
                '   - 7 truy vấn khía cạnh đọc ngữ cảnh theo token + Self-Attention liên khía cạnh + Multi-Sample Dropout.\n',
                '   - Đọc mỗi review một lần. Báo cáo riêng lỗi nhầm khía cạnh và review không dấu.\n',
                '2. **Head + Tail token truncation**: giữ cả đầu và cuối review khi vượt `max_length` (khắc phục điểm yếu review >160 từ).\n',
                '3. **Sửa đủ `TRAIN_PATCHES` + kiểm soát `Data500 Clean v2`**: mặc định tắt hoặc giảm trọng số `data500_weight=0.5`, tránh làm lệch phân phối nhãn gốc.\n',
                '4. **Layer-wise LR Decay + Cosine + R-Drop + trung bình 2 epoch cuối**.\n',
                '5. Chọn ngưỡng trên OOF/validation. Báo cáo điểm holdout ở ngưỡng 0.5 và ngưỡng đã chọn.\n',
                '\n',
                'Chạy dữ liệu đề trên máy có GPU hoặc môi trường giảng viên chấp thuận. Có thể dùng `python absa_kaggle_exp.py --run-local` từ thư mục KPW.\n',
            ],
        },
        {
            'cell_type': 'markdown',
            'id': 'setup-title',
            'metadata': {},
            'source': ['## 1. Giải nén module, kiểm tra thư viện & GPU\n'],
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'id': 'setup',
            'metadata': {},
            'outputs': [],
            'source': [
                'import base64\n',
                'import hashlib\n',
                'import importlib.util\n',
                'import io\n',
                'import json\n',
                'import os\n',
                'from pathlib import Path\n',
                'import shutil\n',
                'import subprocess\n',
                'import sys\n',
                'import tarfile\n',
                'import zipfile\n',
                '\n',
                "os.environ['CUDA_VISIBLE_DEVICES'] = '0'\n",
                "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                "os.environ['USE_TF'] = '0'\n",
                "os.environ['USE_FLAX'] = '0'\n",
                "os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'\n",
                '\n',
                f'CODE_SHA256 = {json.dumps(manifest, sort_keys=True)}\n',
                f'CODE_BUNDLE_B64 = {bundle_b64!r}\n',
                '\n',
                "local_ready = all((Path('.') / name).is_file() for name in CODE_SHA256)\n",
                'if local_ready:\n',
                "    CODE_DIR = Path('.').resolve()\n",
                'else:\n',
                "    CODE_DIR = Path('/kaggle/working/_kpw_code')\n",
                '    CODE_DIR.mkdir(parents=True, exist_ok=True)\n',
                '    with zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_BUNDLE_B64))) as zf:\n',
                '        for member in zf.infolist():\n',
                '            payload = zf.read(member.filename)\n',
                '            if hashlib.sha256(payload).hexdigest() != CODE_SHA256[member.filename]:\n',
                "                raise ValueError(f'Checksum lệch ở {member.filename}')\n",
                '            (CODE_DIR / member.filename).write_bytes(payload)\n',
                '\n',
                'if str(CODE_DIR) not in sys.path:\n',
                '    sys.path.insert(0, str(CODE_DIR))\n',
                '\n',
                "def _ensure_pkg(import_name, pip_spec, wheel_dir=None):\n",
                '    if importlib.util.find_spec(import_name) is not None:\n',
                '        return\n',
                '    cmd = [sys.executable, "-m", "pip", "install", "-q"]\n',
                '    if wheel_dir is not None and Path(wheel_dir).is_dir():\n',
                '        cmd.extend(["--no-index", "--find-links", str(wheel_dir)])\n',
                '    cmd.append(pip_spec)\n',
                '    subprocess.check_call(cmd)\n',
                '\n',
                "wheel_candidates = [p for p in Path('/kaggle/input').rglob('wheels') if p.is_dir()]\n",
                'wheel_dir = wheel_candidates[0] if wheel_candidates else None\n',
                "_ensure_pkg('iterstrat', 'iterative-stratification==0.1.9', wheel_dir)\n",
                "_ensure_pkg('sklearn', 'scikit-learn', wheel_dir)\n",
                "_ensure_pkg('safetensors', 'safetensors>=0.4', wheel_dir)\n",
                "_ensure_pkg('transformers', 'transformers>=4.46', wheel_dir)\n",
                '\n',
                'import torch\n',
                'if not torch.cuda.is_available():\n',
                "    raise RuntimeError('Cần GPU CUDA để chạy lượt huấn luyện.')\n",
                "print(f'PyTorch {torch.__version__} | {torch.cuda.get_device_name(0)} | VRAM {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB')\n",
                '\n',
                'import absa_kaggle_exp as exp\n',
            ],
        },
        {
            'cell_type': 'markdown',
            'id': 'config-title',
            'metadata': {},
            'source': [
                '## 2. Cấu hình thử nghiệm (chỉnh tại đây)\n',
                '\n',
                'Các preset có sẵn trong `exp.PRESETS`:\n',
                '- `bge_m3_joint_512`: preset mặc định, 512 token.\n',
                '- `visobert_joint_512`: ViSoBERT, 512 token.\n',
                '- `xlmr_large_joint_512`: XLM-RoBERTa Large 512 token.\n',
                '- `phobert_v2_joint_256`: PhoBERT-base-v2 + AspectQuery (cần dataset có `vncorenlp/` + Java).\n',
                '- `phobert_v2_pair_clean`: PhoBERT-base-v2 Pair CLS sửa sạch bug (không dùng PolarityEvidence, có Head+Tail + `TRAIN_PATCHES`, cần `vncorenlp/` + Java).\n',
            ],
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'id': 'config',
            'metadata': {},
            'outputs': [],
            'source': [
                "EXPERIMENT_PRESET = 'bge_m3_joint_512'\n",
                'FOLDS_TO_RUN = [0]            # [0] = Fold 1 (nhanh để thử nghiệm); [0, 1, 2] = full 3-fold CV\n',
                'USE_DATA500 = False           # False = chỉ dùng 2500 mẫu gốc sạch; True = gộp Data500 Clean v2\n',
                'DATA500_WEIGHT = 0.5          # trọng số loss cho Data500 khi USE_DATA500=True (0.3 - 0.5 tránh lệch nhãn)\n',
                'DATA500_DROP_NEUTRAL = False  # True = bỏ mẫu Data500 chỉ nhắc trung tính (nhac=1, khen=0, che=0)\n',
                'EPOCHS = None                 # None = theo preset (5 epoch), hoặc điền số nguyên\n',
                'MAX_LENGTH = None             # None = theo preset (512 hoặc 256)\n',
                'RDROP_ALPHA = None            # None = 1.0 (tắt R-Drop thì đặt 0.0)\n',
                'SEED = 42\n',
                "OUTPUT_DIR = Path('/kaggle/working/exp_out') if Path('/kaggle/working').exists() else Path('./ket_qua_kaggle_exp')\n",
                '\n',
                'cfg = exp.build_config(\n',
                '    EXPERIMENT_PRESET,\n',
                '    folds=FOLDS_TO_RUN,\n',
                '    use_data500=USE_DATA500,\n',
                '    data500_weight=DATA500_WEIGHT,\n',
                '    data500_drop_neutral=DATA500_DROP_NEUTRAL,\n',
                '    epochs=EPOCHS,\n',
                '    max_length=MAX_LENGTH,\n',
                '    rdrop_alpha=RDROP_ALPHA,\n',
                '    seed=SEED,\n',
                ')\n',
                'print(json.dumps(cfg, indent=2, ensure_ascii=False))\n',
            ],
        },
        {
            'cell_type': 'markdown',
            'id': 'data-title',
            'metadata': {},
            'source': ['## 3. Nạp dữ liệu chuẩn (tự khớp Split & Holdout, kiểm tra segmenter)\n'],
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'id': 'data',
            'metadata': {},
            'outputs': [],
            'source': [
                "inputs = exp.resolve_kaggle_inputs(['/kaggle/input', '.'])\n",
                "print('Đã tìm thấy input:', {k: (str(v) if v else None) for k, v in inputs.items()})\n",
                '\n',
                "if cfg['segmenter'] == 'vncorenlp':\n",
                "    _ensure_pkg('py_vncorenlp', 'py-vncorenlp==0.1.4', inputs.get('wheels_dir'))\n",
                "    _ensure_pkg('jnius', 'pyjnius==1.7.0', inputs.get('wheels_dir'))\n",
                "    if inputs.get('java_bin') is not None:\n",
                "        java_dir = Path('/kaggle/temp/exp_java')\n",
                '        java_dir.mkdir(parents=True, exist_ok=True)\n',
                "        with tarfile.open(inputs['java_bin'], mode='r:gz') as archive:\n",
                "            archive.extractall(java_dir, filter='data')\n",
                "        java_exe = next(java_dir.glob('*/bin/java'))\n",
                "        os.environ['JAVA_HOME'] = str(java_exe.parent.parent)\n",
                "        os.environ['PATH'] = str(java_exe.parent) + os.pathsep + os.environ['PATH']\n",
                "    elif shutil.which('java') is None:\n",
                "        raise RuntimeError('Preset PhoBERT/VnCoreNLP cần Java; hãy dùng bge_m3_joint_512 / visobert_joint_512 hoặc gắn java_runtime.bin.')\n",
                '\n',
                "dev, holdout, splits, scorer_path, extra_df = exp.load_dev_holdout_splits(\n",
                "    inputs, work_dir=OUTPUT_DIR, seed=cfg['seed'], folds_requested=cfg['folds'])\n",
                "print(f'Dev={len(dev)} | Holdout={len(holdout)} | Extra Data500={0 if extra_df is None else len(extra_df)}')\n",
            ],
        },
        {
            'cell_type': 'markdown',
            'id': 'train-title',
            'metadata': {},
            'source': ['## 4. Huấn luyện & Đánh giá chính thức (`score_absa.py`)\n'],
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'id': 'train',
            'metadata': {},
            'outputs': [],
            'source': [
                'summary = exp.run_experiment(\n',
                '    cfg=cfg,\n',
                '    inputs=inputs,\n',
                '    dev=dev,\n',
                '    holdout=holdout,\n',
                '    splits=splits,\n',
                '    scorer_path=scorer_path,\n',
                '    extra_df=extra_df,\n',
                '    output_dir=OUTPUT_DIR,\n',
                ')\n',
                'cal = summary["calibration_and_blend"]\n',
                'print("\\n=== TÓM TẮT KẾT QUẢ ===")\n',
                'print(f"OOF/Val ABSA_F1 @0.5         : {cal[\'new_oof_f1_05\']:.6f}")\n',
                'print(f"Holdout ABSA_F1 @0.5         : {cal[\'new_holdout_f1_05\']:.6f}")\n',
                'print(f"Holdout ABSA_F1 (OOF-tuned)  : {cal[\'new_oof_tuned_threshold_f1_on_holdout\']:.6f}")\n',
                'if "baseline_comparison" in cal:\n',
                '    print("Đối chiếu PhoBERT Baseline + Blend (chỉnh ngưỡng/weight chỉ trên OOF):")\n',
                '    print(json.dumps(cal["baseline_comparison"], indent=2, ensure_ascii=False))\n',
            ],
        },
        {
            'cell_type': 'markdown',
            'id': 'diagnose-title',
            'metadata': {},
            'source': ['## 5. Phân tích lỗi theo nhóm độ dài, không dấu, mixed-polarity và đóng gói kết quả\n'],
        },
        {
            'cell_type': 'code',
            'execution_count': None,
            'id': 'diagnose',
            'metadata': {},
            'outputs': [],
            'source': [
                'import pandas as pd\n',
                'diag = summary["holdout_diagnostics"]\n',
                'print("--- Hiệu năng theo nhóm review (Holdout 938) ---")\n',
                'print(pd.DataFrame.from_dict(diag["slices"], orient="index").to_string())\n',
                'print("\\n--- 6 nhãn yếu nhất ---")\n',
                'print(pd.DataFrame(diag["weakest_6_labels"]).to_string(index=False))\n',
                'print("\\n--- Recall mẫu vừa khen vừa chê ---")\n',
                'print(pd.DataFrame(diag["mixed_polarity"]).to_string(index=False))\n',
                'print(f"\\nĐã lưu toàn bộ báo cáo và xác suất tại: {OUTPUT_DIR / \'bao_cao_exp.zip\'}")\n',
            ],
        },
    ]

    notebook = {
        'cells': cells,
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3 (ipykernel)',
                'language': 'python',
                'name': 'python3',
            },
            'language_info': {'name': 'python', 'version': '3.11'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return target


def local_fold1_inputs(root: Path) -> tuple[dict, Path]:
    official = root / 'Data_ABSA_forStudent/Data'
    run = root / 'ket_qua_evidence_data500_clean_v2_v1/ket_qua_evidence_data500_clean_v2_v1'
    baseline = run / 'pair_phobert_v2_rdrop_evidence_data500_clean_v2_v1/fold_0'
    base_holdout = root / 'ket_qua_phobert_vit5_holdout_v1'
    inputs = resolve_kaggle_inputs([official, root / 'du_lieu_bo_sung_v2'])
    inputs.update(split_json=baseline / 'split.json', phobert_fold1_npy=baseline / 'oof.npy',
                  base_v2_holdout_npy=base_holdout / 'phobert_holdout.npy',
                  baseline_holdout_ids=base_holdout / 'holdout_ids.json')
    return inputs, run / 'data_manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--build-notebook', action='store_true', help='Sinh notebook đồng bộ với mã nguồn.')
    actions.add_argument('--check-local', action='store_true', help='Kiểm tra fold, holdout và mốc PhoBERT trên máy.')
    actions.add_argument('--run-local', action='store_true', help='Train một fold trên máy có GPU CUDA.')
    parser.add_argument('--preset', choices=PRESETS, default='bge_m3_joint_512')
    parser.add_argument('--use-data500', action='store_true')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.build_notebook:
        path = make_kaggle_notebook(root, args.out)
        print(f'Đã tạo notebook: {path}')
        return
    if args.run_local and not torch.cuda.is_available():
        parser.error('Máy chạy lệnh chưa có GPU CUDA.')
    inputs, reference_manifest = local_fold1_inputs(root)
    cfg = build_config(args.preset, use_data500=args.use_data500)
    with tempfile.TemporaryDirectory(prefix='kpw-split-') as work:
        dev, holdout, splits, scorer, extra = load_dev_holdout_splits(inputs, Path(work), seed=cfg['seed'])
    reference = json.loads(reference_manifest.read_text())
    if (len(dev) != 3750 or len(holdout) != 938 or advanced.signature(dev) != reference['dev_hash']
            or advanced.signature(holdout) != reference['holdout_hash']):
        raise ValueError('Dữ liệu đánh giá khác split đã khóa của baseline.')
    oof_ids = splits[0]['oof_ids']
    p_oof, p_holdout = load_baseline(inputs, oof_ids, holdout['id'].tolist())
    val = dev.set_index('id').loc[oof_ids, base.LABELS].to_numpy(dtype=bool)
    held = holdout[base.LABELS].to_numpy(dtype=bool)
    print(f'PhoBERT Base v2 | fold 1 {len(val)}: {base.main_f1(val, base.binary_predictions(p_oof)):.6f} | '
          f'holdout {len(held)}: {base.main_f1(held, base.binary_predictions(p_holdout)):.6f}', flush=True)
    if args.run_local:
        output = args.out or root / f'ket_qua_{args.preset}_fold1_v1'
        run_experiment(cfg, inputs, dev, holdout, splits, scorer, extra, output)


if __name__ == '__main__':
    main()
