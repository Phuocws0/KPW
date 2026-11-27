"""Fine-tune encoder ViT5 Large để chấm 21 nhãn ABSA."""

from pathlib import Path
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer, DataCollatorWithPadding, T5EncoderModel
from transformers import Trainer, TrainingArguments, set_seed
from transformers.modeling_outputs import SequenceClassifierOutput

import absa_advanced as advanced
import absa_pipeline as base
from absa_pair_evidence_data500 import compare_slice, read_train
from absa_pair_v2_rdrop import label_scores


MODEL = 'VietAI/vit5-large'
REVISION = 'b4c595ddd20d8e35bcde32588838dcb449e2d428'
CONFIG = dict(seed=42, max_length=384, epochs=4, batch_size=2,
              gradient_accumulation_steps=8, learning_rate=2e-5)
N_ASPECTS = len(base.ASPECTS)
N_LABELS = len(base.LABELS)


class AspectEvidence(nn.Module):
    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.keys = nn.Linear(hidden_size, 96, bias=False)
        self.queries = nn.Embedding(N_LABELS, 96)
        self.readout = nn.Linear(hidden_size, N_LABELS)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, mask):
        # Mỗi nhãn nhìn các token khác nhau; token pad/EOS không tham gia.
        scores = self.keys(hidden).float() @ self.queries.weight.float().T
        scores = scores.masked_fill(~mask[:, :, None], float('-inf'))
        weights = (scores * (self.queries.embedding_dim ** -.5)).softmax(dim=1)
        pooled = weights.transpose(1, 2).to(hidden.dtype) @ hidden
        mean = (hidden * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        fused = self.dropout(self.norm(pooled + mean[:, None]))
        return (fused * self.readout.weight).sum(dim=-1) + self.readout.bias


class ViT5AspectClassifier(T5EncoderModel):
    def __init__(self, config):
        super().__init__(config)
        self.evidence = AspectEvidence(config.d_model, config.dropout_rate)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, AspectEvidence):
            nn.init.normal_(module.queries.weight, std=.2)
            module.keys.reset_parameters()
            module.readout.reset_parameters()
            module.norm.reset_parameters()

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        encoded = super().forward(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        mask = attention_mask.bool() & input_ids.ne(self.config.eos_token_id)
        first = torch.arange(input_ids.shape[1], device=input_ids.device).eq(0)
        mask = mask | (~mask.any(dim=1, keepdim=True) & first)
        raw = self.evidence(encoded.last_hidden_state, mask).float().reshape(-1, N_ASPECTS, 3)
        mention, polarity = raw[..., :1], raw[..., 1:]
        # logit của P(nhắc) × P(khen/chê | nhắc). Khen và chê đều có thể bật.
        denominator = torch.logaddexp(torch.logaddexp(torch.zeros_like(mention), mention), polarity)
        logits = torch.cat((mention, mention + polarity - denominator), dim=-1).flatten(1)
        loss = None if labels is None else nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


class ReviewRows(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer, limit, labels=None):
        tokens = tokenizer(list(texts), add_special_tokens=False, return_attention_mask=False,
                           return_token_type_ids=False, verbose=False)['input_ids']
        self.lengths = np.array([len(row) + 1 for row in tokens])
        keep = limit - 1
        front = keep * 2 // 3
        self.ids = [row[:front] + row[-(keep - front):] + [tokenizer.eos_token_id]
                    if len(row) > keep else row + [tokenizer.eos_token_id] for row in tokens]
        self.labels = labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        row = {'input_ids': self.ids[index]}
        if self.labels is not None:
            row['labels'] = self.labels[index]
        return row


def collator(tokenizer):
    padding = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def collate(rows):
        batch = padding([{'input_ids': row['input_ids']} for row in rows])
        if 'labels' in rows[0]:
            batch['labels'] = torch.as_tensor(np.stack([row['labels'] for row in rows]), dtype=torch.float32)
        return batch

    return collate


def load_fold(data):
    split = json.loads((data / 'split.json').read_text())
    original = read_train(data / 'official_fold1.csv')
    train_ids, valid_ids = split['train_ids'], split['oof_ids']
    if (len(train_ids), len(valid_ids)) != (2500, 1250) or list(original.id) != train_ids + valid_ids:
        raise ValueError('Sai split fold 1 hoặc sai thứ tự review.')
    train = original.iloc[:len(train_ids)].reset_index(drop=True)
    valid = original.iloc[len(train_ids):].reset_index(drop=True)
    truth = valid[base.LABELS].to_numpy(dtype=np.float32)
    baselines = {name: advanced.check_probabilities(np.load(data / file, allow_pickle=False), len(valid))
                 for name, file in {'vit5_base': 'vit5_base.npy', 'phobert_base_v2': 'phobert_fold1.npy'}.items()}
    known = {'vit5_base': .8795512854777089, 'phobert_base_v2': .8918608524183185}
    for name, values in baselines.items():
        if not np.isclose(base.main_f1(truth, base.binary_predictions(values)), known[name], rtol=0, atol=1e-12):
            raise ValueError(f'Dự đoán đối chứng {name} không khớp validation.')
    return train, valid, baselines


def inference(model_dir, reviews, batch_size=8):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = ViT5AspectClassifier.from_pretrained(model_dir).to('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    dataset = ReviewRows(map(base.normalize, reviews), tokenizer, model.config.kpw_review_length)
    order = np.argsort(dataset.lengths, kind='stable')
    ordered = torch.utils.data.Subset(dataset, order.tolist())
    loader = torch.utils.data.DataLoader(ordered, batch_size=batch_size, collate_fn=collator(tokenizer))
    outputs = []
    with torch.inference_mode():
        for features in loader:
            logits = model(**{k: v.to(model.device) for k, v in features.items()}).logits
            outputs.append(logits.sigmoid().cpu().numpy())
    probabilities = np.empty((len(dataset), N_LABELS), dtype=np.float32)
    if outputs:
        probabilities[order] = np.concatenate(outputs)
    return probabilities


def write_validation_reports(data, report_dir, valid, baselines, probability):
    report_dir.mkdir(exist_ok=True)
    truth = valid[base.LABELS].to_numpy(dtype=np.float32)
    probability = advanced.check_probabilities(probability, len(valid))
    decoded = base.binary_predictions(probability)
    shutil.copy2(data / 'split.json', report_dir / 'split.json')
    advanced.save_array(report_dir / 'xac_suat_fold1.npy', probability)
    submitted = pd.DataFrame(decoded, columns=base.LABELS).assign(id=valid.id.to_numpy())
    report = base.load_scorer(data / 'score_absa.py').report(valid[['id', *base.LABELS]], submitted, n_boot=500)
    base.dump_json(report_dir / 'cham_theo_de.json', report)
    scores = {'vit5_large': report['ABSA_F1'], **{name: base.main_f1(truth, base.binary_predictions(arr))
                                                for name, arr in baselines.items()}}
    per_label = pd.DataFrame(label_scores(truth, probability)).set_index('nhan').add_suffix('_vit5_large')
    for name, arr in baselines.items():
        per_label = per_label.join(pd.DataFrame(label_scores(truth, arr)).set_index('nhan').add_suffix(f'_{name}'))
    per_label.to_csv(report_dir / 'so_sanh_14_nhan.csv', encoding='utf-8-sig')
    compare_slice(valid, baselines['vit5_base'], probability, [], report_dir)
    paired = []
    for aspect, j in zip(base.ASPECTS, range(0, N_LABELS, 3)):
        mixed = truth[:, j + 1:j + 3].all(axis=1)
        paired.append({'khia_canh': aspect, 'so_mau_vua_khen_vua_che': int(mixed.sum()),
            **{name: int((base.binary_predictions(arr)[:, j + 1:j + 3].all(axis=1) & mixed).sum())
               for name, arr in {'vit5_large': probability, **baselines}.items()}})
    pd.DataFrame(paired).to_csv(report_dir / 'bat_du_ca_khen_va_che.csv', index=False, encoding='utf-8-sig')
    return scores


def run_fold(data, out, checkpoint=None):
    data, out = Path(data), Path(out)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Cần một GPU CUDA hiển thị cho notebook.')
    train, valid, baselines = load_fold(data)
    cfg = CONFIG.copy()
    set_seed(cfg['seed'])
    truth = valid[base.LABELS].to_numpy(dtype=np.float32)
    source = str(checkpoint) if checkpoint else MODEL
    options = {'local_files_only': True} if checkpoint else {'revision': REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
    train_rows = ReviewRows(train.clean, tokenizer, cfg['max_length'], train[base.LABELS].to_numpy(dtype=np.float32))
    valid_rows = ReviewRows(valid.clean, tokenizer, cfg['max_length'], truth)
    print(f'{len(train)} review train · {len(valid)} validation · {torch.cuda.get_device_name(0)}', flush=True)
    print(f'Validation dài hơn 256 token: {(valid_rows.lengths > 256).sum()}; '
          f'dài hơn {cfg["max_length"]}: {(valid_rows.lengths > cfg["max_length"]).sum()}', flush=True)
    model = ViT5AspectClassifier.from_pretrained(source, **options)
    model.config.kpw_review_length = cfg['max_length']

    def metrics(prediction):
        logits = prediction.predictions
        if not np.isfinite(logits).all():
            raise RuntimeError('Logit validation không hữu hạn.')
        return {'ABSA_F1': base.main_f1(prediction.label_ids, base.binary_predictions((logits >= 0).astype(float)))}

    args = TrainingArguments(
        output_dir=str(out / 'trainer'), num_train_epochs=cfg['epochs'], learning_rate=cfg['learning_rate'],
        per_device_train_batch_size=cfg['batch_size'], per_device_eval_batch_size=8,
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        warmup_steps=base.training_warmup_steps(len(train_rows), cfg), weight_decay=.01,
        fp16=True, gradient_checkpointing=True, group_by_length=True, optim='adamw_torch',
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model='ABSA_F1', greater_is_better=True, label_names=['labels'],
        logging_steps=10, logging_first_step=True, disable_tqdm=True, report_to='none', seed=cfg['seed'],
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_rows, eval_dataset=valid_rows,
                      data_collator=collator(tokenizer), processing_class=tokenizer, compute_metrics=metrics)
    # Loss là trung bình trên cả 21 nhãn; Trainer tự chia theo gradient accumulation.
    trainer.model_accepts_loss_kwargs = False
    started = time.perf_counter()
    trainer.train()
    training_seconds = time.perf_counter() - started
    trainer.save_model(str(out / 'model'))
    tokenizer.save_pretrained(out / 'model')
    # Khi xuất theo ID, giữ thứ tự validation ban đầu.
    trainer.args.group_by_length = False
    pred = trainer.predict(valid_rows)
    if not np.array_equal(pred.label_ids, truth):
        raise RuntimeError('Thứ tự dự đoán không khớp nhãn validation.')
    probability = torch.from_numpy(pred.predictions).sigmoid().numpy()
    report_dir = out / 'bao_cao'
    report_dir.mkdir(exist_ok=True)
    base.dump_json(report_dir / 'history.json', trainer.state.log_history)
    scores = write_validation_reports(data, report_dir, valid, baselines, probability)
    summary = {'fold': 1, 'model': MODEL, 'revision': REVISION, 'scores': scores,
               'config': cfg, 'n_train': len(train), 'n_validation': len(valid),
               'extra_train_reviews': 0, 'training_seconds': training_seconds,
               'validation_tokens_over_256': int((valid_rows.lengths > 256).sum()),
               'validation_tokens_over_limit': int((valid_rows.lengths > cfg['max_length']).sum()),
               'checkpoint': Path(trainer.state.best_model_checkpoint).name,
               'peak_gpu_memory_gib': torch.cuda.max_memory_allocated() / 1024**3}
    base.dump_json(report_dir / 'ket_qua_fold1.json', summary)
    shutil.make_archive(str(out / 'bao_cao'), 'zip', report_dir)
    shutil.rmtree(out / 'trainer')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary
