"""ViT5-base cho fold 1 ABSA. Thứ tự đầu ra theo bảy khía cạnh của đề."""

import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

import absa_advanced as advanced
import absa_pair_evidence_data500 as evidence
import absa_pair_v2_rdrop as rdrop
import absa_pipeline as base


MODEL = 'VietAI/vit5-base'
REVISION = '2209a38d735ede63e88f5aa52bcdc11a05a37b85'
PROMPT = 'phân tích đánh giá khách sạn: '
# Theo thứ tự: không nhắc, chỉ nhắc, khen, chê, cả khen lẫn chê.
STATES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
CONFIG = dict(seed=42, max_length=256, epochs=4, batch_size=4, accumulation=4, learning_rate=1e-4)


def state_tokens(tokenizer):
    codes = [tokenizer(str(i), add_special_tokens=False)['input_ids'] for i in range(len(STATES))]
    if any(len(code) != 1 for code in codes):
        raise ValueError('Tokenizer cần một token cho mỗi mã từ 0 đến 4.')
    tokens = [code[0] for code in codes]
    if len(set(tokens)) != len(STATES) or set(tokens) & set(tokenizer.all_special_ids):
        raise ValueError('Token mã trạng thái bị trùng hoặc là token đặc biệt.')
    return tokens


def encode_states(labels):
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.shape[1] != len(base.LABELS) or not np.isin(labels, (0, 1)).all():
        raise ValueError('Cần 21 nhãn nhị phân cho mỗi review.')
    match = (labels.reshape(-1, len(base.ASPECTS), 1, 3) == STATES).all(axis=-1)
    if not match.any(axis=-1).all():
        raise ValueError('Có khen hoặc chê nhưng thiếu nhắc.')
    return match.argmax(axis=-1)


class TrainRows:
    def __init__(self, frame, tokenizer):
        self.inputs = tokenizer(
            [PROMPT + review for review in frame['clean']], truncation=True,
            max_length=CONFIG['max_length'], return_token_type_ids=False,
        )
        tokens = np.asarray(state_tokens(tokenizer))
        states = tokens[encode_states(frame[base.LABELS].to_numpy())]
        self.targets = [codes.tolist() + [tokenizer.eos_token_id] for codes in states]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return {**{key: values[index] for key, values in self.inputs.items()}, 'labels': self.targets[index]}


def load_fold(data, out):
    data = Path(data)
    manifest = json.loads((data / 'kpw_vit5_inputs.json').read_text())
    for filename, expected in manifest['files'].items():
        if evidence.file_sha(data / filename) != expected:
            raise ValueError(f'Hash đầu vào không khớp: {filename}')
    split = json.loads((data / 'split.json').read_text())
    official = evidence.read_train(data / 'official_fold1.csv').set_index('id', drop=False)
    extra = evidence.read_train(data / 'du_lieu_them.csv')
    train_ids, valid_ids = split['train_ids'], split['oof_ids']
    if (len(train_ids), len(valid_ids), len(extra)) != (2500, 1250, 500):
        raise ValueError('Sai số lượng review fold 1.')
    if (list(official.id) != train_ids + valid_ids or list(extra.id) != split['extra_ids']
            or set(extra.id) & set(official.id) or set(extra.clean) & set(official.clean)):
        raise ValueError('Sai thứ tự split hoặc review bổ sung bị trùng dữ liệu gốc.')
    original = official.loc[train_ids].reset_index(drop=True)
    patched = rdrop.apply_training_patches(original, split['config'], out)
    train = pd.concat([patched, extra], ignore_index=True)
    valid = official.loc[valid_ids].reset_index(drop=True)
    if advanced.signature(train) != manifest['phobert_train_hash']:
        raise ValueError('Dữ liệu train khác bản PhoBERT Clean v2.')
    baseline = advanced.check_probabilities(
        np.load(data / 'phobert_fold1.npy', allow_pickle=False), len(valid))
    score = base.main_f1(valid[base.LABELS], base.binary_predictions(baseline))
    if not np.isclose(score, manifest['phobert_f1'], rtol=0, atol=1e-12):
        raise ValueError('Dự đoán đối chứng lệch split hoặc nhãn validation.')
    return train, valid, baseline


def predict(model, tokenizer, reviews, batch_size=16):
    import torch

    tokens = state_tokens(tokenizer)
    eos = tokenizer.eos_token_id
    aspects = len(base.ASPECTS)
    codes = {token: state for state, token in enumerate(tokens)}
    device = next(model.parameters()).device
    model.eval()

    def allowed_tokens(_, prefix):
        return tokens if len(prefix) <= aspects else [eos]

    batches = []
    with torch.inference_mode():
        for start in range(0, len(reviews), batch_size):
            batch = tokenizer([PROMPT + review for review in reviews[start:start + batch_size]],
                              padding=True, truncation=True, max_length=CONFIG['max_length'],
                              return_token_type_ids=False, return_tensors='pt').to(device)
            sequences = model.generate(**batch, max_new_tokens=aspects + 1, num_beams=1, do_sample=False,
                                       eos_token_id=eos, use_cache=True, prefix_allowed_tokens_fn=allowed_tokens)
            rows = sequences.cpu().tolist()
            if any(len(row) != aspects + 2 or row[-1] != eos for row in rows):
                raise ValueError('ViT5 chưa sinh đúng bảy trạng thái và EOS.')
            states = [[codes[token] for token in row[1:-1]] for row in rows]
            batches.append(STATES[states].reshape(len(rows), len(base.LABELS)))
    return np.concatenate(batches)


def run_fold(data, out):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq
    from transformers import Trainer, TrainingArguments, set_seed

    data, out = Path(data), Path(out)
    if not torch.cuda.is_available():
        raise RuntimeError('Bật GPU cho Kaggle Notebook trước khi chạy.')
    out.mkdir(parents=True, exist_ok=True)
    train, valid, baseline = load_fold(data, out)
    print(f'{len(train)} review train · {len(valid)} validation · {torch.cuda.get_device_name(0)}', flush=True)
    set_seed(CONFIG['seed'])
    model_dir = data / 'vit5-base'
    if not (model_dir / 'pytorch_model.bin').is_file():
        raise FileNotFoundError(f'Thiếu trọng số ViT5 đã ghim revision: {model_dir}')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    dataset = TrainRows(train, tokenizer)
    args = TrainingArguments(
        output_dir=str(out / 'trainer'), num_train_epochs=CONFIG['epochs'],
        per_device_train_batch_size=CONFIG['batch_size'],
        gradient_accumulation_steps=CONFIG['accumulation'], learning_rate=CONFIG['learning_rate'],
        warmup_steps=base.training_warmup_steps(len(dataset), {
            **CONFIG, 'gradient_accumulation_steps': CONFIG['accumulation']}),
        gradient_checkpointing=True, max_grad_norm=1., optim='adamw_torch',
        save_strategy='no', logging_steps=20, report_to='none', seed=CONFIG['seed'],
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8))
    started = time.perf_counter()
    trainer.train()
    training_seconds = time.perf_counter() - started
    trainer.save_model(str(out / 'model'))
    tokenizer.save_pretrained(out / 'model')
    predicted = predict(model, tokenizer, valid.clean.tolist())
    truth = valid[base.LABELS].to_numpy()
    baseline_f1 = base.main_f1(truth, base.binary_predictions(baseline))
    vit5_f1 = base.main_f1(truth, predicted)
    report = {'fold': 1, 'n_train': len(train), 'n_validation': len(valid),
              'phobert_f1': baseline_f1, 'vit5_f1': vit5_f1, 'delta': vit5_f1 - baseline_f1,
              'model': MODEL, 'revision': REVISION, 'config': CONFIG, 'training_seconds': training_seconds}
    reports = out / 'bao_cao'
    reports.mkdir(exist_ok=True)
    base.dump_json(reports / 'ket_qua_fold1.json', report)
    base.dump_json(reports / 'history.json', trainer.state.log_history)
    advanced.save_array(reports / 'du_doan_fold1.npy', predicted)
    shutil.copy2(data / 'split.json', reports / 'split.json')
    shutil.copy2(out / 'train_label_changes.json', reports / 'train_label_changes.json')
    evidence.compare_slice(valid, baseline, predicted, [], reports)
    shutil.make_archive(str(out / 'bao_cao'), 'zip', reports)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
