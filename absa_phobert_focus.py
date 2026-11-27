"""PhoBERT Base v2 với trọng số loss cho các mẫu dễ bỏ sót."""

import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_callback import PrinterCallback

import absa_advanced as advanced
import absa_pair_evidence_data500 as evidence
import absa_pipeline as base
from absa_evidence_head import RobertaForPairEvidence
from absa_pair_v2_rdrop import average_models


def label_weights(frame):
    labels = frame[base.LABELS].to_numpy(dtype=bool)
    y = {label: labels[:, i] for i, label in enumerate(base.LABELS)}
    weights = np.ones(labels.shape, dtype=np.float32)

    def set_weight(label, mask, weight):
        weights[mask, base.LABELS.index(label)] = weight

    set_weight('vi_tri_che', y['vi_tri_che'], 1.25)
    set_weight('vi_tri_che', y['vi_tri_che'] & y['vi_tri_khen'], 1.75)
    for polarity in ('khen', 'che'):
        label = f'tien_nghi_{polarity}'
        set_weight(label, y[label], 1.25)
        set_weight(label, y['tien_nghi_khen'] & y['tien_nghi_che'], 1.50)
        # Review chỉ đánh giá phòng là mẫu giúp phân biệt với tiện nghi chung.
        set_weight(label, ~y['tien_nghi_nhac'] & y[f'phong_{polarity}'], 1.20)
    return weights


def weighted_rdrop(model, inputs, alpha):
    targets = inputs['labels'].float()
    weights = inputs['loss_weights'].float()
    features = {key: value for key, value in inputs.items() if key not in ('labels', 'loss_weights')}
    first = model(**features)
    a = first.logits.float()
    loss_a = F.binary_cross_entropy_with_logits(a, targets, weight=weights)
    if not model.training or alpha == 0:
        return loss_a, first
    b = model(**features).logits.float()
    loss_b = F.binary_cross_entropy_with_logits(b, targets, weight=weights)
    consistency = .5 * ((a.sigmoid() - b.sigmoid()) * (a - b)).mean()
    return .5 * (loss_a + loss_b) + alpha * consistency, first


def fit(train, directory, config, segmenter, *, model_class=RobertaForPairEvidence,
        head=evidence.HEAD, make_weights=label_weights, model_config=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Cần một GPU CUDA.')
    settings = evidence.run_settings(config)
    settings['source'][Path(__file__).name] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    model_source = Path(sys.modules[model_class.__module__].__file__)
    settings['source'][model_source.name] = hashlib.sha256(model_source.read_bytes()).hexdigest()
    settings['train_hash'] = advanced.signature(train)
    advanced.lock_json(directory / 'fit.json', settings)
    done = directory / 'fit_complete.json'
    if done.is_file() and (directory / 'model/model.safetensors').is_file():
        return json.loads(done.read_text())

    set_seed(config['seed'])
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'], revision=config['revision'], use_fast=False)
    pairs = evidence.encode_frame(train, tokenizer, segmenter, config)
    weights = (make_weights(train) if make_weights is not None
               else np.ones((len(train), len(base.LABELS)), dtype=np.float32))
    if make_weights is not None:
        print('Số mẫu được tăng trọng số theo nhãn:',
              {label: int(n) for label, n in zip(base.LABELS, (weights > 1).sum(axis=0)) if n}, flush=True)
    weights = weights.reshape(-1, 3)

    class WeightedRows(torch.utils.data.Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, index):
            return {**pairs[index], 'loss_weights': weights[index]}

    padding = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def collate(rows):
        keys = ('labels', 'loss_weights')
        batch = padding([{k: v for k, v in row.items() if k not in keys} for row in rows])
        for key in keys:
            batch[key] = torch.as_tensor(np.stack([row[key] for row in rows]), dtype=torch.float32)
        return batch

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, output = weighted_rdrop(model, inputs, config['rdrop_alpha'])
            return (loss, output) if return_outputs else loss

    snapshot = directory / 'epoch_3_model'
    started = time.perf_counter()

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            print(f'Train bắt đầu: {state.max_steps} bước, {config["epochs"]} epoch.', flush=True)

        def on_log(self, args, state, control, logs=None, **kwargs):
            loss = (logs or {}).get('loss')
            if loss is not None and not math.isfinite(loss):
                raise RuntimeError(f'Loss không hữu hạn tại bước {state.global_step}.')
            if loss is not None:
                elapsed = int(time.perf_counter() - started)
                print(f'step {state.global_step}/{state.max_steps} | epoch {state.epoch:.3f} | '
                      f'loss {loss:.5f} | {elapsed}s', flush=True)

        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            print(f'Xong epoch {state.epoch:.2f}, bước {state.global_step}.', flush=True)
            if abs(state.epoch - 3.) < 1e-6:
                model.save_pretrained(snapshot)

    checkpoints = directory / 'checkpoints'
    options = {'num_labels': 3, 'problem_type': 'multi_label_classification',
               'id2label': {0: 'nhac', 1: 'khen', 2: 'che'}, 'label2id': {'nhac': 0, 'khen': 1, 'che': 2}}
    if model_config is not None:
        backbone_config = AutoConfig.from_pretrained(config['model_name'], revision=config['revision'], **options)
        backbone_config.update(model_config(tokenizer))
        options = {'config': backbone_config}
    model = model_class.from_pretrained(config['model_name'], revision=config['revision'], **options)
    model.config.kpw_head = head
    args = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=config['epochs'], learning_rate=config['learning_rate'],
        warmup_steps=base.training_warmup_steps(len(pairs), config), weight_decay=.01, max_grad_norm=1.,
        per_device_train_batch_size=config['batch_size'], gradient_accumulation_steps=config['gradient_accumulation_steps'],
        save_strategy='epoch', save_total_limit=1, logging_strategy='steps', logging_steps=25,
        logging_first_step=True, logging_nan_inf_filter=False, disable_tqdm=True, report_to='none',
        fp16=True, bf16=False, optim='adamw_torch', seed=config['seed'], data_seed=config['seed'],
        full_determinism=True, dataloader_num_workers=0, label_names=['labels'], remove_unused_columns=False)
    trainer = WeightedTrainer(model=model, args=args, processing_class=tokenizer,
                              train_dataset=WeightedRows(), data_collator=collate, callbacks=[Progress()])
    trainer.model_accepts_loss_kwargs = False
    trainer.remove_callback(PrinterCallback)
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    if trainer.state.epoch < config['epochs'] - .01 or not (snapshot / 'model.safetensors').is_file():
        raise RuntimeError('Thiếu epoch 3 hoặc chưa hoàn thành epoch 4.')
    print('Đang lấy trung bình trọng số epoch 3 và 4.', flush=True)
    earlier = model_class.from_pretrained(snapshot)
    average_models(trainer.model, earlier)
    del earlier
    trainer.save_model(str(directory / 'model'))
    tokenizer.save_pretrained(directory / 'model')
    result = {'training_seconds': time.perf_counter() - started, 'epochs': trainer.state.epoch,
              'averaged_epochs': [3, 4], 'peak_gpu_memory_gib': torch.cuda.max_memory_allocated() / 1024**3,
              'effective_train_hash': settings['train_hash']}
    base.dump_json(directory / 'history.json', trainer.state.log_history)
    base.dump_json(done, result)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return result
