"""Chấm Base v2 và ViT5 Base trên holdout với trọng số đã khóa."""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import absa_pipeline as base
from absa_advanced import Segmenter, check_probabilities, save_array, signature
from absa_pair_evidence_data500 import predict, read_train
from absa_pair_v2_rdrop import label_scores


STATES = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=np.float32)


def vit5_probabilities(path, reviews):
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True).to('cuda').eval()
    codes = [tokenizer(str(i), add_special_tokens=False)['input_ids'] for i in range(len(STATES))]
    if any(len(row) != 1 for row in codes) or len({row[0] for row in codes}) != len(STATES):
        raise ValueError('Tokenizer ViT5 dùng mã trạng thái khác.')
    tokens = [row[0] for row in codes]
    positions = torch.tensor(tokens, device=model.device)
    n_aspects = len(base.ASPECTS)
    eos = tokenizer.eos_token_id

    def allowed(_, prefix):
        return tokens if len(prefix) <= n_aspects else [eos]

    chunks = []
    with torch.inference_mode():
        for start in range(0, len(reviews), 16):
            batch = tokenizer(['phân tích đánh giá khách sạn: ' + text for text in reviews[start:start + 16]],
                              padding=True, truncation=True, max_length=256,
                              return_token_type_ids=False, return_tensors='pt').to(model.device)
            result = model.generate(**batch, max_new_tokens=n_aspects + 1, num_beams=1, do_sample=False,
                                    use_cache=True, eos_token_id=eos, prefix_allowed_tokens_fn=allowed,
                                    output_scores=True, return_dict_in_generate=True)
            if len(result.scores) != n_aspects + 1 or not result.sequences[:, -1].eq(eos).all():
                raise ValueError('ViT5 chưa sinh đủ bảy trạng thái và EOS.')
            state = torch.stack([s.float().index_select(-1, positions).softmax(dim=-1)
                                 for s in result.scores[:n_aspects]], dim=1).cpu().numpy()
            chunks.append((state @ STATES).reshape(len(state), -1))
    return check_probabilities(np.concatenate(chunks).clip(0, 1), len(reviews))


def run(assets, inputs, vit5, output):
    asset, data, out = Path(assets), Path(inputs), Path(output)
    frame = read_train(data / 'holdout.csv')
    manifest = json.loads((data / 'holdout_inputs.json').read_text())
    if len(frame) != 938 or signature(frame) != manifest['holdout_hash']:
        raise ValueError('Holdout không khớp tập đã tách.')
    texts = frame.clean.tolist()
    truth = frame[base.LABELS].to_numpy(dtype=bool)
    cfg = {'segmenter': 'vncorenlp', 'vncorenlp_dir': str(asset / 'vncorenlp'), 'max_length': 256,
           'eval_batch_size': 32}
    print(f'Base v2: {len(texts)} review holdout.', flush=True)
    pho = predict(data / 'phobert_clean_model', texts, cfg, Segmenter(cfg))
    save_array(out / 'phobert_holdout.npy', pho)
    print('ViT5 Base: đo lại xác suất từ bảy trạng thái.', flush=True)
    vi = vit5_probabilities(vit5, texts)
    save_array(out / 'vit5_holdout.npy', vi)
    combined = .5 * (pho + vi)
    probs = {'phobert_base_v2_clean': pho, 'vit5_base': vi, 'ensemble_50_50': combined}
    predictions = {name: base.binary_predictions(p).astype(bool) for name, p in probs.items()}
    values = {name: base.main_f1(truth, p) for name, p in predictions.items()}
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(1000):
        ids = rng.integers(len(truth), size=len(truth))
        delta.append(base.main_f1(truth[ids], predictions['ensemble_50_50'][ids])
                     - base.main_f1(truth[ids], predictions['phobert_base_v2_clean'][ids]))
    report = {'n_holdout': len(truth), 'threshold': .5, 'weights': [.5, .5], 'ABSA_F1': values,
              'delta_ensemble': values['ensemble_50_50'] - values['phobert_base_v2_clean'],
              'paired_delta_ci95': np.quantile(delta, [.025, .975]).tolist(),
              'label_scores': {name: label_scores(truth, p) for name, p in probs.items()}}
    base.dump_json(out / 'bao_cao_ensemble_holdout.json', report)
    base.dump_json(out / 'holdout_ids.json', frame.id.tolist())
    print(json.dumps({k: v for k, v in report.items() if k != 'label_scores'},
                     ensure_ascii=False, indent=2), flush=True)
