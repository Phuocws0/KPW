"""PhoBERT đọc bằng chứng khen và chê ở từng vế của review."""

import math

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput

import absa_phobert_focus as training
from absa_evidence_head import PolarityEvidence, RobertaForPairEvidence, review_token_mask
from absa_pair_v2_rdrop import pair_inputs, unpack_pairs


HEAD = 'clause_evidence_v1'
MAX_CLAUSES = 16


def clause_config(tokenizer):
    def token_ids(texts):
        encoded = tokenizer(list(texts), add_special_tokens=False)['input_ids']
        return sorted({row[0] for row in encoded if len(row) == 1 and row[0] not in tokenizer.all_special_ids})

    after = token_ids(('.', '!', '?', ';', ':'))
    before = token_ids(('nhưng', 'nhung', 'tuy_nhiên', 'mặc_dù', 'có_điều'))
    if not after or not before:
        raise ValueError('Tokenizer thiếu token ngắt vế.')
    return {'kpw_break_after': after, 'kpw_break_before': before}


class ClauseEvidence(PolarityEvidence):
    def forward(self, hidden, review_mask, aspect_mask, groups):
        # Tín hiệu của aspect đi trực tiếp vào cả hai truy vấn khen và chê.
        aspect_context = (hidden * aspect_mask[..., None]).sum(1) / aspect_mask.sum(1, keepdim=True).clamp_min(1)
        query = self.query(hidden[:, 0] + aspect_context).reshape(-1, 2, self.attention_size)
        keys = self.key(hidden)
        scores = (query.float() @ keys.float().transpose(1, 2)) / math.sqrt(self.attention_size)
        group_ids = torch.arange(MAX_CLAUSES, device=groups.device)
        mask = review_mask[:, None, :] & (groups[:, None, :] == group_ids[None, :, None])
        valid_groups = mask.any(dim=-1)
        masked = scores[:, :, None, :].masked_fill(~mask[:, None], torch.finfo(scores.dtype).min)
        weights = masked.softmax(dim=-1) * valid_groups[:, None, :, None]
        pooled = weights.to(hidden.dtype).flatten(1, 2) @ hidden
        pooled = pooled.reshape(len(hidden), 2, MAX_CLAUSES, hidden.shape[-1])
        logits = self.readout(self.dropout(pooled)).diagonal(dim1=1, dim2=3).transpose(1, 2).float()
        # Gom các vế riêng cho từng cực tính. Chuẩn hóa theo số vế để tránh thưởng review dài.
        local = logits.masked_fill(~valid_groups[:, None], -torch.inf)
        return .5 * (torch.logsumexp(2 * local, dim=-1) - valid_groups.sum(-1, keepdim=True).log())


class RobertaForClauseEvidence(RobertaForPairEvidence):
    def __init__(self, config):
        super().__init__(config)
        dropout = config.classifier_dropout
        self.evidence = ClauseEvidence(config.hidden_size, config.hidden_dropout_prob if dropout is None else dropout)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, special_tokens_mask=None, token_type_ids=None, labels=None):
        if special_tokens_mask is None:
            raise ValueError('Tokenizer phải trả special_tokens_mask.')
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        mask = review_token_mask(input_ids, attention_mask, special_tokens_mask, self.config.eos_token_id)
        aspect = attention_mask.bool() & ~special_tokens_mask.bool() & ~mask
        after = torch.isin(input_ids, input_ids.new_tensor(self.config.kpw_break_after))
        previous = torch.cat((torch.zeros_like(after[:, :1]), after[:, :-1]), dim=1)
        starts = mask & (previous | torch.isin(input_ids, input_ids.new_tensor(self.config.kpw_break_before)))
        groups = starts.cumsum(dim=1).clamp_max(MAX_CLAUSES - 1)
        hidden = self.roberta(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                              return_dict=True).last_hidden_state
        global_logits = self.classifier(hidden)
        polarity = global_logits[:, 1:] + self.evidence(hidden, mask, aspect, groups)
        logits = torch.cat((global_logits[:, :1], polarity), dim=1)
        loss = None if labels is None else F.binary_cross_entropy_with_logits(logits.float(), labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)


def fit(train, directory, config, segmenter):
    return training.fit(train, directory, config, segmenter, model_class=RobertaForClauseEvidence,
                        head=HEAD, make_weights=None, model_config=clause_config)


def predict(model_dir, texts, config, segmenter):
    texts = list(texts)
    if not texts:
        return np.empty((0, 21), dtype=np.float32)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    model, loading = RobertaForClauseEvidence.from_pretrained(model_dir, local_files_only=True, output_loading_info=True)
    if model.config.kpw_head != HEAD or loading['missing_keys'] or loading['mismatched_keys']:
        raise ValueError('Checkpoint thiếu trọng số hoặc sai đầu đọc theo vế.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()
    reviews, aspects = pair_inputs(texts, segmenter)
    chunks = []
    size = config['eval_batch_size']
    with torch.inference_mode():
        for start in range(0, len(reviews), size):
            pair = tokenizer(reviews[start:start + size], text_pair=aspects[start:start + size],
                             padding=True, truncation='only_first', max_length=config['max_length'],
                             return_special_tokens_mask=True, return_tensors='pt').to(device)
            chunks.append(model(**pair).logits.float().sigmoid().cpu().numpy())
    return unpack_pairs(np.concatenate(chunks), len(texts))
