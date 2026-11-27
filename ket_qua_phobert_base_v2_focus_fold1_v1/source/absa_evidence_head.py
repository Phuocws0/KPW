"""PhoBERT với hai đầu đọc bằng chứng khen và chê trong review."""
import math

import torch
from torch import nn
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.roberta.modeling_roberta import (
    RobertaClassificationHead, RobertaModel, RobertaPreTrainedModel,
)


def review_token_mask(input_ids, attention_mask, special_tokens_mask, eos_id):
    # PhoBERT ghép cặp theo dạng <s> review </s></s> khía_cạnh </s>.
    special = special_tokens_mask.bool()
    before_separator = (special & input_ids.eq(eos_id)).cumsum(dim=1).eq(0)
    review = attention_mask.bool() & ~special & before_separator
    # Dùng BOS nếu nội dung review sau tiền xử lý không còn token nào.
    first_position = torch.arange(input_ids.shape[1], device=input_ids.device).eq(0)
    return review | (~review.any(dim=1, keepdim=True) & first_position)


class PolarityEvidence(nn.Module):
    def __init__(self, hidden_size, dropout, attention_size=64):
        super().__init__()
        self.attention_size = attention_size
        self.query = nn.Linear(hidden_size, 2 * attention_size)
        self.key = nn.Linear(hidden_size, attention_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(hidden_size, 2)

    def forward(self, hidden, review_mask):
        queries = self.query(hidden[:, 0]).reshape(-1, 2, self.attention_size)
        keys = self.key(hidden)
        scores = (queries.float() @ keys.float().transpose(1, 2)) / math.sqrt(self.attention_size)
        weights = scores.masked_fill(~review_mask[:, None, :], float('-inf')).softmax(dim=-1)
        pooled = weights.to(hidden.dtype) @ hidden
        return self.readout(self.dropout(pooled)).diagonal(dim1=1, dim2=2)


class RobertaForPairEvidence(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        if config.num_labels != 3:
            raise ValueError('Mỗi cặp review–khía cạnh cần ba nhãn.')
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.classifier = RobertaClassificationHead(config)
        dropout = config.classifier_dropout
        if dropout is None:
            dropout = config.hidden_dropout_prob
        self.evidence = PolarityEvidence(config.hidden_size, dropout)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, special_tokens_mask=None,
                token_type_ids=None, labels=None):
        if special_tokens_mask is None:
            raise ValueError('Tokenizer phải trả special_tokens_mask cho cặp đầu vào.')
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id).long()
        mask = review_token_mask(input_ids, attention_mask, special_tokens_mask,
                                 self.config.eos_token_id)
        output = self.roberta(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids, return_dict=True)
        hidden = output.last_hidden_state
        logits = self.classifier(hidden)
        polarity = self.evidence(hidden, mask)
        logits = torch.cat((logits[:, :1], logits[:, 1:] + polarity), dim=1)
        loss = None
        if labels is not None:
            loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)
