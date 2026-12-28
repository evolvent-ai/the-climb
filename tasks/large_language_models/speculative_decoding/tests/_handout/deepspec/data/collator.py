"""Online-teacher collator: chat-template parse + pad. (DeepSpec @005e03b8
ConversationCollator, lifted out of the offline-cache module — this harness
runs the frozen target inline and never builds a feature cache.)"""
from typing import Dict, List

import torch

from deepspec.data.parser import preprocess_record


def _pad_1d_batch(features: List[Dict], key: str):
    max_length = max(item[key].shape[0] for item in features)
    padded = torch.zeros((len(features), max_length), dtype=features[0][key].dtype)
    for i, item in enumerate(features):
        padded[i, : item[key].shape[0]] = item[key]
    return padded


class ConversationCollator:
    def __init__(self, tokenizer, chat_template, max_length, min_loss_tokens: int):
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.max_length = int(max_length)
        self.min_loss_tokens = int(min_loss_tokens)

    def _process_feature(self, item):
        processed = preprocess_record(
            record=item,
            tokenizer=self.tokenizer,
            chat_template=self.chat_template,
            max_length=self.max_length,
        )
        if int(processed["loss_mask"].sum().item()) < self.min_loss_tokens:
            return None
        return processed

    def __call__(self, features: List[Dict]):
        features = [self._process_feature(item) for item in features]
        features = [item for item in features if item is not None]
        if not features:
            return None
        batch = {}
        for key in ("input_ids", "attention_mask", "loss_mask"):
            batch[key] = _pad_1d_batch(features, key)
        return batch
