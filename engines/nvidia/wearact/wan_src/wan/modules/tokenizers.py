# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import html

import ftfy
import regex as re
from transformers import AutoTokenizer

__all__ = ['HuggingfaceTokenizer']


def _clean(text):
    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return re.sub(r'\s+', ' ', text).strip()


class HuggingfaceTokenizer:
    """UMT5 tokenizer with whitespace cleaning and fixed-length padding."""

    def __init__(self, name, seq_len):
        self.seq_len = seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(name)

    def __call__(self, sequence):
        if isinstance(sequence, str):
            sequence = [sequence]
        ids = self.tokenizer(
            [_clean(u) for u in sequence],
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            max_length=self.seq_len,
            add_special_tokens=True,
        )
        return ids.input_ids, ids.attention_mask
