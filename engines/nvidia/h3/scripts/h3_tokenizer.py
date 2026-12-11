"""H3's released raw Qwen tokenizer plus its fixed dialogue/music special tokens."""

H3_EXTRA_TOKENS = {
    "<d>": 151669,
    "</d>": 151670,
    "<|cutoff|>": 151671,
    "<|lyrics_start|>": 151672,
    "<|lyrics_end|>": 151673,
    "<|caption_start|>": 151674,
    "<|caption_end|>": 151675,
}


def configure(tokenizer):
    # The downloaded Qwen tokenizer stops at 151668. Its H3 checkpoint has
    # the extended embeddings, with the same fixed IDs as released H3.
    tokenizer.add_special_tokens(list(H3_EXTRA_TOKENS))
    for token, expected in H3_EXTRA_TOKENS.items():
        if tokenizer.token_to_id(token) != expected or tokenizer.encode(token, add_special_tokens=False).ids != [expected]:
            raise ValueError(f"H3 special token mismatch: {token} must be {expected}")
    return tokenizer
