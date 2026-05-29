"""
utils/tokenizer.py

Token counting utilities used by the telemetry layer.

Current implementation:
- No Torch
- No Transformers
- No Hugging Face authentication
- No model downloads

Purpose:
- Token estimation for observability
- Cost estimation
- Latency analytics

Future:
- Replace with real Gemma tokenizer
- Add GPT tokenization via tiktoken
"""

import logging

logger = logging.getLogger(__name__)


def count_gemma_tokens(text: str) -> int:
    """
    Approximate Gemma token count.

    Rule of thumb:
        1 token ≈ 4 characters

    Used for:
    - telemetry
    - observability
    - rough cost calculations
    """

    if not text:
        return 0

    return max(1, round(len(text) / 4))


def count_tokens(text: str) -> int:
    """
    Default token counter used by telemetry.py.
    """

    return count_gemma_tokens(text)


# ==========================================================
# FUTURE IMPLEMENTATIONS
# ==========================================================
#
# import os
# import tiktoken
# from transformers import AutoTokenizer
#
# GPT tokenizer
#
# gpt_tokenizer = tiktoken.encoding_for_model("gpt-4o")
#
# def count_gpt_tokens(text: str) -> int:
#     return len(gpt_tokenizer.encode(text))
#
#
# Gemma tokenizer
#
# HF_TOKEN = os.getenv("HF_TOKEN", "")
#
# gemma_tokenizer = AutoTokenizer.from_pretrained(
#     "google/gemma-4-E4B-it",
#     token=HF_TOKEN
# )
#
# def count_gemma_tokens(text: str) -> int:
#     return len(gemma_tokenizer.encode(text))
#
# ==========================================================