"""
telemetry.py

Centralized metrics calculation for:
- Tokens
- Cost
- Latency
- Throughput
"""

from typing import Any, Dict

from utils.tokenizer import count_tokens


# ------------------------------------------------------------------
# Pricing (temporary estimates)
# Replace later with actual EC2/GPU economics.
# ------------------------------------------------------------------

INPUT_PRICE_PER_1K = 0.0002
OUTPUT_PRICE_PER_1K = 0.0004


def calculate_metrics(
    input_text: str,
    output_text: str,
    latency_seconds: float,
) -> Dict[str, Any]:
    """
    Calculate token usage, cost, latency,
    and throughput metrics.
    """

    input_tokens = count_tokens(input_text)
    output_tokens = count_tokens(output_text)

    total_tokens = input_tokens + output_tokens

    input_cost = (input_tokens / 1000) * INPUT_PRICE_PER_1K
    output_cost = (output_tokens / 1000) * OUTPUT_PRICE_PER_1K

    total_cost = input_cost + output_cost

    tokens_per_second = (
        output_tokens / latency_seconds
        if latency_seconds > 0
        else 0
    )

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,

        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(total_cost, 6),

        "latency_seconds": round(latency_seconds, 2),

        "tokens_per_second": round(tokens_per_second, 2),
    }