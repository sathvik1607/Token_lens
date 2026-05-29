# pyrefly: ignore [missing-import]
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "google/gemma-4-E4B-it",
    token="YOUR_HF_TOKEN"
)

print("Loaded")

print(
    len(
        tokenizer.encode(
            "If you enable Gemma 4's native Thinking Mode (enable_thinking=True), the model will consume additional hidden tokens"
        )
    )
)