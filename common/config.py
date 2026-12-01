"""Shared paths, prices and constants for the whole pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"  # LoRA adapters (gitignored, reproducible)

SEED = 269
TASKS = ("spam", "triage")
STREAM_LENGTH = 3000

LABELS = {
    "spam": ("spam", "not_spam"),
    "triage": ("urgent", "action_needed", "fyi", "ignore"),
}

# ---- Teacher (AWS Bedrock) ----
AWS_PROFILE = "multiagent"
AWS_REGION = "us-east-2"
TEACHER_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
# Bedrock on-demand price for Claude Haiku 4.5, USD per token
PRICE_INPUT_PER_TOKEN = 1.00 / 1e6
PRICE_OUTPUT_PER_TOKEN = 5.00 / 1e6
# Hard cap on total Bedrock spend across all scripts (tracked in data/spend.json)
SPEND_CAP_USD = 20.0

# ---- Student compute pricing ----
# The roadmap asks to price GPU time at an AWS on-demand rate so N* counts all costs.
# Each run records which GPU it used, and its wall-clock seconds are priced at the AWS
# instance that carries that GPU (us-east-1 on-demand, per GPU):
GPU_PRICES_PER_HOUR = {
    "H100": 55.04 / 8,   # p5.48xlarge share (UCLA lab server runs)
    "A100": 32.77 / 8,   # p4d.24xlarge share
    "L40S": 1.861,       # g6e.xlarge
    "A10G": 1.006,       # g5.xlarge
    "L4": 0.805,         # g6.xlarge
}
DEFAULT_GPU = "H100"     # runs that did not record their GPU (all early runs were on H100s)
GPU_PRICE_PER_HOUR = GPU_PRICES_PER_HOUR[DEFAULT_GPU]


def gpu_price_per_second(gpu_name: str | None) -> float:
    """AWS-equivalent price of one second on the named GPU (matched by model, e.g. 'NVIDIA A10G')."""
    name = (gpu_name or DEFAULT_GPU).upper()
    for key, price in GPU_PRICES_PER_HOUR.items():
        if key in name:
            return price / 3600
    return GPU_PRICES_PER_HOUR[DEFAULT_GPU] / 3600

# ---- Stream / compile schedule ----
COMPILE_POINTS = (10, 100, 1000)
RECOMPILE_EVERY = 500          # after the last fixed compile point
TAU_GRID = (0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
DEFAULT_TAU = 0.9


def teacher_cost(input_tokens: int, output_tokens: int) -> float:
    """Dollar cost of one teacher call from its token counts."""
    return input_tokens * PRICE_INPUT_PER_TOKEN + output_tokens * PRICE_OUTPUT_PER_TOKEN
