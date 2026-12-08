"""Project-wide settings: models, prices, paths, dev/test split."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
GOLDEN = DATA / "golden"
CACHE = DATA / "cache"
INDEX = DATA / "index"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

# Models, served through OpenRouter.
# Generator: Claude Haiku 5.5, chosen on 26 Nov 2026 after comparing three same-tier models on the
# 30 dev incidents with two judges (docs/model_comparison.md). Embeddings stay on Mistral Embed.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MISTRAL_SMALL = "mistralai/mistral-small-2603"  # Mistral Small 4, the runner-up
CHAT_MODEL = "anthropic/claude-haiku-5.5"
EMBED_MODEL = "mistralai/mistral-embed-2312"   # Mistral Embed
EMBED_DIM = 1024

# USD per 1M tokens; chat_* is the fallback for a model missing from MODEL_PRICES.
PRICES = {"chat_in": 0.15, "chat_out": 0.60, "embed_in": 0.10}

# The judge must not be the generator's own model (self-enhancement bias).
# Prices per 1M tokens (in, out).
JUDGE_MODEL = "mistralai/mistral-large-4-0"
MODEL_PRICES = {
    MISTRAL_SMALL: (0.15, 0.60),
    JUDGE_MODEL: (0.70, 2.10),
    # OpenRouter list prices, 25 Nov 2026.
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "openai/gpt-5-mini": (0.25, 2.00),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),   # second judge, from another family than Mistral
}

# OpenRouter can route to several providers with slightly different prices;
# pinning Mistral keeps the meter honest.
PROVIDER_ROUTE = {"provider": {"order": ["Mistral"]}}

# Budget guard (task I4): abort a single run above this cost.
MAX_USD_PER_RUN = 0.05

# Dev/test split by round (task G1): tune on 1-17, report once on 18-21.
DEV_ROUNDS = range(1, 18)
TEST_ROUNDS = range(18, 22)
