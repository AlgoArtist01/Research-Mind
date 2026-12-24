"""Central configuration for the real-LLM evaluation. Edit here, not in the scripts."""

# 10 topics across sub-fields, so results are not tied to one vocabulary.
TOPICS = [
    "retrieval-augmented generation for question answering",
    "graph neural networks for molecular property prediction",
    "federated learning communication efficiency",
    "vision transformers for medical image segmentation",
    "diffusion models for image generation",
    "reinforcement learning from human feedback",
]
# Spare topics if you later get more budget:
#   "explainable AI for healthcare", "parameter-efficient fine-tuning of large language models",
#   "time series forecasting with transformers", "self-supervised speech representation learning"
YEAR_RANGE = [2018, 2025]

# Temporal hold-out for gap-detector validity: features use papers <= CUTOFF only.
CUTOFF_YEAR = 2022

# Extraction / summary experiments
N_EXTRACTION_PAPERS = 60      # stratified: half full-text, half abstract-only
N_SUMMARY_PAPERS = 60
HUMAN_SUBSET = 100            # rows given to human annotators (judge validation)
SEED = 13

# Gap-detector stability experiments
N_NULL_SEEDS = 50
PERCENTILES = [75, 80, 85, 90, 95, 99]

# Optional: fill in CURRENT published prices (USD per 1M tokens) for your Gemini model to get a cost estimate.
# Left as None on purpose: look them up, do not guess.
PRICE_IN_PER_M = None
PRICE_OUT_PER_M = None

# Similarity-threshold sweep for the gap detector (shipped value is 0.6)
SIM_TAUS = [0.6, 0.7, 0.75, 0.8]
