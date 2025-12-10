"""Configuration and constants for the project."""

# Data paths
DATA_DIR = "data"
RAW_DATA_PATH = f"{DATA_DIR}/raw/at_youtube_comments_clean.csv"
PROCESSED_DATA_PATH = f"{DATA_DIR}/processed"
SPLITS_DIR = f"{DATA_DIR}/splits"

# Model paths
MODELS_DIR = "models/saved_models"
BEST_MODEL_PATH = f"{MODELS_DIR}/best_model"

# Class labels
CLASSES = [
    "message_positifs_remerciements",
    "retard_service",
    "commentaire_agressifs_hors_sujet",
    "deploiement_ffth",
    "questions_inquiries",
    "reclamation_service",
    "suggestion_feedback",
    "pannes_coupures",
    "espace_client_my_idoom"
]

# Urgency levels mapping
URGENCY_MAPPING = {
    "message_positifs_remerciements": "aucune",
    "retard_service": "moyenne",
    "commentaire_agressifs_hors_sujet": "aucune",
    "deploiement_ffth": "low-mid",
    "questions_inquiries": "low",
    "reclamation_service": "mid",
    "suggestion_feedback": "aucune",
    "pannes_coupures": "high",
    "espace_client_my_idoom": "low-mid"
}

URGENCY_LEVELS = ["aucune", "low", "low-mid", "moyenne", "mid", "high"]

# Urgency priority (for sorting)
URGENCY_PRIORITY = {
    "high": 5,
    "mid": 4,
    "moyenne": 3,
    "low-mid": 2,
    "low": 1,
    "aucune": 0
}

# Model hyperparameters
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 10
WARMUP_STEPS = 100

# Train/val/test split
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# Model selection
MODEL_NAME = "bert-base-multilingual-cased"  # or "xlm-roberta-base"
