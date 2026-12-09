import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Змінна середовища {name} не задана у .env")
    return value


API_ID = int(_require_env("API_ID"))
API_HASH = _require_env("API_HASH")
BOT_TOKEN = _require_env("BOT_TOKEN")

DB_PATH = str(BASE_DIR / "telegig.db")
MLP_WEIGHTS_PATH = str(BASE_DIR / "mlp_weights.pt")
SEED_PATH = BASE_DIR / "seed_dataset.json"
SESSION_NAME = str(BASE_DIR / "userbot_session")

# ML-конфігурація
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384

DEDUP_SIMILARITY = 0.92
DEDUP_HOURS = 48

ACTIVE_THRESHOLD = 0.50
PASSIVE_GIG_THRESHOLD = 0.60
GIG_PROB_THRESHOLD = 0.45

MLP_WEIGHT = 0.70
CENTROID_TEMP = 0.05
MIN_SAMPLES_PER_CLASS_FOR_MLP = 5

REAL_SAMPLE_WEIGHT = 1.5
SYNTHETIC_SAMPLE_WEIGHT = 0.6

SCAN_LIMIT = 100
EDIT_WINDOW_SECONDS = 3600  # Обробляти редагування постів молодших за 1 годину
SCAN_MAX_SEND = 10
