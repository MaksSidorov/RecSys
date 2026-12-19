"""Параметры эксперимента и зерно."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT.parent / "zen_dataset"
USER_RATINGS = DATA_DIR / "user_ratings.gz"
ITEM_META = DATA_DIR / "item_meta.gz"
RESULTS_DIR = REPO_ROOT / "results"
CACHE_DIR = REPO_ROOT / ".cache"   # кэш распарсенных данных (в .gitignore)

SEED = 42

# подвыборка пользователей (по обучающей части, тест не используем)
MAX_USERS = 3000
MIN_TRAIN_HISTORY = 15
MIN_TRAIN_POS = 3

# разбиение train на историю / аттрактивность / валидацию
HISTORY_FRAC = 0.6
ATTR_FRAC = 0.2

# i2i
I2I_TOP_K = 40
ALS_FACTORS = 32
ALS_ITER = 20
ALS_REG = 0.01
EMBED_DIM = 64
CONTENT_CHARS = 1500

# PPR (графовая модель, вторая часть курса): случайное блуждание с возвратом
PPR_ALPHA = 0.85
PPR_WALKS = 8
PPR_STEPS = 15

# релевантность: авто-разметка пар по лексическому сходству + близости эмбеддингов
REL_LABEL_THR = 0.05
REL_EMB_THR = 0.90
REL_FILTER_P = 0.5

REC_TOP_N = 10
MIN_ITEM_OCCURRENCE = 1

CATBOOST_PARAMS = dict(
    iterations=300, learning_rate=0.08, depth=6,
    loss_function="Logloss", random_seed=SEED, verbose=False,
    allow_writing_files=False,
)