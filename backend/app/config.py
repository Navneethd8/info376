import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]
# Root .env holds the OpenRouter key. backend/.env holds season and model, and must not blank the key.
load_dotenv(BACKEND_ROOT.parent / ".env")
load_dotenv(BACKEND_ROOT / ".env")

DATA_DIR = BACKEND_ROOT / "data"
REPORTS_DIR = DATA_DIR / "reports"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
CHROMA_DIR = DATA_DIR / "chroma"
BM25_PATH = DATA_DIR / "bm25.pkl"
INDEX_META_PATH = DATA_DIR / "index_meta.json"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "players"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_SEASON = int(os.getenv("SEASON", "2025"))
# Earlier seasons indexed alongside SEASON. They give the projection model more training weeks.
DEFAULT_HISTORY = int(os.getenv("HISTORY_SEASONS", "2"))
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "baidu/ernie-5.5-flash-preview:free")

# Offense skill positions (reports, opponent-defense features, classic PPR).
SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
SPECIAL_POSITIONS = ("K", "P")
IDP_POSITIONS = (
    "DE",
    "DT",
    "NT",
    "DL",
    "LB",
    "ILB",
    "OLB",
    "MLB",
    "CB",
    "DB",
    "S",
    "SS",
    "FS",
    "SAF",
)
# Player-stat positions ingested into the corpus (DST is synthesized from team stats).
CORPUS_POSITIONS = SKILL_POSITIONS + SPECIAL_POSITIONS + IDP_POSITIONS
# Tuned on the 43-query retrieval eval: 0.9/0.1 beats BM25-only and the old 0.4/0.6 mix.
BM25_WEIGHT = 0.9
VECTOR_WEIGHT = 0.1
CANDIDATES = 40
