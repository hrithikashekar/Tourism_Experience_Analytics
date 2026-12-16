"""Shared paths and constants for the Tourism Experience Analytics project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "cleaned"
MODELS = ROOT / "models"
FIGS = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
SQL_DIR = ROOT / "sql"
DB_PATH = ROOT / "data" / "tourism.db"

RANDOM_STATE = 42
VISIT_MODES = ["Business", "Couples", "Family", "Friends", "Solo"]
