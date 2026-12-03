"""Pipeline constants and default paths."""

from pathlib import Path

RANDOM_STATE = 42
N_SPLITS = 5

# Elo rating settings
ELO_INIT = 1500.0
ELO_K_FACTOR = 48.0
ELO_SCALE = 400.0

# Prior strength for smoothed win rate: (Wins + prior/2) / (Total_Fights + prior)
BAYES_WIN_RATE_PRIOR = 4.0

TARGET_COL = "Winner_A"
DATE_COL = "Date"
ID_COL = "Fight_ID"

# Open-ended UFC era cutoffs (by calendar year) so future fights never produce NaN.
ERA_YEAR_BINS = (-float("inf"), 2000, 2013, 2020, float("inf"))
ERA_LABELS = ("early_ufc", "zuffa_expansion", "modern_espn", "contemporary")

CATEGORICAL_FEATURES = ["Weight_Class", "Continent", "Era"]

# Non-predictive identifiers and redundant/constant columns excluded from modeling.
IGNORED_FIGHTER_METRICS = frozenset({"Name", "Draws"})

DROP_RAW_COLS = [
    "Fighter_A_Name",
    "Fighter_B_Name",
    "Referee",
    "Location",
    "Fight_ID",
    "Date",
    "Country",
    "Season",
]

DEFAULT_DATA_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_ASSETS_DIR = Path("assets")
