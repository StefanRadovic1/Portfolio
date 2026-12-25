from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SEED = 42
N_DAYS = 3000
WINDOW = 250
SEQ = 30
TRADING_DAYS = 252
ASSETS = ("Equity", "Government bond", "FX")
WEIGHTS = (0.55, 0.30, 0.15)
MODEL_NAMES = ("Historical", "Parametric", "Monte Carlo", "GARCH", "Random Forest", "LSTM")
CONFIDENCES = (0.95, 0.975, 0.99)
