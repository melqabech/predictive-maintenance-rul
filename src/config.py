from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
MODELS = ROOT / "models"
for p in (FIG, TAB, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
RUL_CAP = 125                 # RUL plafonnée (pratique standard du benchmark)
WINDOWS = (5, 10, 20, 30)     # fenêtres glissantes (cycles)
SEQ_LEN = {"FD001": 30, "FD002": 21, "FD003": 30, "FD004": 19}  # <= plus courte trajectoire de test
VALID_FRAC = 0.2              # part des moteurs d'entraînement réservée à la validation (par moteur)
OPTUNA_TRIALS = 25
DL_EPOCHS = 60

# Hypothèses de coûts (unités relatives, à remplacer par des coûts réels). Critère : coût par cycle
# d'exploitation (théorie du renouvellement), qui pénalise implicitement la vie utile gaspillée.
COST_PREVENTIVE = 1.0         # maintenance planifiée
COST_FAILURE = 8.0            # panne non planifiée (réparation + indisponibilité)
