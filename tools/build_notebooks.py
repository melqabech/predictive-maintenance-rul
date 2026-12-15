"""Notebooks de présentation. Usage : python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import build, code, md  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"
build(NB, "01_eda_capteurs_regimes.ipynb", [
    md("# 1. Exploration C-MAPSS : capteurs, régimes de vol, normalisation\n\n4 sous-ensembles (FD001 → FD004) : 1 ou 6 conditions opératoires, 1 ou 2 modes de panne. Les trajectoires d'entraînement vont jusqu'à la panne ; celles de test s'arrêtent avant, la RUL vraie est fournie à part."),
    code('fig("01_sensor_trends_FD001.png")'),
    code('tab("eda_spearman_FD001").round(3)'),
    code('fig("02_correlations_FD001.png")'),
    md("Avec 6 régimes (FD002, FD004), les capteurs bruts sautent d'un niveau à l'autre ; la normalisation par régime (k-means sur les 3 variables opératoires, statistiques de l'entraînement) fait réapparaître la dégradation."),
    code('fig("03_regime_normalisation_FD002.png")'),
])
build(NB, "02_modeles_rul.ipynb", [
    md("# 2. Prédiction de la RUL : références, arbres, réseaux séquentiels\n\nValidation = 20 % des moteurs d'entraînement (découpage par moteur). Test = dernier cycle de chaque moteur de test. La RUL cible est plafonnée à 125 ; la colonne `test_rmse_capped_truth` applique le même plafond à la vérité (protocole standard des publications), `test_rmse` ne la plafonne pas."),
    code('m = tab("model_comparison"); m[["subset", "model", "family", "valid_rmse", "test_rmse_capped_truth", "test_rmse", "test_nasa_score", "test_bias"]].round(2)'),
    code('m.pivot_table(index="model", columns="subset", values="test_rmse_capped_truth").round(2)'),
    code('fig("04_hi_and_model_comparison.png")'),
    code('fig("05_pred_vs_true_test.png")'),
    md("## Erreur selon l'horizon\nL'erreur est faible près de la panne, là où la décision compte."),
    code('tab("error_by_horizon_test").round(2)'),
    code('fig("06_error_by_horizon.png")'),
    code('fig("07_engine_trajectories_FD001.png")'),
    md("## Optuna (LightGBM, validation croisée groupée par moteur)"),
    code('tab("optuna_lgbm_FD001").sort_values("value").head(10).round(3)'),
])
build(NB, "03_interpretabilite.ipynb", [
    md("# 3. Interprétabilité (SHAP sur LightGBM)"),
    code('s = tab("shap_importance"); s.groupby("subset").head(10).round(3)'),
    code('fig("08_shap_importance_FD001.png")'),
])
build(NB, "04_politique_de_maintenance.ipynb", [
    md("# 4. De la prédiction à la décision : politiques de maintenance\n\nCritère : coût moyen par cycle d'exploitation (renouvellement-récompense), coût préventif 1, panne 8 (hypothèses). Prédictions hors échantillon (validation croisée par moteur) et seuils choisis sur les autres plis."),
    code('tab("maintenance_policies").round(4)'),
    code('fig("09_maintenance_policies.png")'),
    code('fig("10_policy_trigger_FD001.png")'),
    md("## Sensibilité au coût de panne"),
    code('tab("policy_cost_sensitivity").round(4)'),
])
print("ok")
