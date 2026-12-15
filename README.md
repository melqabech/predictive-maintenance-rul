# Maintenance prédictive et durée de vie résiduelle (NASA C-MAPSS)

Projet de portfolio Data Science : prévoir la **durée de vie résiduelle (RUL)** de moteurs d'avion à partir de leurs capteurs, puis transformer la prédiction en **décision de maintenance** chiffrée. Le jeu de données (moteurs turbofan) sert de terrain d'essai, mais la méthode vaut pour tout parc d'équipements critiques : guichets automatiques, terminaux de paiement, serveurs, etc.

## Données
Le jeu de données est **NASA C-MAPSS** (Turbofan Engine Degradation Simulation). C'est la référence du pronostic de pannes.

| Sous-ensemble | Moteurs train / test | Conditions opératoires | Modes de panne |
|---|---|---|---|
| FD001 | 100 / 100 | 1 | 1 (HPC) |
| FD002 | 260 / 259 | 6 | 1 |
| FD003 | 100 / 100 | 1 | 2 (HPC + fan) |
| FD004 | 249 / 248 | 6 | 2 |

Le contenu des fichiers :
- **Entraînement** : chaque trajectoire va jusqu'à la panne.
- **Test** : la trajectoire s'arrête avant la panne, et la RUL vraie au dernier cycle est fournie à part.
- **Mesures** : 21 capteurs et 3 réglages opératoires par cycle.

*Pourquoi C-MAPSS plutôt que les autres jeux proposés ?*
- **Le benchmark de référence** : ses quatre niveaux de difficulté (régimes multiples, modes de panne multiples) et son protocole de test officiel permettent de situer les résultats par rapport à la littérature.
- **Alternatives écartées** :
  - **N-CMAPSS** : volumineux (plusieurs Go), il n'apporterait pas de méthode nouvelle.
  - **Jeux de roulements (PRONOSTIA, IMS)** : trop peu d'unités pour apprendre une politique de maintenance.

## Méthodologie
| Étape | Contenu |
|---|---|
| 1. Préparation | RUL = dernier cycle − cycle, **plafonnée à 125** (la dégradation est invisible en début de vie) ; capteurs constants retirés |
| 2. Régimes | FD002 / FD004 : k-means (6 régimes) sur les réglages opératoires, **normalisation par régime** avec les statistiques d'entraînement, part cumulée du temps passé dans chaque régime |
| 3. Variables | fenêtres **causales** 5 / 10 / 20 / 30 cycles : moyenne, écart-type, pente, min / max, lissage exponentiel, décalages, variation (198 à 232 variables) |
| 4. Indicateur de santé (HI) | fusion linéaire des capteurs (1 = sain, 0 = fin de vie), lissée ; monotonie mesurée ; règle d'extrapolation jusqu'au seuil de panne (référence physique) |
| 5. Modèles | ridge, random forest, gradient boosting, XGBoost, **LightGBM réglé par Optuna** (validation croisée groupée par moteur), LightGBM quantile (intervalle 80 %) ; **LSTM, GRU, TCN, Transformer** (PyTorch, fenêtres de 19 à 30 cycles, arrêt anticipé) ; ensemble |
| 6. Évaluation | validation = 20 % des moteurs d'entraînement ; **test officiel** = dernier cycle de chaque moteur de test ; RMSE, MAE, **score NASA** (asymétrique, pénalise les prédictions tardives), erreur par horizon, couverture des intervalles |
| 7. Décision | politiques corrective / préventive à âge fixe / seuil de RUL / seuil de quantile 10 % / seuil de HI / oracle, comparées sur leur **coût par cycle d'exploitation** (renouvellement-récompense), seuils choisis **hors pli** ; sensibilité au ratio de coûts |
| 8. Interprétation | SHAP (LightGBM) |

## Résultats
### Prédiction de la RUL (RMSE sur le test officiel, vérité plafonnée à 125)
| Modèle | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Règle de dégradation (HI) | 34,6 | 32,1 | 38,5 | 32,5 |
| Ridge | 15,7 | 16,4 | 16,2 | 18,5 |
| Random forest | 13,0 | 13,4 | 13,8 | 15,1 |
| Gradient boosting | 12,7 | 13,2 | 12,2 | **14,4** |
| XGBoost | **12,5** | **13,1** | 12,1 | 14,4 |
| LightGBM (Optuna) | 12,9 | 13,1 | 12,0 | 14,5 |
| LSTM | 14,5 | 15,8 | 12,9 | 17,6 |
| GRU | 14,3 | 16,1 | 12,6 | 17,8 |
| TCN | 16,6 | 16,9 | 18,0 | 18,8 |
| Transformer | 15,9 | 17,7 | 15,3 | 18,1 |
| Ensemble (LightGBM + meilleur réseau) | 12,8 | 13,4 | **11,5** | 15,4 |

**Modèle retenu sur la validation** (jamais sur le test) :

| Sous-ensemble | Modèle | RMSE test |
|---|---|---|
| FD001 | ensemble | 12,8 |
| FD002 | gradient boosting | 13,2 |
| FD003 | gradient boosting | 12,2 |
| FD004 | LightGBM | 14,5 |

Ces valeurs se situent dans la fourchette des approches publiées sur ce benchmark. La comparaison reste indicative, car les protocoles diffèrent d'un article à l'autre.

### Lecture
- **Normalisation par régime** : sans elle, les capteurs de FD002 / FD004 sautent d'un régime à l'autre et la dégradation est invisible. Avec elle, ces deux sous-ensembles atteignent presque le niveau de FD001.
- **Les arbres sur variables glissantes battent les réseaux séquentiels** :
  - Explication : 100 à 260 moteurs, c'est peu pour un réseau, et les variables glissantes résument déjà la dynamique.
  - Les réseaux restent utiles en ensemble sur FD003, où deux modes de panne coexistent.
  - **Conclusion pratique** : commencer par le gradient boosting et garder le deep learning comme complément.
- **Indicateur de santé** : il est lisible et bien ordonné (monotonie 0,30 à 0,42). En revanche, la règle d'extrapolation linéaire est imprécise, avec une RMSE supérieure à 30. **Comme déclencheur de maintenance**, le HI fait presque aussi bien que la RUL prédite (voir le tableau des politiques). Un indicateur simple peut donc suffire pour décider, même s'il est mauvais pour chiffrer la RUL.
- **Les erreurs se concentrent loin de la panne** : quand la RUL vraie est inférieure à 25 cycles, là où se prend la décision, l'erreur absolue moyenne n'est que de 2 à 4 cycles. Entre 50 et 100 cycles, elle monte à 10 à 17 cycles et les prédictions sont plutôt tardives (`error_by_horizon_test.csv`).
- **Intervalles de prédiction (quantiles 10 % – 90 %)** : la couverture sur le test va de 79 à 92 % pour une cible de 80 %, avec une largeur moyenne d'environ 60 cycles.
- **Vérité non plafonnée** (`test_rmse`) : la RMSE de FD002 / FD004 monte à environ 26. Cet écart est mécanique : 22 à 27 % des moteurs de test ont une RUL supérieure à 125, que le plafond rend impossible à prédire.

### Politiques de maintenance
Hypothèses : une maintenance préventive coûte 1, une panne coûte 8.

| Politique | Coût / 1 000 cycles (FD001 → FD004) | Pannes | Économie vs âge fixe |
|---|---|---|---|
| Corrective (jusqu'à la panne) | 39 / 39 / 32 / 33 | 100 % | — |
| Préventive à âge fixe | 8,5 / 8,3 / 7,6 / 8,5 | 1 à 2 % | référence (80 à 110 cycles de vie gaspillés) |
| Seuil sur la RUL prédite | 5,5 / 5,3 / 4,6 / 4,9 | 0 à 1 % | 35 à 42 % |
| **Seuil sur le quantile 10 % de la RUL** | **5,0 / 5,2 / 4,2 / 4,4** | 0 à 0,4 % | **37 à 49 %** |
| Seuil sur le HI | 5,6 / 5,4 / 4,6 / 4,6 | 0 à 1 % | 35 à 46 % |
| Oracle (RUL vraie) | 4,9 / 4,9 / 4,1 / 4,1 | 0 % | 41 à 52 % |

- **La politique fondée sur le quantile 10 %** capte **91 à 96 % du gain maximal possible**, c'est-à-dire du gain de l'oracle, avec presque aucune panne. Utiliser la borne basse de l'intervalle rend la décision prudente sans gaspiller de vie utile : 6 à 10 cycles en moyenne, contre 80 à 110 cycles pour l'âge fixe.
- **Sensibilité** : l'avantage de la maintenance prédictive augmente avec le coût d'une panne (`policy_cost_sensitivity.csv`).

## Structure
```
predictive_maintenance/
├── data/raw/                 # fichiers C-MAPSS (python tools/download_data.py)
├── src/
│   ├── config.py             # plafond RUL, fenêtres, coûts (hypothèses)
│   ├── data.py               # lecture, régimes, normalisation par régime, découpage par moteur
│   ├── features.py           # variables glissantes causales
│   ├── health.py             # indicateur de santé et règle de dégradation
│   ├── models.py             # modèles tabulaires, Optuna, quantiles, LSTM / GRU / TCN / Transformer
│   ├── evaluation.py         # RMSE, score NASA, erreur par horizon
│   └── policy.py             # simulation et optimisation des politiques de maintenance
├── run_pipeline.py           # pipeline complet (≈ 55 min sur 4 CPU ; --fast ≈ 30 min)
├── dashboard/app.py          # suivi d'un moteur : capteurs, HI, RUL + intervalle, recommandation
├── notebooks/                # 01 → 04, exécutés
├── reports/                  # rapport, figures, tables, results.json
├── models/                   # LightGBM (joblib) et réseaux (PyTorch) par sous-ensemble
└── tests/
```

## Reproduire
```bash
pip install -r requirements.txt
python tools/download_data.py
python run_pipeline.py            # ou --fast
python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb
streamlit run dashboard/app.py
pytest -q
```

## Limites
- **Données simulées** : C-MAPSS est une simulation, avec un bruit propre et une panne définie par un seuil. Sur des équipements réels, il faudrait gérer des capteurs manquants, des maintenances partielles et des censures.
- **Coûts** : ce sont des hypothèses relatives, à remplacer par les coûts réels (pièces, indisponibilité, pénalités).
- **Réseaux séquentiels** : ils sont peu réglés (architecture fixe, arrêt anticipé). Un réglage plus poussé réduirait probablement l'écart avec les arbres, sans changer la conclusion pratique.
