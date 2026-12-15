# Rapport : maintenance prédictive et RUL (NASA C-MAPSS)

## 1. Question métier
Quand faut-il intervenir sur un équipement ?
- **Trop tôt** : on gaspille de la vie utile.
- **Trop tard** : on subit une panne non planifiée, qui coûte ici 8 fois plus cher qu'une maintenance préventive (hypothèse).

Le projet répond en deux temps :
1. prédire la durée de vie résiduelle (RUL) à chaque cycle ;
2. choisir la règle de déclenchement qui minimise le coût par cycle d'exploitation.

## 2. Protocole
- **Découpages** :
  - Validation : 20 % des moteurs d'entraînement, découpage **par moteur**, pour éviter que des cycles d'un même moteur apparaissent des deux côtés.
  - Test : le jeu officiel, évalué au dernier cycle de chaque moteur.
- **Plafond de la RUL** : la cible est plafonnée à 125 cycles. La métrique principale applique le même plafond à la vérité, ce qui est le protocole standard. La RMSE non plafonnée est aussi publiée.
- **Choix des modèles et des hyperparamètres** :
  - Optuna (25 essais) en validation croisée groupée par moteur, sur l'entraînement uniquement.
  - Le meilleur modèle est choisi sur la validation ; le test ne sert qu'au rapport final.
- **Politiques de maintenance** :
  - Les prédictions viennent d'une validation croisée à 5 plis par moteur, sur toutes les trajectoires d'entraînement.
  - Le seuil de chaque politique est optimisé sur 4 plis et appliqué au 5e. Le gain annoncé n'est donc pas optimiste.

## 3. Choix techniques justifiés
| Choix | Raison |
|---|---|
| k-means sur les réglages opératoires (FD002 / FD004) | les 6 conditions de vol forment des grappes nettes ; normaliser dans chaque régime isole la dégradation |
| Fenêtres glissantes causales | aucune information future, la même logique qu'en production |
| Indicateur de santé linéaire | interprétable : il dit quels capteurs portent la dégradation, et sert de déclencheur simple |
| LightGBM quantile | fournit un intervalle et une borne prudente (quantile 10 %) pour décider |
| Coût par cycle (renouvellement-récompense) | compare des politiques qui interviennent à des âges différents ; le coût total seul favoriserait les interventions tardives |

## 4. Résultats clés
**Précision.** Le modèle retenu sur la validation obtient une RMSE test (vérité plafonnée) de :

| Sous-ensemble | RMSE test |
|---|---|
| FD001 | 12,8 |
| FD002 | 13,2 |
| FD003 | 12,2 |
| FD004 | 14,5 |

- Les arbres sur variables glissantes battent les LSTM / GRU / TCN / Transformer : la RMSE de ces réseaux va de 12,6 à 18,8.
- Près de la panne (RUL < 25 cycles), l'erreur absolue moyenne n'est que de 2 à 4 cycles.

**Incertitude.** L'intervalle 80 % couvre 79 à 92 % des moteurs de test, avec une largeur moyenne d'environ 60 cycles. Le niveau de couverture est correct, mais les intervalles sont larges.

**Décision.** Le seuil sur le quantile 10 % de la RUL prédite :
- réduit le coût de **37 à 49 %** par rapport à la maintenance à âge fixe ;
- capte 91 à 96 % du gain de l'oracle ;
- laisse au plus 0,4 % de pannes.

La maintenance corrective coûte 4 à 5 fois plus cher que l'âge fixe.

**Interprétation (SHAP).** Les variables les plus importantes sont, dans l'ordre :
1. l'indicateur de santé appris ;
2. l'âge du moteur en cycles ;
3. les **pentes sur 30 cycles** des capteurs suivants : Ps30 (s11), phi (s12), T50 (s4), vitesse du fan (s8), taux de dilution (s15).

C'est la tendance récente, plus que le niveau instantané, qui porte l'information. Ces capteurs sont les signatures connues d'une dégradation du compresseur haute pression.

## 5. Limites et suite
- **Données simulées** : il faudra valider sur des historiques réels, avec des censures, des maintenances partielles et des capteurs manquants. Le passage à un modèle de survie (Weibull, Cox) serait alors naturel.
- **Coûts** : ce sont des hypothèses. La sensibilité (FD001, FD003) montre que la politique fondée sur le quantile 10 % reste la moins chère des politiques réalistes pour un coût de panne de 2 à 32 fois celui d'une intervention, et que son avantage sur l'âge fixe grandit avec ce rapport.
- **Production** : il faudra suivre la dérive des capteurs (PSI par régime), recalibrer les quantiles (prédiction conforme) et revoir le seuil quand les coûts changent.
