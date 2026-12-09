
# Prévision de la demande horaire de vélos

Projet du mini-projet 04 de l'INSEA : prévoir `cnt`, le nombre total de locations par heure, à partir du calendrier et de la météo du jeu UCI Bike Sharing.

## Question et données

Le jeu contient 17 379 observations horaires, du 1er janvier 2011 au 31 décembre 2012. Le fichier local `hour.csv` est conservé tel quel. La cible est `cnt`. La séparation temporelle respecte strictement les 80 % premières lignes pour l'entraînement et les 20 % finales pour le test.

Les variables `cnt`, `casual`, `registered` et `instant` ne sont jamais des prédicteurs. `casual` et `registered` sont des composantes directes de la cible, et `instant` est un identifiant. La date est transformée en tendance calendaire à origine fixe; l'heure et le jour de l'année reçoivent des composantes cycliques. L'heure, le mois, la saison, le jour de semaine, les indicateurs calendrier et le temps météo restent disponibles. Les colonnes catégorielles sont encodées dans le pipeline, inconnu à l'entraînement étant toléré.

## Méthode

Une régression linéaire sert de baseline. Ridge, arbre de décision, Random Forest et Gradient Boosting sont réglés au moyen de `TimeSeriesSplit` à trois plis sur le seul ensemble train, en minimisant la RMSE. Après sélection, chaque candidat est comparé une seule fois sur le bloc test chronologique avec MAE, RMSE et R². Le choix final suit la RMSE de validation croisée, avec les autres métriques et l'erreur par heure comme éléments de discussion.

La météo de la période future est ici prise dans les observations réelles. C'est une hypothèse de disponibilité, pas une prévision météo. En exploitation, les valeurs réelles doivent être remplacées par des prévisions météo connues à l'heure de la décision; leurs erreurs ajouteraient une incertitude absente de ce protocole. Le découpage temporel réduit le risque de fuite entre périodes, mais deux années historiques ne garantissent pas la généralisation à d'autres villes, changements de flotte ou changements structurels.

## Installation et exécution

Python 3.10 ou ultérieur recommandé.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.forecast
python -m pytest -q
```

L'entraînement utilise plusieurs recherches de grille et peut prendre quelques minutes selon le processeur. Les résultats sont produits par exécution dans `reports/results/`, les figures dans `reports/figures/` et le pipeline final dans `models/modele_final.joblib`.

Pour charger le modèle et prédire, un nouveau tableau doit fournir `dteday`, `hr`, `season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum` et `windspeed` :

```python
import pandas as pd
from src.forecast import predict_new

rows = pd.read_csv("nouvelles_heures.csv", parse_dates=["dteday"])
predictions = predict_new(rows)
```

Les prédictions du modèle sont continues; les valeurs négatives, si présentes, ne sont pas tronquées silencieusement.

## Résultats et livrables

Les résultats expérimentaux et les hyperparamètres retenus sont consignés dans `reports/results/comparaison_modeles.csv` et `synthese.json`. Les prédictions détaillées sont dans `predictions_test.csv`; les erreurs horaires dans `erreurs_par_heure.csv`. Les valeurs finales seront à lire à partir de ces fichiers générés par l'expérience, et non à supposer avant exécution.

Le plan, la matrice de conformité et la discussion des choix figurent dans `PLAN_ET_CONFORMITE.md`. Le rapport et le support de soutenance sont sous `reports/`.

## Structure

```text
src/forecast.py                 préparation, entraînement, évaluation, prédiction
tests/test_forecast.py          contrôles de données, fuite, pipeline et entrées
models/                         pipeline final et métadonnées (générés)
reports/figures/                graphiques d'EDA et d'évaluation (générés)
reports/results/                scores, prédictions, erreurs (générés)
PLAN_ET_CONFORMITE.md           plan et matrice des exigences du PDF
```

Voir aussi `reports/rapport_academique.pdf` pour le compte rendu et `reports/presentation_soutenance.pptx` pour la soutenance.
