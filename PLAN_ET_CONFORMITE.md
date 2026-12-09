# Plan d'exécution et conformité

## Plan

1. Lire les consignes et inventorier les données et fichiers existants.
2. Valider la structure, la qualité et la chronologie des données.
3. Définir les variables admissibles et le protocole de séparation chronologique.
4. Construire une analyse exploratoire et des visualisations interprétables.
5. Comparer la baseline linéaire à Ridge, arbre, Random Forest et Gradient Boosting ; régler les quatre derniers par validation TimeSeriesSplit sur le seul train.
6. Évaluer une fois sur les 20 % finaux, analyser les erreurs par heure, sauvegarder les artefacts et rendre la prédiction réutilisable.
7. Documenter les résultats réels, les limites, les commandes, et fournir le rapport académique et la présentation.
8. Exécuter les tests disponibles et vérifier les fichiers exportés.

## Matrice de conformité du PDF

| Exigence | Réponse / preuve |
|---|---|
| Utiliser `hour.csv`, analyser météo, calendrier et demande, trier date/heure | `src/forecast.py`: `load_data`, `make_features`; EDA dans `reports/figures/` |
| Découpage chronologique 80/20 | `run_experiment`; indices et bornes dans `reports/results/synthese.json` |
| Exclure `cnt`, `casual`, `registered`, `instant` | Contrat des variables et test `test_target_leakage_columns_excluded` |
| Cinq régressions prescrites | Linéaire, Ridge, arbre, Random Forest, Gradient Boosting |
| Régler quatre modèles par TimeSeriesSplit sur train | `GridSearchCV` avec trois plis chronologiques et RMSE; baseline linéaire non réglée |
| Mesurer MAE, RMSE, R² sur le test | `comparaison_modeles.csv`, test utilisé une seule fois après réglage |
| Analyser selon l'heure et discuter pointes/météo future | `erreurs_par_heure.csv`, figure horaire et rapport |
| Évolution temporelle et profil moyen horaire | `demande_temporelle.png`, `profil_horaire.png` |
| Réel vs prédit sur une période du test | `reel_vs_predit.png` |
| Comparaison RMSE et erreurs horaires | `comparaison_rmse.png`, `mae_par_heure.png` |
| Code reproductible et documenté | `src/forecast.py`, `requirements.txt`, graine 42 |
| Rapport 3 à 5 pages | `reports/rapport_academique.pdf` |
| Présentation 8 à 10 minutes | `reports/presentation_soutenance.pptx` |
| Vérification automatisée | `tests/test_forecast.py`; état d'exécution noté dans README |
