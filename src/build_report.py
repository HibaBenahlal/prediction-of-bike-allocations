"""Build a 4-page academic PDF and a reproducible notebook from real run outputs."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "results"
FIGURES = REPORTS / "figures"


def build_pdf():
    data = json.loads((RESULTS / "synthese.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(RESULTS / "comparaison_modeles.csv")
    hourly = pd.read_csv(RESULTS / "erreurs_par_heure.csv")
    out = REPORTS / "rapport_academique.pdf"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Cover", parent=styles["Title"], alignment=TA_CENTER, fontSize=20, leading=25, textColor=colors.HexColor("#123047"), spaceAfter=14))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], alignment=TA_CENTER, fontSize=10, leading=14, textColor=colors.HexColor("#51616D"), spaceAfter=12))
    styles.add(ParagraphStyle(name="Caption", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#52616B"), spaceBefore=3, spaceAfter=7))
    styles["Heading1"].textColor = colors.HexColor("#176B87")
    styles["BodyText"].leading = 13
    doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=1.7*cm, leftMargin=1.7*cm, topMargin=1.5*cm, bottomMargin=1.5*cm)
    story = [Paragraph("Prévision de la demande horaire de vélos", styles["Cover"]),
             Paragraph("Mini-projet de Machine Learning — rapport académique", styles["Sub"]),
             Paragraph("1. Contexte et objectifs", styles["Heading1"]),
             Paragraph("L’objectif est d’estimer le nombre horaire de locations à partir du calendrier et des conditions météorologiques, puis de comparer les méthodes sur une période ultérieure. Le jeu Bike Sharing de l’UCI contient 17 389 observations horaires des années 2011 et 2012. La cible est <b>cnt</b>, somme des locations occasionnelles et des locations enregistrées.", styles["BodyText"]),
             Spacer(1, 8), Paragraph("2. Données et préparation", styles["Heading1"]),
             Paragraph(f"Après tri par date et heure, l’échantillon couvre {data['eda']['date_min']} à {data['eda']['date_max']}. Les données observées contiennent {sum(data['eda']['missing'].values())} valeurs manquantes et {data['eda']['duplicate_rows']} lignes dupliquées. Les variables <b>cnt</b>, <b>casual</b>, <b>registered</b> et l’identifiant <b>instant</b> sont exclues des entrées. L’heure et le jour de l’année sont représentés de manière cyclique; les variables calendaires catégorielles sont encodées dans le pipeline. Le pipeline apprend son prétraitement uniquement sur le train.", styles["BodyText"]),
             Image(str(FIGURES / "demande_temporelle.png"), width=16.5*cm, height=5.1*cm),
             Paragraph("Figure 1 — Demande moyenne quotidienne. Les fluctuations mêlent tendances de long terme, saisonnalité et variabilité journalière.", styles["Caption"]),
             PageBreak(), Paragraph("3. Protocole et modèles", styles["Heading1"]),
             Paragraph(f"La coupure suit l’ordre chronologique : {data['split']['train_rows']:,} heures initiales pour l’entraînement et {data['split']['test_rows']:,} heures terminales pour le test. Le train s’arrête à {data['split']['train_end']}; le test couvre {data['split']['test_start']} à {data['split']['test_end']}. Quatre modèles sont réglés avec TimeSeriesSplit à trois plis, sur le train seulement, en optimisant la RMSE. La baseline linéaire n’est pas réglée. Les résultats sur le test ne servent pas au choix du modèle : celui-ci s’appuie sur la RMSE de validation croisée.", styles["BodyText"]),
             Spacer(1, 8), Paragraph("La comparaison comprend la régression linéaire, Ridge, l’arbre de décision, Random Forest et Gradient Boosting. Tous partagent le même découpage et les mêmes variables d’entrée. Les critères de test sont MAE, RMSE et R².", styles["BodyText"]),
             Spacer(1, 8), Paragraph("4. Résultats", styles["Heading1"])]
    table_data = [["Modèle", "MAE", "RMSE", "R²", "RMSE CV"]]
    for _, row in scores.iterrows():
        table_data.append([row["Modèle"], f"{row.MAE:.2f}", f"{row.RMSE:.2f}", f"{row.R2:.3f}", f"{row.CV_RMSE:.2f}"])
    table = Table(table_data, colWidths=[5.4*cm, 2.1*cm, 2.1*cm, 2*cm, 2.3*cm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0,0),(-1,0), colors.HexColor("#176B87")), ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#CBD5DB")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EFF5F7")]),
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("PADDING",(0,0),(-1,-1),5)]))
    winner_cv = scores.set_index("Modèle").loc[data["winner"], "CV_RMSE"]
    story += [table, Spacer(1, 8), Paragraph(f"Le modèle retenu par validation croisée est <b>{data['winner']}</b> (RMSE CV {winner_cv:.2f}). Sur le test indépendant, il obtient MAE {scores.set_index('Modèle').loc[data['winner'],'MAE']:.2f}, RMSE {scores.set_index('Modèle').loc[data['winner'],'RMSE']:.2f} locations par heure et R² {scores.set_index('Modèle').loc[data['winner'],'R2']:.3f}. Ces résultats décrivent uniquement la période de test étudiée.", styles["BodyText"]),
        Image(str(FIGURES / "reel_vs_predit.png"), width=16.5*cm, height=5.5*cm),
        Paragraph("Figure 2 — Valeurs réelles et prédites dans les deux premières semaines du test.", styles["Caption"]), PageBreak(),
        Paragraph("5. Erreurs, interprétation et limites", styles["Heading1"]),
        Image(str(FIGURES / "mae_par_heure.png"), width=16.5*cm, height=6.0*cm),
        Paragraph("Figure 3 — MAE par heure sur le test pour le modèle retenu. Une forte erreur aux heures de pointe doit être lue conjointement au niveau de demande : une même erreur relative produit davantage de vélos d’écart quand la demande est élevée.", styles["Caption"])]
    peak = hourly.nlargest(3, "MAE").sort_values("hr")
    low = hourly.nsmallest(3, "MAE")
    story += [Paragraph(f"Les trois heures aux MAE les plus élevées sont {', '.join(f'{int(r.hr)} h ({r.MAE:.1f})' for r in peak.itertuples())}; les trois plus faibles sont {', '.join(f'{int(r.hr)} h ({r.MAE:.1f})' for r in low.itertuples())}. Le profil permet de repérer les plages horaires où une planification opérationnelle réclamerait le plus de prudence. Les figures de prédiction et la matrice horaire rendent visible l’écart entre périodes calmes et périodes de forte activité.", styles["BodyText"]),
        Spacer(1,8), Paragraph("Une limite pratique est centrale : la période test utilise les conditions météo effectivement observées. Au moment de prévoir une période future, seules des prévisions météorologiques seraient disponibles. L’évaluation ne mesure donc pas l’incertitude des prévisions météo et peut être optimiste pour un usage réellement prospectif. Deux années d’une seule ville limitent également l’analyse de la stabilité interannuelle et la transférabilité.", styles["BodyText"]),
        Paragraph("6. Conclusion", styles["Heading1"]),
        Paragraph(f"La comparaison chronologique fournit une mesure plus pertinente qu’une séparation aléatoire pour la question posée. Le choix final ({data['winner']}) repose sur la validation temporelle; les métriques test et les erreurs horaires précisent ensuite sa performance hors période d’apprentissage. Une prochaine expérience devrait rejouer tout le pipeline avec des prévisions météo archivées disponibles à la date de décision, puis évaluer plusieurs fenêtres de test glissantes.", styles["BodyText"]),
        Spacer(1, 8), Paragraph("Référence des données : Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. Licence CC BY 4.0.", styles["Caption"])]
    doc.build(story)
    return out


def build_notebook():
    import json as jsonlib
    cells = [
        {"cell_type":"markdown","metadata":{},"source":["# Prévision horaire de la demande de vélos\n","Notebook reproductible du mini-projet 04. Exécuter depuis la racine du projet.\n","La cible `cnt`, `casual`, `registered` et `instant` ne sont pas des variables d'entrée."]},
        {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["from src.forecast import load_data, make_features, run_experiment\n","import pandas as pd\n","df = load_data()\n","print(df.shape, df.dteday.min(), df.dteday.max())\n","display(df.describe(include='all').T)"]},
        {"cell_type":"markdown","metadata":{},"source":["## Analyse exploratoire\n","La demande est agrégée par jour pour visualiser l’évolution; le profil horaire aide à distinguer les heures creuses et de pointe. Les figures sont produites à partir du CSV local."]},
        {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["from src.forecast import save_eda\n","eda = save_eda(df)\n","print('Valeurs manquantes:', eda['missing'])\n","print('Doublons:', eda['duplicate_rows'])\n","from IPython.display import Image, display\n","display(Image('reports/figures/demande_temporelle.png'))\n","display(Image('reports/figures/profil_horaire.png'))\n","display(Image('reports/figures/correlations.png'))"]},
        {"cell_type":"markdown","metadata":{},"source":["## Entraînement et évaluation\n","L'entraînement exécute le protocole complet: séparation chronologique 80/20, TimeSeriesSplit sur le seul train, sélection par RMSE CV, puis évaluation des cinq modèles sur la période de test."]},
        {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["result = run_experiment()\n","display(pd.read_csv('reports/results/comparaison_modeles.csv'))\n","print('Modèle retenu par validation croisée:', result['winner'])\n","display(pd.read_csv('reports/results/erreurs_par_heure.csv'))"]},
        {"cell_type":"markdown","metadata":{},"source":["## Figures de résultats\n","Les scores sont rapportés sur la période test; les graphiques sont générés à chaque exécution du pipeline."]},
        {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":["display(Image('reports/figures/reel_vs_predit.png'))\n","display(Image('reports/figures/comparaison_rmse.png'))\n","display(Image('reports/figures/mae_par_heure.png'))"]}
    ]
    nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10+"}},"nbformat":4,"nbformat_minor":5}
    path=ROOT/"notebooks"/"prevision_velos.ipynb"; path.parent.mkdir(exist_ok=True)
    path.write_text(jsonlib.dumps(nb,ensure_ascii=False,indent=2),encoding="utf-8")
    return path


if __name__ == "__main__":
    print(build_pdf())
    print(build_notebook())
