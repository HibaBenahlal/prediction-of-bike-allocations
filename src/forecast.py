"""Reproducible chronological experiments for hourly bicycle demand."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "hour.csv"
OUTPUT = ROOT / "reports"
FIGURES = OUTPUT / "figures"
RESULTS = OUTPUT / "results"
MODELS = ROOT / "models"
SEED = 42

CATEGORICAL = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
NUMERIC = ["temp", "atemp", "hum", "windspeed", "trend_days", "hour_sin", "hour_cos", "year_day_sin", "year_day_cos"]
FEATURES = CATEGORICAL + NUMERIC


def load_data(path: Path = DATA) -> pd.DataFrame:
    """Load, validate and chronologically sort the UCI hourly dataset."""
    df = pd.read_csv(path, parse_dates=["dteday"])
    required = {"dteday", "cnt", "casual", "registered", "instant", *CATEGORICAL, "temp", "atemp", "hum", "windspeed"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Colonnes attendues absentes : {sorted(missing)}")
    if df["cnt"].isna().any():
        raise ValueError("La cible cnt contient des valeurs manquantes.")
    df = df.sort_values(["dteday", "hr"], kind="stable").reset_index(drop=True)
    if df.duplicated(["dteday", "hr"]).any():
        raise ValueError("La clé date-heure contient des doublons.")
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create predictors using only calendar fields and contemporaneous weather."""
    date = pd.to_datetime(df["dteday"])
    hour = df["hr"].astype(float)
    day_of_year = date.dt.dayofyear.astype(float)
    x = df[CATEGORICAL + ["temp", "atemp", "hum", "windspeed"]].copy()
    # Fixed reference keeps inference values on the same scale as training.
    x["trend_days"] = (date - pd.Timestamp("2011-01-01")).dt.total_seconds() / 86400
    x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    x["year_day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    x["year_day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return x[FEATURES]


def build_pipeline(model, scale_numeric: bool = False) -> Pipeline:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    prep = ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                   ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("numeric", Pipeline(numeric_steps), NUMERIC),
    ])
    return Pipeline([("preprocess", prep), ("model", model)])


def metrics(y, pred) -> dict:
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred))}


def save_eda(df: pd.DataFrame) -> dict:
    FIGURES.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 4))
    daily = df.assign(date=df.dteday.dt.date).groupby("date").cnt.mean()
    ax.plot(pd.to_datetime(daily.index), daily.values, linewidth=.7, color="#176B87")
    ax.set(title="Demande horaire moyenne par jour", xlabel="Date", ylabel="Locations / heure (moyenne journalière)")
    fig.tight_layout(); fig.savefig(FIGURES / "demande_temporelle.png", dpi=180); plt.close(fig)
    profile = df.groupby("hr").cnt.agg(["mean", "median"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(profile.index, profile["mean"], marker="o", color="#176B87", label="Moyenne")
    ax.plot(profile.index, profile["median"], marker=".", color="#E07A5F", label="Médiane")
    ax.set(xticks=range(24), title="Profil de demande selon l'heure", xlabel="Heure", ylabel="Locations")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "profil_horaire.png", dpi=180); plt.close(fig)
    corr = df[["cnt", "temp", "atemp", "hum", "windspeed", "hr"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right"); ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Corrélation de Pearson"); ax.set_title("Corrélations descriptives")
    fig.tight_layout(); fig.savefig(FIGURES / "correlations.png", dpi=180); plt.close(fig)
    return {"rows": len(df), "columns": list(df.columns), "missing": df.isna().sum().to_dict(),
            "duplicate_rows": int(df.duplicated().sum()), "date_min": str(df.dteday.min().date()),
            "date_max": str(df.dteday.max().date()), "target_mean": float(df.cnt.mean()),
            "target_median": float(df.cnt.median()), "target_std": float(df.cnt.std()),
            "target_min": int(df.cnt.min()), "target_max": int(df.cnt.max()),
            "hourly_profile": profile.reset_index().to_dict(orient="records"),
            "weather_target_correlation": corr.cnt.drop("cnt").to_dict()}


def run_experiment(data_path: Path = DATA) -> dict:
    OUTPUT.mkdir(exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True); MODELS.mkdir(exist_ok=True)
    df = load_data(data_path)
    eda = save_eda(df)
    X = make_features(df)
    y = df.cnt.astype(float)
    cut = int(len(df) * .8)
    X_train, X_test, y_train, y_test = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    test_meta = df.iloc[cut:][["dteday", "hr", "cnt"]].reset_index(drop=True)
    train_end = df.iloc[cut - 1]
    cv = TimeSeriesSplit(n_splits=3)
    specs = {
        "Régression linéaire (baseline)": (build_pipeline(LinearRegression(), True), None),
        "Ridge": (build_pipeline(Ridge()), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "Arbre de décision": (build_pipeline(DecisionTreeRegressor(random_state=SEED)),
                              {"model__max_depth": [8, 16, None], "model__min_samples_leaf": [1, 5]}),
        "Random Forest": (build_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=1)),
                          {"model__n_estimators": [10, 25], "model__max_depth": [4, 6]}),
        "Gradient Boosting": (build_pipeline(GradientBoostingRegressor(random_state=SEED)),
                              {"model__n_estimators": [30, 60], "model__learning_rate": [0.05, 0.1]}),
    }
    rows, predictions, fitted = [], {}, {}
    for name, (pipe, grid) in specs.items():
        if grid is None:
            best = pipe.fit(X_train, y_train); params = {}
            cv_rmse = float(-cross_val_score(pipe, X_train, y_train, scoring="neg_root_mean_squared_error",
                                             cv=cv, n_jobs=1).mean())
        else:
            search = GridSearchCV(pipe, grid, scoring="neg_root_mean_squared_error", cv=cv,
                                  n_jobs=1, refit=True, error_score="raise")
            search.fit(X_train, y_train)
            best, params = search.best_estimator_, search.best_params_
            cv_rmse = float(-search.best_score_)
        pred = best.predict(X_test)
        predictions[name] = pred
        fitted[name] = best
        rows.append({"Modèle": name, **metrics(y_test, pred), "CV_RMSE": cv_rmse,
                     "Paramètres retenus": json.dumps(params, ensure_ascii=False)})
        print(f"Modèle terminé : {name} (RMSE CV={cv_rmse:.2f})", flush=True)
    scores = pd.DataFrame(rows).sort_values("CV_RMSE").reset_index(drop=True)
    scores.to_csv(RESULTS / "comparaison_modeles.csv", index=False)
    winner = str(scores.iloc[0]["Modèle"])
    final_model = fitted[winner]
    joblib.dump(final_model, MODELS / "modele_final.joblib")
    (MODELS / "metadata.json").write_text(json.dumps({"model": winner, "features": FEATURES,
        "target": "cnt", "excluded": ["instant", "casual", "registered", "cnt"],
        "split_index": cut, "test_start": test_meta.dteday.iloc[0].date().isoformat() + f" {int(test_meta.hr.iloc[0]):02d}:00",
        "test_end": test_meta.dteday.iloc[-1].date().isoformat() + f" {int(test_meta.hr.iloc[-1]):02d}:00", "seed": SEED}, ensure_ascii=False, indent=2), encoding="utf-8")
    best_pred = predictions[winner]
    pred_frame = test_meta.copy(); pred_frame["prediction"] = best_pred
    pred_frame["error"] = pred_frame.prediction - pred_frame.cnt
    pred_frame.to_csv(RESULTS / "predictions_test.csv", index=False)
    by_hour = pred_frame.assign(abs_error=lambda d: (d.prediction-d.cnt).abs(),
                                squared_error=lambda d: (d.prediction-d.cnt)**2).groupby("hr").agg(
                                    MAE=("abs_error", "mean"), RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
                                    demande_moyenne=("cnt", "mean"), n=("cnt", "size")).reset_index()
    by_hour.to_csv(RESULTS / "erreurs_par_heure.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    n = min(24*14, len(test_meta)); t = test_meta.dteday.iloc[:n] + pd.to_timedelta(test_meta.hr.iloc[:n], unit="h")
    ax.plot(t, y_test.iloc[:n], label="Réel", lw=1, color="#22223B")
    ax.plot(t, best_pred[:n], label="Prédit", lw=1, color="#E07A5F")
    ax.set(title=f"Valeurs réelles et prédites sur les {n} premières heures du test — {winner}", xlabel="Date", ylabel="Locations / heure")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "reel_vs_predit.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(scores["Modèle"], scores.RMSE, color="#176B87")
    ax.set(title="RMSE sur le test chronologique", ylabel="RMSE (locations / heure)"); ax.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(FIGURES / "comparaison_rmse.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(by_hour.hr, by_hour.MAE, color="#E07A5F")
    ax.set(xticks=range(24), title=f"Erreur absolue moyenne par heure — {winner}", xlabel="Heure", ylabel="MAE (locations / heure)")
    fig.tight_layout(); fig.savefig(FIGURES / "mae_par_heure.png", dpi=180); plt.close(fig)
    report = {"eda": eda, "split": {"train_rows": cut, "test_rows": len(df)-cut,
        "train_end": train_end.dteday.date().isoformat() + f" {int(train_end.hr):02d}:00",
        "test_start": test_meta.dteday.iloc[0].date().isoformat() + f" {int(test_meta.hr.iloc[0]):02d}:00",
        "test_end": df.dteday.iloc[-1].date().isoformat() + f" {int(df.hr.iloc[-1]):02d}:00"}, "scores": rows, "winner": winner,
        "best_params": json.loads(scores.set_index("Modèle").loc[winner, "Paramètres retenus"]),
        "hourly_errors": by_hour.to_dict(orient="records"), "cv": "TimeSeriesSplit(n_splits=3)",
        "cv_selection_metric": "RMSE (choix du modèle sur les plis train; test réservé au rapport final)",
        "seed": SEED, "features": FEATURES}
    (RESULTS / "synthese.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def predict_new(rows: pd.DataFrame, model_path: Path = MODELS / "modele_final.joblib") -> np.ndarray:
    """Predict from new rows containing dteday, hr, calendar and weather fields."""
    if "cnt" in rows or "casual" in rows or "registered" in rows:
        raise ValueError("Les colonnes de cible ou dérivées de la cible sont interdites en entrée.")
    needed = {"dteday", "hr", *CATEGORICAL, "temp", "atemp", "hum", "windspeed"}
    missing = needed.difference(rows.columns)
    if missing:
        raise ValueError(f"Variables d'entrée manquantes : {sorted(missing)}")
    return joblib.load(model_path).predict(make_features(rows))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    result = run_experiment()
    print(json.dumps({"winner": result["winner"], "scores": result["scores"], "split": result["split"]}, ensure_ascii=False, indent=2))
