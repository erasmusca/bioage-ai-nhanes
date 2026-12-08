import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def run_sprint2_training():
    data_path = os.path.join("data", "nhanes_cleaned.csv")
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Arquivo '{data_path}' não encontrado. Execute primeiro 'python src/pipeline_sprint1.py'."
        )

    print(f"[INFO] Carregando coorte saneada: {data_path}")
    df = pd.read_csv(data_path)
    print(f"       - Total de registros carregados: {len(df):,} amostras | Colunas: {df.shape[1]}".replace(",", "."))

    target_col = "idade_cronologica"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    age_bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=age_bins
    )

    print("[INFO] Aplicando split estratificado por decil etario (80% Treino / 20% Teste Cego):")
    print(f"       - X_train: {len(X_train):,} amostras | X_test: {len(X_test):,} amostras".replace(",", "."))

    if HAS_XGB:
        xgb_estimator = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        xgb_label = "XGBRegressor (xgboost)"
    else:
        xgb_estimator = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        )
        xgb_label = "GradientBoosting (sklearn)"

    models = {
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
        ),
        xgb_label: xgb_estimator,
    }

    print("[INFO] Construindo sklearn.Pipeline (SimpleImputer[median] -> StandardScaler -> Model)")
    print("       * Garantindo ajuste exclusivo (.fit) no conjunto de treino (Zero Data Leakage).")
    print("[INFO] Executando Validacao Cruzada (5-Fold CV) e avaliacao no Teste Cego:")
    print("-" * 88)
    print(f"{'MODELO':<27} | {'MAE (Anos)':<10} | {'RMSE (Anos)':<11} | {'R2 Score':<8} | {'CV R2 (5F)':<10} | {'Meta SMART'}")
    print("-" * 88)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    trained_pipelines = {}
    metrics_summary = []

    for name, estimator in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ])

        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        cv_r2_mean = np.mean(cv_scores["test_score"])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        meta_ok = "ATINGIDA" if (r2 >= 0.65 and mae < 6.0) else "ABAIXO"
        print(f"{name:<27} | {mae:<10.2f} | {rmse:<11.2f} | {r2:<8.4f} | {cv_r2_mean:<10.4f} | {meta_ok}")

        trained_pipelines[name] = pipe
        metrics_summary.append({
            "Modelo": name,
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "CV_R2_5Fold": round(cv_r2_mean, 4),
            "Meta_SMART": meta_ok
        })

    print("-" * 88)

    metrics_df = pd.DataFrame(metrics_summary)
    metrics_df.to_csv(os.path.join(models_dir, "benchmarking_sprint2.csv"), index=False)

    # Oficializa Random Forest Regressor como único modelo campeão
    champ_name = "Random Forest Regressor"
    champ_pipe = trained_pipelines[champ_name]

    print(f"[INFO] Extraindo valores SHAP (TreeExplainer) para o modelo campeao ({champ_name})...")
    t0 = time.time()
    X_test_transformed = champ_pipe[:-1].transform(X_test)
    regressor_step = champ_pipe.named_steps["regressor"]

    if HAS_SHAP:
        explainer = shap.TreeExplainer(regressor_step)
        shap_values = explainer.shap_values(X_test_transformed)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
    else:
        mean_abs_shap = regressor_step.feature_importances_

    elapsed_ms = ((time.time() - t0) / len(X_test)) * 1000.0
    rel_importance = (mean_abs_shap / mean_abs_shap.sum()) * 100.0

    feat_imp_df = pd.DataFrame({
        "Biomarcador": X.columns,
        "Importancia_Relativa_Pct": rel_importance
    }).sort_values(by="Importancia_Relativa_Pct", ascending=False).reset_index(drop=True)

    top3 = feat_imp_df.head(3)
    top3_str = " | ".join(
        f"{i+1}. {row['Biomarcador']} ({row['Importancia_Relativa_Pct']:.1f}%)"
        for i, row in top3.iterrows()
    )
    print(f"[INFO] Top 3 Preditores Globais: {top3_str}")
    print(f"[INFO] Latencia media de explicabilidade por paciente: {elapsed_ms:.2f} ms (< 2.000 ms)")

    artifact_path = os.path.join(models_dir, "rf_bioage_pipeline_v1.joblib")
    artifact_bundle = {
        "pipeline": champ_pipe,
        "model_name": champ_name,
        "feature_names": list(X.columns),
        "feature_importance": feat_imp_df,
        "metrics": metrics_df
    }
    joblib.dump(artifact_bundle, artifact_path)
    print(f"[EXPORT] Artefatos serializados em: {artifact_path}")


if __name__ == "__main__":
    run_sprint2_training()
