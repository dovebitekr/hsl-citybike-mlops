import argparse
import io
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Dict, List, Tuple

import lightgbm as lgb
import matplotlib
from minio import Minio
import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from hsl_citybike.config import (
    DATA_BUCKET,
    EXPERIMENT_NAME,
    MINIO_ACCESS_KEY,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    TARGET_COL,
)
from hsl_citybike.data.ingest import get_minio_client
from hsl_citybike.data.preprocess import FEATURE_COLUMNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

CATEGORICAL_FEATURES = ["dep_station_id", "ret_station_id"]


def configure_mlflow() -> None:
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", f"http://{MINIO_ENDPOINT}")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", MINIO_ACCESS_KEY)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", MINIO_SECRET_KEY)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def load_months_from_minio(client: Minio, year: int, months: List[int]) -> pd.DataFrame:
    frames = []
    for month in months:
        object_name = f"processed/trips/{year}-{month:02d}.parquet"
        obj = client.get_object(DATA_BUCKET, object_name)
        try:
            data = obj.read()
        finally:
            obj.close()
            obj.release_conn()
        frames.append(pd.read_parquet(io.BytesIO(data)))
    return pd.concat(frames, ignore_index=True)


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def run_ridge_baseline(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
) -> Dict[str, float]:
    num_features = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    with mlflow.start_run(run_name="baseline-ridge", nested=True):
        pipeline = make_pipeline(preprocessor, Ridge(alpha=1.0))
        pipeline.fit(train_x, train_y)
        preds = pipeline.predict(val_x)
        metrics = evaluate_predictions(val_y, preds)
        mlflow.log_param("model_type", "ridge")
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        logger.info("Baseline Ridge val metrics: %s", metrics)
        return metrics

def run_hpo(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    val_x: pd.DataFrame,
    val_y: pd.Series,
    n_trials: int,
) -> Tuple[optuna.Study, Dict[str, object]]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "verbosity": -1,
            "random_state": 42,
            "n_estimators": 500,
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "max_depth": trial.suggest_int("max_depth", 5, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
        }

        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            model = lgb.LGBMRegressor(**params)
            model.fit(
                train_x,
                train_y,
                eval_set=[(val_x, val_y)],
                categorical_feature=CATEGORICAL_FEATURES,
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            best_iter = model.best_iteration_ or params["n_estimators"]
            trial.set_user_attr("best_iteration", int(best_iter))
            preds = model.predict(val_x)
            metrics = evaluate_predictions(val_y, preds)
            mlflow.log_params(params)
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
            return metrics["rmse"]

    sampler = optuna.samplers.TPESampler(seed=42, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    logger.info("Best trial RMSE: %.2f with params: %s", study.best_value, study.best_params)
    return study, study.best_params


def log_importance_artifact(scores: Dict[str, float], title: str, filename_stem: str) -> None:
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_items][::-1]
    values = [float(item[1]) for item in sorted_items][::-1]

    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / f"{filename_stem}.json"
        png_path = Path(tmpdir) / f"{filename_stem}.png"

        json_path.write_text(json.dumps(dict(sorted_items), indent=2), encoding="utf-8")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(labels, values)
        ax.set_title(title)
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(png_path, dpi=150)
        plt.close(fig)

        mlflow.log_artifact(str(json_path), artifact_path="analysis")
        mlflow.log_artifact(str(png_path), artifact_path="analysis")
    logger.info("Logged %s JSON and PNG to MLflow", filename_stem)


def promote_to_production(client: MlflowClient, model_name: str, new_version: str) -> None:
    existing = client.search_model_versions(
        filter_string=f"name='{model_name}' and tag.stage='Production'"
    )
    client.set_model_version_tag(model_name, new_version, "stage", "Production")
    for mv in existing:
        if mv.version != new_version:
            client.set_model_version_tag(model_name, mv.version, "stage", "Archived")
    logger.info("Promoted %s version %s to Production", model_name, new_version)


def log_reference_dataset(
    test_x: pd.DataFrame, test_y: pd.Series, test_preds: np.ndarray
) -> None:
    ref_df = test_x.copy()
    ref_df[TARGET_COL] = test_y.to_numpy()
    ref_df["prediction"] = test_preds

    with tempfile.TemporaryDirectory() as tmpdir:
        ref_path = Path(tmpdir) / "reference.parquet"
        ref_df.to_parquet(ref_path, index=False, engine="pyarrow")
        mlflow.log_artifact(str(ref_path))
    logger.info("Logged reference.parquet (%d rows) to MLflow", len(ref_df))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and register LightGBM duration model")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--train-months", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    parser.add_argument("--val-months", type=int, nargs="+", default=[9])
    parser.add_argument("--test-months", type=int, nargs="+", default=[10])
    parser.add_argument("--n-trials", type=int, default=25)
    args = parser.parse_args()

    configure_mlflow()
    train_set = set(args.train_months)
    val_set = set(args.val_months)
    test_set = set(args.test_months)
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("Train validation and test months must be disjoint")

    minio_client = get_minio_client()

    train_df = load_months_from_minio(minio_client, args.year, args.train_months)
    val_df = load_months_from_minio(minio_client, args.year, args.val_months)
    test_df = load_months_from_minio(minio_client, args.year, args.test_months)
    logger.info(
        "Loaded splits train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df)
    )

    train_x, train_y = train_df[FEATURE_COLUMNS], train_df[TARGET_COL]
    val_x, val_y = val_df[FEATURE_COLUMNS], val_df[TARGET_COL]
    test_x, test_y = test_df[FEATURE_COLUMNS], test_df[TARGET_COL]

    with mlflow.start_run(run_name=f"lgbm-hpo-{args.year}") as parent_run:
        run_ridge_baseline(train_x, train_y, val_x, val_y)

        study, best_params = run_hpo(train_x, train_y, val_x, val_y, n_trials=args.n_trials)
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if len(completed) >= 2:
            evaluator = optuna.importance.FanovaImportanceEvaluator(seed=42)
            param_imp = optuna.importance.get_param_importances(study, evaluator=evaluator)
            log_importance_artifact(
                param_imp, "Optuna Hyperparameter Importance", "param_importance"
            )

        # Fit final model on train plus val using best hyperparameters
        full_train_x = pd.concat([train_x, val_x], ignore_index=True)
        full_train_y = pd.concat([train_y, val_y], ignore_index=True)

        best_n_estimators = int(study.best_trial.user_attrs.get("best_iteration", 300))

        final_params = {
            "objective": "regression",
            "metric": "rmse",
            "verbosity": -1,
            "random_state": 42,
            "n_estimators": best_n_estimators,
            "subsample_freq": 1,
            **best_params,
        }
        final_model = lgb.LGBMRegressor(**final_params)
        final_model.fit(full_train_x, full_train_y, categorical_feature=CATEGORICAL_FEATURES)

        gain_imp = final_model.booster_.feature_importance(importance_type="gain")
        total_gain = float(np.sum(gain_imp)) or 1.0
        feature_imp = {
            col: float(val / total_gain) for col, val in zip(FEATURE_COLUMNS, gain_imp)
        }
        log_importance_artifact(
            feature_imp, "LightGBM Feature Importance (Gain)", "feature_importance"
        )

        test_preds = final_model.predict(test_x)
        test_metrics = evaluate_predictions(test_y, test_preds)
        logger.info("Test metrics on %d-%s: %s", args.year, args.test_months, test_metrics)

        mlflow.log_params(final_params)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        sample_x = full_train_x.head(5)
        signature = infer_signature(sample_x, final_model.predict(sample_x))
        model_info = mlflow.lightgbm.log_model(
            final_model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            signature=signature,
        )
        logger.info("Logged model URI: %s", model_info.model_uri)
        log_reference_dataset(test_x, test_y, test_preds)

        mlflow_client = MlflowClient()
        versions = mlflow_client.search_model_versions(
            filter_string=f"name='{REGISTERED_MODEL_NAME}' and run_id='{parent_run.info.run_id}'"
        )
        latest_mv = max(versions, key=lambda v: int(v.version))
        promote_to_production(mlflow_client, REGISTERED_MODEL_NAME, latest_mv.version)


if __name__ == "__main__":
    main()