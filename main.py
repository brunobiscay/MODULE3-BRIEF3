import mlflow
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

from modules.preprocess import preprocessing, split

# ======================================================
# CONFIG
# ======================================================

URL_API = "http://127.0.0.1:8000/personnes"
TARGET_COL = "compte.credit.montant_pret"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT = "nn-feature-selection"

# ======================================================
# MLflow setup
# ======================================================

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

# ======================================================
# Modèle NN
# ======================================================


def create_nn_model(input_dim: int):
    model = Sequential(
        [
            Dense(64, activation="relu", input_dim=input_dim),
            Dense(32, activation="relu"),
            Dense(1),  # régression
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


# ======================================================
# Scénarios de sélection de features
# ======================================================

FEATURE_RUNS = [
    {
        "run_name": "ALL_FEATURES",
        "strategy": "all",
    },
    {
        "run_name": "BUSINESS_3_FEATURES",
        "strategy": "business",
    },
    {
        "run_name": "SELECT_KBEST_7",
        "strategy": "kbest",
        "k": 7,
    },
    {
        "run_name": "RF_IMPORTANCE_7",
        "strategy": "rf",
        "k": 7,
    },
]

# ======================================================
# MAIN
# ======================================================


def main():

    # ---------- Chargement des données ----------
    response = requests.get(URL_API)
    response.raise_for_status()

    df = pd.DataFrame(response.json())

    print("✅ Colonnes reçues depuis l'API :")
    print(df.columns.tolist())

    # ---------- Boucle des runs ----------
    for cfg in FEATURE_RUNS:
        with mlflow.start_run(run_name=cfg["run_name"]):
            mlflow.log_param("feature_strategy", cfg["strategy"])
            if "k" in cfg:
                mlflow.log_param("k_features", cfg["k"])

            # ---------- Preprocessing ----------
            # X, y = preprocessing(
            #   df,
            #    target_col=TARGET_COL,
            #    strategy=cfg["strategy"],
            #    k=cfg.get("k"),
            # )

            X, y, preprocessor, feature_names = preprocessing(
                df=df,
                target_col=TARGET_COL,
                training=True,
                feature_strategy=cfg["strategy"],
                k_features=cfg.get("k", None),
            )
            X_train, X_test, y_train, y_test = split(X, y)

            # =============================================
            # DATASET STATS (MLflow)
            # =============================================

            mlflow.log_metric("n_train_samples", X_train.shape[0])
            mlflow.log_metric("n_test_samples", X_test.shape[0])
            mlflow.log_metric("n_features", X_train.shape[1])

            mlflow.log_metric("target_mean", float(np.mean(y_train)))
            mlflow.log_metric("target_std", float(np.std(y_train)))
            mlflow.log_metric("target_min", float(np.min(y_train)))
            mlflow.log_metric("target_max", float(np.max(y_train)))

            # =============================================
            # MODEL
            # =============================================

            model = create_nn_model(X_train.shape[1])

            early_stopping = EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )

            # Log params modèle
            mlflow.log_param("model_type", "NeuralNetwork")
            mlflow.log_param("layers", "64-32-1")
            mlflow.log_param("activation", "relu")
            mlflow.log_param("optimizer", "adam")
            mlflow.log_param("early_stopping_patience", 10)

            history = model.fit(
                X_train,
                y_train,
                validation_split=0.2,
                epochs=200,
                batch_size=32,
                callbacks=[early_stopping],
                verbose=0,
            )

            # =============================================
            # PREDICTIONS
            # =============================================

            y_pred = model.predict(X_test).ravel()

            # =============================================
            # METRICS MODEL
            # =============================================

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

            mlflow.log_metric("mae", mae)
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)

            mlflow.log_metric("mae_over_mean_target", mae / np.mean(y_test))

            # =============================================
            # BASELINE (moyenne)
            # =============================================

            baseline_pred = np.full_like(y_test, fill_value=np.mean(y_train))

            baseline_mae = mean_absolute_error(y_test, baseline_pred)
            baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

            mlflow.log_metric("baseline_mae", baseline_mae)
            mlflow.log_metric("baseline_rmse", baseline_rmse)

            # =============================================
            # TRAINING INFO
            # =============================================

            mlflow.log_metric("n_epochs_trained", len(history.history["loss"]))

            mlflow.log_metric("final_train_loss", history.history["loss"][-1])

            mlflow.log_metric("final_val_loss", history.history["val_loss"][-1])

            # Sauvegarde modèle
            mlflow.keras.log_model(model, artifact_path="model")


if __name__ == "__main__":
    main()
