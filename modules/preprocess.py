"""
PREPROCESSING
- Flatten des champs JSON (ex: "compte")
- Création des colonnes absentes (Option C)
- Déduplication intelligente (nom, prenom, age)
- Conservation de la ligne la plus complète
- Checks
- Pipeline sklearn (numérique + catégoriel)
- Sélection de features (all / business / kbest / rf)
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ======================================================
# CONFIG COLONNES
# ======================================================
""" Selon COPILOTE
ID_COLS = ["nom", "prenom", "age"]

NUM_COLS = ["age", "compte.credit.montant_pret"]

CAT_COLS = ["sexe", "nationalite_francaise", "profil", "situation"]

BUSINESS_NUM_COLS = ["age"]
BUSINESS_CAT_COLS = ["profil"]
"""

ID_COLS = ["nom", "prenom", "age"]


NUM_COLS = [
    "age",
    "profil.taille",
    "profil.poids",
    "situation.revenu_estime_mois",
    "situation.nombre_enfants",
    "situation.quotient_caf",
    "compte.credit.loyer_mensuel",
    # "compte.credit.montant_pret",
    "compte.credit.historique_credits",
    "compte.score_credit",
    "compte.risque_personnel",
]


CAT_COLS = [
    "sexe",
    "nationalite_francaise",
    "profil.taille",
    "profil.poids",
    "profil.smoker",
    "profil.sport_licence",
    "situation.niveau_etude",
    "situation.situation_familiale",
    "situation.region",
    "situation.statut_professionnel",
    "compte.date_creation_compte",
]


BUSINESS_NUM_COLS = [
    "age",
    "situation.revenu_estime_mois",
    # "compte.credit.montant_pret",
]
BUSINESS_CAT_COLS = ["situation.niveau_etude"]


# ======================================================
# UTILS
# ======================================================


def split(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def _deduplicate_keep_most_complete(df: pd.DataFrame) -> pd.DataFrame:
    """
    Déduplication sur (nom, prenom, age)
    → conservation de la ligne la plus complète
    """
    df = df.copy()
    df["_completeness_score"] = df.notna().sum(axis=1)

    df = (
        df.sort_values("_completeness_score", ascending=False)
        .drop_duplicates(subset=ID_COLS, keep="first")
        .drop(columns="_completeness_score")
    )
    return df


def _build_preprocessor(num_cols, cat_cols):
    num_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [("num", num_pipeline, num_cols), ("cat", cat_pipeline, cat_cols)]
    )


# ======================================================
# PREPROCESSING PRINCIPAL
# ======================================================


def preprocessing(
    df: pd.DataFrame,
    target_col: str,
    training: bool = True,
    feature_strategy: str = "all",
    k_features: int = 7,
):
    """
    feature_strategy:
        - all
        - business
        - kbest
        - rf
    """

    # --------------------------------------------------
    # COPIE DÉFENSIVE
    # --------------------------------------------------
    df = df.copy()

    # --------------------------------------------------
    # FLATTEN JSON (ex: colonne "compte")
    # Inutile desormais car le flatten est géré par l'API
    # --------------------------------------------------
    if "compte" in df.columns:
        compte_df = pd.json_normalize(df["compte"])
        compte_df.columns = [f"compte.{c}" for c in compte_df.columns]

        df = pd.concat([df.drop(columns=["compte"]), compte_df], axis=1)

    # --------------------------------------------------
    # CRÉATION DES COLONNES ABSENTES (NaN)
    # --------------------------------------------------
    expected_cols = set(ID_COLS + NUM_COLS + CAT_COLS + [target_col])

    missing_cols = []
    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan
            missing_cols.append(col)

    if missing_cols:
        print(f"⚠️ Colonnes absentes créées avec NaN : {missing_cols}")

    # --------------------------------------------------
    # DÉDUPLICATION
    # --------------------------------------------------
    df = _deduplicate_keep_most_complete(df)

    # --------------------------------------------------
    # SÉPARATION X / y
    # --------------------------------------------------
    y = None
    if training:
        y = df.pop(target_col)
        # Suppression des lignes sans target
        mask = y.notna()
        df = df.loc[mask]
        y = y.loc[mask].values

    # --------------------------------------------------
    # PREPROCESSING COMPLET
    # --------------------------------------------------
    full_preprocessor = _build_preprocessor(NUM_COLS, CAT_COLS)

    # debug 11h 12 avr
    print("Colonnes DF juste avant ColumnTransformer :")
    print(df.columns.tolist())

    missing = [c for c in NUM_COLS + CAT_COLS if c not in df.columns]
    print("Colonnes manquantes attendues :", missing)

    X_full = (
        full_preprocessor.fit_transform(df)
        if training
        else full_preprocessor.transform(df)
    )

    feature_names_full = full_preprocessor.get_feature_names_out()

    # --------------------------------------------------
    # STRATÉGIES DE FEATURES
    # --------------------------------------------------
    if feature_strategy == "all":
        return X_full, y, full_preprocessor, feature_names_full

    if feature_strategy == "business":
        business_preprocessor = _build_preprocessor(
            BUSINESS_NUM_COLS, BUSINESS_CAT_COLS
        )

        X_business = (
            business_preprocessor.fit_transform(df)
            if training
            else business_preprocessor.transform(df)
        )

        feature_names = business_preprocessor.get_feature_names_out()
        return X_business, y, business_preprocessor, feature_names

    if feature_strategy == "kbest":
        selector = SelectKBest(score_func=f_regression, k=k_features)
        X_selected = selector.fit_transform(X_full, y)
        feature_names = feature_names_full[selector.get_support()]

        return X_selected, y, full_preprocessor, feature_names

    if feature_strategy == "rf":
        rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf.fit(X_full, y)

        importances = rf.feature_importances_
        top_k_idx = np.argsort(importances)[-k_features:]

        X_selected = X_full[:, top_k_idx]
        feature_names = feature_names_full[top_k_idx]

        return X_selected, y, full_preprocessor, feature_names

    raise ValueError(f"feature_strategy inconnue : {feature_strategy}")
