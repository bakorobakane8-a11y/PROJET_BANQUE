from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Constantes du TP (7 variables explicatives + cible y = 8 variables retenues)
# ---------------------------------------------------------------------------

FEATURE_COLS = ["age", "job", "marital", "education", "balance", "housing", "loan"]
NUM_COLS = ["age", "balance"]
CAT_COLS = ["job", "marital", "education", "housing", "loan"]
TARGET_COL = "y"

JOB_LABELS = {
    "student": "Étudiant",
    "retired": "Retraité",
    "admin.": "Cadre / Administratif",
    "management": "Cadre supérieur",
    "technician": "Technicien",
    "blue-collar": "Ouvrier",
    "services": "Services",
    "self-employed": "Indépendant",
    "entrepreneur": "Entrepreneur",
    "housemaid": "Employé de maison",
    "unemployed": "Demandeur d'emploi",
    "unknown": "Inconnu",
}

MARITAL_LABELS = {
    "married": "Marié",
    "single": "Célibataire",
    "divorced": "Divorcé",
}

EDUCATION_LABELS = {
    "primary": "Primaire",
    "secondary": "Secondaire",
    "tertiary": "Supérieur",
    "unknown": "Inconnu",
}


# ---------------------------------------------------------------------------
# Exercice Bonus - Programmation Orientée Objet (POO)
# ---------------------------------------------------------------------------


class BankDataset:
    """Charge, nettoie, explore et prépare le jeu de données Bank Marketing."""

    def __init__(self, csv_path: str = "data/bank-full.csv", sep: str = ";"):
        self._csv_path = csv_path
        self._sep = sep
        self._df = None
        self.raw_rows = 0
        self.duplicates_removed = 0

    @property
    def df(self):
        return self._df

    def _clean_dataframe(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        self.raw_rows = len(raw_df)
        cleaned = raw_df.copy()

        # Nettoyage des chaînes de caractères sur les colonnes retenues
        for col in CAT_COLS + [TARGET_COL]:
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].astype(str).str.strip().str.lower()

        # Conversion numérique sécurisée pour age et balance
        if "age" in cleaned.columns:
            cleaned["age"] = pd.to_numeric(cleaned["age"], errors="coerce")
        if "balance" in cleaned.columns:
            cleaned["balance"] = pd.to_numeric(cleaned["balance"], errors="coerce")

        # Suppression des doublons exacts et des lignes incomplètes sur les colonnes utiles
        cols_present = [c for c in FEATURE_COLS + [TARGET_COL] if c in cleaned.columns]
        cleaned = cleaned.dropna(subset=cols_present).drop_duplicates().reset_index(drop=True)
        self.duplicates_removed = self.raw_rows - len(cleaned)
        return cleaned

    def load(self, uploaded_file=None) -> pd.DataFrame:
        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file, sep=self._sep)
        else:
            raw_df = pd.read_csv(self._csv_path, sep=self._sep)
        self._df = self._clean_dataframe(raw_df)
        return self._df

    def describe(self):
        if self._df is None:
            raise ValueError("Les données ne sont pas chargées.")
        view = self._df[FEATURE_COLS]
        return {
            "shape": view.shape,
            "head": view.head(10),
            "summary": view.describe(include="all"),
            "missing": view.isnull().sum(),
            "duplicates_removed": self.duplicates_removed,
        }

    def prepare(self, test_size: float = 0.2, random_state: int = 42):
        if self._df is None:
            raise ValueError("Les données ne sont pas chargées.")

        prepared_df = self._df[FEATURE_COLS + [TARGET_COL]].dropna().copy()
        prepared_df = prepared_df[prepared_df[TARGET_COL].isin(["no", "yes"])]

        X = prepared_df[FEATURE_COLS]
        y = prepared_df[TARGET_COL].map({"no": 0, "yes": 1}).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUM_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ]
        )

        return X_train, X_test, y_train, y_test, preprocessor


class DataVisualizer:
    """Génère les visualisations interactives Plotly demandées dans l'Exercice 3."""

    def __init__(self, df: pd.DataFrame):
        self._df = df

    def pie(self):
        counts = (
            self._df[TARGET_COL]
            .map({"no": "Non", "yes": "Oui"})
            .value_counts()
            .reset_index()
        )
        counts.columns = ["Souscription", "Effectif"]
        return px.pie(
            counts,
            names="Souscription",
            values="Effectif",
            hole=0.45,
            title="1. Distribution des souscriptions",
        )

    def histogram(self):
        bins = [17, 25, 35, 45, 55, 65, 120]
        labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "66+"]
        temp = self._df.copy()
        temp["Tranche d'âge"] = pd.cut(temp["age"], bins=bins, labels=labels)
        return px.histogram(
            temp,
            x="Tranche d'âge",
            category_orders={"Tranche d'âge": labels},
            title="2. Distribution de l'âge des clients",
            labels={"count": "Effectif"},
        )

    def bar_subscription_by_job(self):
        temp = self._df[["job", TARGET_COL]].copy()
        temp["y_num"] = temp[TARGET_COL].map({"yes": 1, "no": 0})
        rates = (
            temp.groupby("job", as_index=False)["y_num"]
            .mean()
            .sort_values("y_num", ascending=False)
        )
        rates["Taux (%)"] = rates["y_num"] * 100
        rates["Profession"] = rates["job"].map(JOB_LABELS).fillna(rates["job"])
        return px.bar(
            rates,
            x="Profession",
            y="Taux (%)",
            title="3. Taux de souscription par profession",
        )

    def boxplot(self):
        temp = self._df[["balance", TARGET_COL]].copy()
        temp["Souscription"] = temp[TARGET_COL].map({"no": "Non", "yes": "Oui"})
        fig = px.box(
            temp,
            x="Souscription",
            y="balance",
            color="Souscription",
            title="4. Distribution du solde bancaire selon la souscription",
            labels={"balance": "Solde (€)"},
        )
        fig.update_yaxes(range=[-1500, 6000])
        return fig


class BankModel:
    """Encapsule l'entraînement, la prédiction, l'évaluation et la sauvegarde."""

    def __init__(self, name: str, estimator, preprocessor: ColumnTransformer):
        self.name = name
        self.estimator = estimator
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )
        self.is_fitted = False

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.pipeline.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame):
        if not self.is_fitted:
            raise RuntimeError(f"Le modèle {self.name} n'est pas encore entraîné.")
        return self.pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame):
        if not self.is_fitted:
            raise RuntimeError(f"Le modèle {self.name} n'est pas encore entraîné.")
        return self.pipeline.predict_proba(X)

    def save(self, save_dir: Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError(f"Le modèle {self.name} n'est pas encore entraîné.")
        save_dir.mkdir(parents=True, exist_ok=True)
        safe_name = (
            self.name.lower()
            .replace(" ", "_")
            .replace("é", "e")
            .replace("è", "e")
            .replace("ô", "o")
        )
        file_path = save_dir / f"{safe_name}_pipeline.joblib"
        joblib.dump(self.pipeline, file_path)
        return file_path

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series, save_dir: Path | None = None):
        y_pred = self.predict(X_test)
        saved_path = str(self.save(save_dir)) if save_dir is not None else None
        return {
            "Modèle": self.name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "y_pred": y_pred,
            "saved_path": saved_path,
        }


# ---------------------------------------------------------------------------
# Initialisation de la page, des données et de session_state
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Bank Marketing - Machine Learning", layout="wide")

if "models" not in st.session_state:
    st.session_state["models"] = {}
if "evaluations" not in st.session_state:
    st.session_state["evaluations"] = {}

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "bank-full.csv"
MODELS_DIR = BASE_DIR / "models"

dataset = BankDataset(csv_path=str(CSV_PATH), sep=";")
try:
    df = dataset.load()
except FileNotFoundError:
    st.error(f"Fichier '{CSV_PATH}' introuvable. Placez bank-full.csv dans data/.")
    st.stop()
    raise SystemExit(f"Fichier '{CSV_PATH}' introuvable.")

X_train, X_test, y_train, y_test, preprocessor = dataset.prepare(
    test_size=0.2, random_state=42
)

# ---------------------------------------------------------------------------
# Exercice 1 - Navigation latérale
# ---------------------------------------------------------------------------

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Aller vers",
    ["Accueil", "Données", "Visualisation", "Apprentissage", "Évaluation", "Prédiction"],
)

if page == "Accueil":
    st.title("Bank Marketing - Machine Learning")
    st.header("Machine Learning Dashboard")
    st.write("Bienvenue sur l'application d'analyse et de prédiction des souscriptions bancaires.")
    st.markdown(
        "Utilisez le menu latéral pour explorer les données nettoyées, visualiser les "
        "distributions, entraîner les modèles, comparer leurs performances et prédire."
    )
    c1, c2 = st.columns(2)
    c1.metric("Clients", f"{dataset.raw_rows:,}".replace(",", " "))
    c2.metric("Variables retenues", len(FEATURE_COLS) + 1)
    st.caption(
        f"Après nettoyage des doublons : {len(df):,} lignes conservées "
        f"({dataset.duplicates_removed} doublon(s) retiré(s)).".replace(",", " ")
    )

elif page == "Données":
    st.title("Exploration des données")
    uploaded = st.file_uploader("Charger un fichier CSV alternatif (optionnel)", type=["csv"])
    if uploaded is not None:
        df = dataset.load(uploaded_file=uploaded)
        X_train, X_test, y_train, y_test, preprocessor = dataset.prepare(
            test_size=0.2, random_state=42
        )

    min_age, max_age = int(df["age"].min()), int(df["age"].max())
    age_range = st.slider(
        "Filtrer par âge", min_value=min_age, max_value=max_age, value=(min_age, max_age)
    )
    df_filtered = df[(df["age"] >= age_range[0]) & (df["age"] <= age_range[1])]
    df_7_cols = df_filtered[FEATURE_COLS]

    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes (filtrées)", df_7_cols.shape[0])
    c2.metric("Colonnes retenues", df_7_cols.shape[1])
    c3.metric("Valeurs manquantes totales", int(df_7_cols.isnull().sum().sum()))

    st.subheader("10 premières observations (7 colonnes)")
    st.dataframe(df_7_cols.head(10), use_container_width=True)

    st.subheader("Statistiques descriptives")
    st.dataframe(df_7_cols.describe(include="all"), use_container_width=True)

    st.subheader("Valeurs manquantes par colonne")
    st.dataframe(df_7_cols.isnull().sum().rename("Valeurs manquantes"), use_container_width=True)

elif page == "Visualisation":
    st.title("Visualisation des données")
    viz = DataVisualizer(df)

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(viz.pie(), use_container_width=True)
    with g2:
        st.plotly_chart(viz.histogram(), use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        st.plotly_chart(viz.bar_subscription_by_job(), use_container_width=True)
    with g4:
        st.plotly_chart(viz.boxplot(), use_container_width=True)

elif page == "Apprentissage":
    st.title("Configuration de l'apprentissage")
    algo = st.selectbox(
        "Algorithme",
        ["Régression logistique", "Arbre de décision", "Forêt aléatoire"],
    )

    if algo == "Régression logistique":
        c_val = st.slider(
            "Paramètre de régularisation C", min_value=0.01, max_value=10.0, value=1.0, step=0.01
        )
        estimator = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
        param_info = f"C = {c_val}"
    elif algo == "Arbre de décision":
        max_d = st.slider(
            "Profondeur maximale (max_depth)", min_value=1, max_value=25, value=6, step=1
        )
        estimator = DecisionTreeClassifier(max_depth=max_d, random_state=42)
        param_info = f"max_depth = {max_d}"
    else:
        n_est = st.slider(
            "Nombre d'arbres (n_estimators)", min_value=10, max_value=300, value=100, step=10
        )
        estimator = RandomForestClassifier(n_estimators=n_est, random_state=42, n_jobs=-1)
        param_info = f"n_estimators = {n_est}"

    if st.button("Valider la configuration"):
        with st.spinner(f"Entraînement de {algo} ({param_info}) en cours..."):
            model = BankModel(name=algo, estimator=estimator, preprocessor=preprocessor)
            model.train(X_train, y_train)
            st.session_state["models"][algo] = model
        st.success(f"Modèle '{algo}' entraîné et enregistré avec succès ({param_info}).")

    if st.session_state["models"]:
        st.info(
            "Modèles actuellement entraînés en mémoire : "
            + ", ".join(st.session_state["models"].keys())
        )

elif page == "Évaluation":
    st.title("Évaluation des modèles")
    if not st.session_state["models"]:
        st.warning("Aucun modèle entraîné pour le moment. Rendez-vous dans la page 'Apprentissage'.")
    else:
        for model_name, model in st.session_state["models"].items():
            ev = model.evaluate(X_test, y_test, save_dir=MODELS_DIR)
            st.session_state["evaluations"][model_name] = ev

        evaluations = list(st.session_state["evaluations"].values())
        st.caption(f"Modèles sauvegardés à chaque évaluation dans : `{MODELS_DIR}`")

        metrics_df = pd.DataFrame(
            [
                {
                    "Modèle": ev["Modèle"],
                    "Accuracy": round(ev["Accuracy"], 4),
                    "Precision": round(ev["Precision"], 4),
                    "Recall": round(ev["Recall"], 4),
                    "F1-score": round(ev["F1-score"], 4),
                }
                for ev in evaluations
            ]
        )
        st.subheader("Synthèse des performances sur l'ensemble de test")
        st.dataframe(metrics_df, use_container_width=True)

        selected_model_name = st.selectbox(
            "Choisir un modèle pour afficher sa matrice de confusion",
            [ev["Modèle"] for ev in evaluations],
        )
        selected_ev = next(ev for ev in evaluations if ev["Modèle"] == selected_model_name)
        if selected_ev.get("saved_path"):
            st.success(f"Modèle '{selected_model_name}' sauvegardé : `{selected_ev['saved_path']}`")

        cm = selected_ev["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Non (0)", "Oui (1)"],
            y=["Non (0)", "Oui (1)"],
            labels={"x": "Classe prédite", "y": "Classe réelle", "color": "Effectif"},
            title=f"Matrice de confusion - {selected_model_name}",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        melted = metrics_df.melt(
            id_vars="Modèle",
            value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
            var_name="Métrique",
            value_name="Score",
        )
        fig_comp = px.bar(
            melted,
            x="Modèle",
            y="Score",
            color="Métrique",
            barmode="group",
            title="Comparaison des modèles sur l'ensemble de test",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

else:
    st.title("Prédiction bancaire")
    if not st.session_state["models"]:
        st.warning("Veuillez d'abord entraîner au moins un modèle dans la page 'Apprentissage'.")
    else:
        available_names = list(st.session_state["models"].keys())
        chosen_name = st.selectbox("Modèle utilisé pour la prédiction", available_names)
        active_model = st.session_state["models"][chosen_name]

        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Âge", min_value=18, max_value=100, value=35, step=1)
                job_label = st.selectbox("Profession", list(JOB_LABELS.values()), index=4)
                marital_label = st.selectbox(
                    "Situation matrimoniale", list(MARITAL_LABELS.values()), index=0
                )
                education_label = st.selectbox(
                    "Niveau d'études", list(EDUCATION_LABELS.values()), index=2
                )
            with c2:
                balance = st.number_input(
                    "Solde bancaire (€)", min_value=-10000, max_value=200000, value=2500, step=50
                )
                housing_label = st.selectbox("Crédit immobilier", ["Non", "Oui"], index=0)
                loan_label = st.selectbox("Prêt personnel", ["Non", "Oui"], index=0)

            submitted = st.form_submit_button("Prédire la souscription")

        if submitted:
            inv_job = {v: k for k, v in JOB_LABELS.items()}
            inv_marital = {v: k for k, v in MARITAL_LABELS.items()}
            inv_edu = {v: k for k, v in EDUCATION_LABELS.items()}
            inv_yn = {"Non": "no", "Oui": "yes"}

            input_df = pd.DataFrame(
                [
                    {
                        "age": age,
                        "job": inv_job[job_label],
                        "marital": inv_marital[marital_label],
                        "education": inv_edu[education_label],
                        "balance": balance,
                        "housing": inv_yn[housing_label],
                        "loan": inv_yn[loan_label],
                    }
                ],
                columns=FEATURE_COLS,
            )

            pred = int(active_model.predict(input_df)[0])
            proba_yes = float(active_model.predict_proba(input_df)[0][1]) * 100

            st.subheader("Résultat de la prédiction")
            if pred == 1:
                st.success("Souscription : Oui")
            else:
                st.info("Souscription : Non")
            st.metric("Probabilité estimée de souscription", f"{proba_yes:.1f} %")