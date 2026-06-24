from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Advanced Soybean Agricultural Dataset.csv"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"


def ensure_dirs() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = [col.strip() for col in df.columns]
    return df


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().reset_index(drop=True)

    rename_map = {
        "Parameters": "parameters",
        "Random": "random_block",
        "Plant Height (PH)": "plant_height",
        "Number of Pods (NP)": "num_pods",
        "Biological Weight (BW)": "biological_weight",
        "Sugars (Su)": "sugars",
        "Relative Water Content in Leaves (RWCL)": "relative_water_content",
        "ChlorophyllA663": "chlorophyll_a663",
        "Chlorophyllb649": "chlorophyll_b649",
        "Protein Percentage (PPE)": "protein_percentage",
        "Weight of 300 Seeds (W3S)": "weight_300_seeds",
        "Leaf Area Index (LAI)": "leaf_area_index",
        "Seed Yield per Unit Area (SYUA)": "seed_yield_unit_area",
        "Number of Seeds per Pod (NSP)": "seeds_per_pod",
        "Protein Content (PCO)": "protein_content",
    }
    df = df.rename(columns=rename_map)

    params = df["parameters"].str.extract(r"C(?P<c_level>\d+)S(?P<s_level>\d+)G(?P<g_level>\d+)").astype(int)
    df = pd.concat([df, params], axis=1)

    terciles = df["seed_yield_unit_area"].quantile([1 / 3, 2 / 3]).to_list()
    df["yield_class"] = pd.cut(
        df["seed_yield_unit_area"],
        bins=[-np.inf, terciles[0], terciles[1], np.inf],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )

    return df


def build_preprocessor(feature_columns: list[str]) -> tuple[ColumnTransformer, list[str], list[str]]:
    categorical_features = ["random_block"]
    numeric_features = [col for col in feature_columns if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    return preprocessor, numeric_features, categorical_features


def evaluate_models(X: pd.DataFrame, y: pd.Series, preprocessor: ColumnTransformer) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVC (RBF)": SVC(kernel="rbf", C=2, gamma="scale", class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=2000,
            random_state=42,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    rows: list[dict[str, float | str]] = []
    for name, model in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
            n_jobs=1,
        )
        rows.append(
            {
                "model": name,
                "accuracy_mean": scores["test_accuracy"].mean(),
                "accuracy_std": scores["test_accuracy"].std(),
                "precision_mean": scores["test_precision_macro"].mean(),
                "recall_mean": scores["test_recall_macro"].mean(),
                "f1_mean": scores["test_f1_macro"].mean(),
                "f1_std": scores["test_f1_macro"].std(),
            }
        )

    metrics = pd.DataFrame(rows).sort_values(by="f1_mean", ascending=False).reset_index(drop=True)
    metrics.to_csv(OUTPUTS / "model_metrics.csv", index=False)
    return metrics


def mutual_information_ranking(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    X_rank = X.copy()
    X_rank["random_block"] = X_rank["random_block"].map({"R1": 1, "R2": 2, "R3": 3})
    mi = mutual_info_classif(X_rank, y, random_state=42)
    ranking = (
        pd.DataFrame({"feature": X_rank.columns, "mutual_information": mi})
        .sort_values(by="mutual_information", ascending=False)
        .reset_index(drop=True)
    )
    ranking.to_csv(OUTPUTS / "feature_ranking_mutual_information.csv", index=False)
    return ranking


def fit_best_model(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: ColumnTransformer,
) -> tuple[Pipeline, pd.DataFrame, np.ndarray]:
    best_model = GradientBoostingClassifier(random_state=42)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", best_model)])
    pipeline.fit(X, y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = cross_val_predict(pipeline, X, y, cv=cv, n_jobs=1)
    report = pd.DataFrame(classification_report(y, predictions, output_dict=True)).transpose()
    report.to_csv(OUTPUTS / "classification_report_best_model.csv")

    cm = confusion_matrix(y, predictions, labels=["Low", "Medium", "High"])
    cm_df = pd.DataFrame(cm, index=["Low", "Medium", "High"], columns=["Low", "Medium", "High"])
    cm_df.to_csv(OUTPUTS / "confusion_matrix_best_model.csv")

    transformed = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    feature_importances = (
        pd.DataFrame({"feature": transformed, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )
    feature_importances.to_csv(OUTPUTS / "feature_importances_best_model.csv", index=False)
    return pipeline, feature_importances, cm


def save_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    summary = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "unique_rows_after_deduplication": int(len(clean_df)),
        "duplicate_rows_removed": int(len(raw_df) - len(clean_df)),
        "missing_values_total": int(raw_df.isna().sum().sum()),
        "yield_class_distribution": clean_df["yield_class"].value_counts().sort_index().to_dict(),
        "parameter_combinations": int(clean_df["parameters"].nunique()),
        "random_blocks": clean_df["random_block"].value_counts().sort_index().to_dict(),
    }
    with open(OUTPUTS / "dataset_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    describe = clean_df.describe(include="all").transpose()
    describe.to_csv(OUTPUTS / "dataset_descriptive_statistics.csv")


def make_figures(
    clean_df: pd.DataFrame,
    metrics: pd.DataFrame,
    mi_ranking: pd.DataFrame,
    importances: pd.DataFrame,
    confusion: np.ndarray,
) -> None:
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(7, 4))
    sns.countplot(data=clean_df, x="yield_class", palette="crest", order=["Low", "Medium", "High"])
    plt.title("Distribution of Soybean Yield Classes")
    plt.xlabel("Yield class")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(FIGURES / "yield_class_distribution.png", dpi=200)
    plt.close()

    corr = clean_df.select_dtypes(include=["number"]).corr()
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, cmap="vlag", center=0)
    plt.title("Correlation Matrix of Numeric Features")
    plt.tight_layout()
    plt.savefig(FIGURES / "correlation_heatmap.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    metric_plot = metrics.sort_values(by="f1_mean", ascending=True)
    plt.barh(metric_plot["model"], metric_plot["f1_mean"], xerr=metric_plot["f1_std"], color="#2d6a4f")
    plt.xlabel("Macro F1-score")
    plt.title("Model Comparison by Macro F1-score")
    plt.tight_layout()
    plt.savefig(FIGURES / "model_comparison_f1.png", dpi=200)
    plt.close()

    top_mi = mi_ranking.head(10).sort_values(by="mutual_information", ascending=True)
    plt.figure(figsize=(8, 5))
    plt.barh(top_mi["feature"], top_mi["mutual_information"], color="#457b9d")
    plt.xlabel("Mutual information")
    plt.title("Top Features by Mutual Information")
    plt.tight_layout()
    plt.savefig(FIGURES / "mutual_information_top10.png", dpi=200)
    plt.close()

    top_importances = importances.head(10).sort_values(by="importance", ascending=True)
    plt.figure(figsize=(8, 5))
    plt.barh(top_importances["feature"], top_importances["importance"], color="#bc6c25")
    plt.xlabel("Feature importance")
    plt.title("Gradient Boosting Top Feature Importances")
    plt.tight_layout()
    plt.savefig(FIGURES / "gradient_boosting_feature_importance.png", dpi=200)
    plt.close()

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix of Best Model")
    plt.tight_layout()
    plt.savefig(FIGURES / "confusion_matrix_best_model.png", dpi=200)
    plt.close()


def main() -> None:
    ensure_dirs()

    raw_df = load_dataset()
    clean_df = prepare_dataset(raw_df)
    clean_df.to_csv(OUTPUTS / "soybean_dataset_cleaned.csv", index=False)
    save_summary(raw_df, clean_df)

    feature_columns = [
        "random_block",
        "plant_height",
        "num_pods",
        "biological_weight",
        "sugars",
        "relative_water_content",
        "chlorophyll_a663",
        "chlorophyll_b649",
        "protein_percentage",
        "weight_300_seeds",
        "leaf_area_index",
        "seeds_per_pod",
        "protein_content",
        "c_level",
        "s_level",
        "g_level",
    ]
    X = clean_df[feature_columns]
    y = clean_df["yield_class"]

    preprocessor, _, _ = build_preprocessor(feature_columns)
    metrics = evaluate_models(X, y, preprocessor)
    mi_ranking = mutual_information_ranking(X, y)
    _, importances, confusion = fit_best_model(X, y, preprocessor)
    make_figures(clean_df, metrics, mi_ranking, importances, confusion)

    print("Analysis completed. Outputs written to:", OUTPUTS)


if __name__ == "__main__":
    main()
