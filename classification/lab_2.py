import argparse
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
RANDOM_STATE = 42
DATA_URLS = [
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
    "https://raw.githubusercontent.com/selva86/datasets/master/Titanic.csv",
]


def get_data(path):
    if not path.exists():
        for url in DATA_URLS:
            try:
                urlretrieve(url, path)
                break
            except Exception:
                continue
    if not path.exists():
        raise FileNotFoundError(f"Dataset unavailable: {path}. Save Kaggle Titanic-Dataset.csv as {path.name}.")
    df = pd.read_csv(path)
    if "Survived" not in df.columns:
        raise ValueError("Missing target column: Survived")
    return df


def prepare_features(df):
    data = df.copy()
    if "Name" in data.columns:
        data["Title"] = data["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
        common = {"Mr", "Mrs", "Miss", "Master"}
        data["Title"] = data["Title"].where(data["Title"].isin(common), "Other")
    if "SibSp" in data.columns and "Parch" in data.columns:
        data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
        data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
    excluded = ["Survived", "PassengerId", "Name", "Ticket", "Cabin", "boat", "body", "home.dest"]
    data = data.drop(columns=[c for c in excluded if c in data.columns])
    return data


def get_preprocessor(X, scale):
    nums = X.select_dtypes(include=np.number).columns.tolist()
    cats = X.select_dtypes(exclude=np.number).columns.tolist()
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    transformer = ColumnTransformer(
        [("num", Pipeline(num_steps), nums),
         ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                           ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cats)],
        remainder="drop",
    )
    return transformer


def save_plot(output, filename):
    plt.tight_layout()
    plt.savefig(output / filename, dpi=160, bbox_inches="tight")
    plt.close()


def eda(df, train_index, output):
    df.dtypes.astype(str).rename("dtype").to_csv(output / "data_types.csv")
    df.isna().sum().rename("missing_count").to_csv(output / "missing_values.csv")
    pd.DataFrame({"rows": [len(df)], "columns": [len(df.columns)], "duplicates": [int(df.duplicated().sum())]}).to_csv(output / "dataset_overview.csv", index=False)
    train = df.loc[train_index]
    train["Survived"].value_counts().sort_index().rename("count").to_csv(output / "train_class_distribution.csv")
    sns.countplot(data=train, x="Survived", order=[0, 1])
    plt.title("Survived: training set")
    save_plot(output, "01_target_distribution.png")
    for feature in ["Sex", "Pclass", "Embarked"]:
        if feature in train.columns:
            pd.crosstab(train[feature].fillna("Missing"), train["Survived"], normalize="index").to_csv(output / f"survival_by_{feature.lower()}.csv")
            sns.barplot(data=train, x=feature, y="Survived", errorbar=None)
            plt.ylabel("Survival rate")
            plt.title(f"Survival rate by {feature}")
            save_plot(output, f"02_survival_by_{feature.lower()}.png")
    if "Age" in train.columns:
        sns.histplot(data=train, x="Age", hue="Survived", multiple="layer", bins=25)
        plt.title("Age by survival")
        save_plot(output, "03_age_distribution.png")
    if "Fare" in train.columns:
        sns.boxplot(data=train, x="Survived", y="Fare", showfliers=False)
        plt.title("Fare by survival")
        save_plot(output, "04_fare_boxplot.png")


def scores(y, pred):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
    }


def plot_confusion(y, pred, name, output):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    pd.DataFrame(cm, index=["Actual_0", "Actual_1"], columns=["Predicted_0", "Predicted_1"]).to_csv(output / f"confusion_{name}.csv")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1"], yticklabels=["0", "1"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix: {name}")
    save_plot(output, f"confusion_{name}.png")
    return cm


def plot_importance(model, name, output):
    fitted = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return None
    features = fitted.get_feature_names_out()
    importance = pd.Series(estimator.feature_importances_, index=features, name="importance").sort_values(ascending=False)
    importance.to_csv(output / f"importance_{name}.csv")
    importance.head(20).sort_values().plot.barh(figsize=(10, 7))
    plt.title(f"Feature importance: {name}")
    plt.xlabel("Importance")
    save_plot(output, f"importance_{name}.png")
    return importance


def analyze_errors(y_test, predictions, raw_test, output):
    report = raw_test.copy()
    report["Actual"] = y_test.to_numpy()
    report["Predicted"] = predictions
    report["Error"] = report["Actual"] != report["Predicted"]
    report.to_csv(output / "best_model_predictions.csv", index=False)
    report.loc[report["Error"]].head(30).to_csv(output / "misclassified_examples.csv", index=False)
    summary = []
    for column in ["Sex", "Pclass", "Embarked"]:
        if column in report:
            result = report.groupby(column, dropna=False).agg(n=("Error", "size"), errors=("Error", "sum"), error_rate=("Error", "mean"))
            result.to_csv(output / f"errors_by_{column.lower()}.csv")
            summary.append((column, result))
    if "Age" in report:
        report["AgeGroup"] = pd.cut(report["Age"], bins=[0, 12, 18, 30, 50, 80, np.inf], include_lowest=True)
        report.groupby("AgeGroup", observed=True, dropna=False).agg(n=("Error", "size"), errors=("Error", "sum"), error_rate=("Error", "mean")).to_csv(output / "errors_by_age_group.csv")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "titanic.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    df = get_data(args.data)
    df = df.dropna(subset=["Survived"]).copy()
    df["Survived"] = df["Survived"].astype(int)
    if not df["Survived"].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1")
    y = df["Survived"]
    X = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    eda(df, X_train.index, output)
    raw_test = df.loc[X_test.index].drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    specs = {
        "Decision_Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE), False, {"model__max_depth": [3, 4, 5, 6, 8], "model__min_samples_leaf": [1, 3, 6]}),
        "Random_Forest": (RandomForestClassifier(n_estimators=250, random_state=RANDOM_STATE, n_jobs=-1), False, {"model__max_depth": [5, 8, None], "model__min_samples_leaf": [1, 3, 5], "model__max_features": ["sqrt"]}),
        "Gradient_Boosting": (GradientBoostingClassifier(random_state=RANDOM_STATE), False, {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3]}),
        "SVM": (SVC(), True, {"model__C": [0.3, 1, 3, 10], "model__gamma": ["scale", 0.03]}),
        "KNN": (KNeighborsClassifier(), True, {"model__n_neighbors": [3, 5, 7, 11, 15, 21], "model__weights": ["uniform", "distance"]}),
    }
    rows = []
    cv_rows = []
    importances = {}
    fitted_models = {}
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    rows.append({"Model": "Baseline", **scores(y_test, baseline_pred), "Train_F1": f1_score(y_train, baseline.predict(X_train), zero_division=0)})
    plot_confusion(y_test, baseline_pred, "Baseline", output)
    for name, (estimator, scale, grid) in specs.items():
        pipe = Pipeline([("preprocessor", get_preprocessor(X_train, scale)), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        fitted_models[name] = best_model
        pred = best_model.predict(X_test)
        train_pred = best_model.predict(X_train)
        rows.append({"Model": name, **scores(y_test, pred), "Train_F1": f1_score(y_train, train_pred, zero_division=0)})
        cv_rows.append({"Model": name, "CV_F1": search.best_score_, "Best_params": str(search.best_params_)})
        plot_confusion(y_test, pred, name, output)
        importance = plot_importance(best_model, name, output)
        if importance is not None:
            importances[name] = importance
        print(f"{name}: CV F1={search.best_score_:.4f}, selected params={search.best_params_}")
    cv_table = pd.DataFrame(cv_rows).sort_values("CV_F1", ascending=False)
    cv_table.to_csv(output / "cv_model_selection.csv", index=False)
    best_name = str(cv_table.iloc[0]["Model"])
    best_model = fitted_models[best_name]
    best_pred = best_model.predict(X_test)
    analyze_errors(y_test, best_pred, raw_test, output)
    final = pd.DataFrame(rows).sort_values("F1", ascending=False)
    final.to_csv(output / "final_test_metrics.csv", index=False)
    if importances:
        all_features = pd.DataFrame(importances).fillna(0)
        all_features.to_csv(output / "feature_importance_comparison.csv")
    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    with (output / "conclusions.txt").open("w", encoding="utf-8") as f:
        f.write(f"Dataset rows: {len(df)}; duplicates: {df.duplicated().sum()}\n")
        f.write(f"Train: {len(X_train)}; test: {len(X_test)}; stratified split; random_state={RANDOM_STATE}\n")
        f.write("Median imputation for numeric variables; most frequent for categories; one-hot encoding for categories.\n")
        f.write("SVM and KNN use StandardScaler because their learning depends on distances and feature scale.\n")
        f.write("PassengerId, Name, Ticket and Cabin were excluded as identifiers or high-cardinality proxies. The extracted Title is retained as a general social attribute.\n")
        f.write(f"Model chosen by train-only cross-validation: {best_name}; CV F1: {cv_table.iloc[0]['CV_F1']:.4f}\n")
        f.write(f"Test F1 for selected model: {f1_score(y_test, best_pred):.4f}; threshold F1 > 0.70: {f1_score(y_test, best_pred)>0.70}\n")
        f.write(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}.\n")
        f.write("FP means predicted survival for a passenger who died. FN means predicted death for a passenger who survived.\n")
        for name in ["Decision_Tree", "Random_Forest", "Gradient_Boosting"]:
            if name in importances:
                f.write(f"Top features for {name}: {', '.join(importances[name].head(5).index)}\n")
        f.write("Feature importance shows predictive association, not causation.\n")
        f.write("The test set was used only for the final evaluation after CV-based model selection.\n")
    print("\nFinal test metrics:\n", final.to_string(index=False))
    print(f"\nBest model selected by CV: {best_name}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
