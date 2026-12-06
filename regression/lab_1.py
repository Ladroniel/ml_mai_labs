"""ЛР №1: регрессия качества белого вина (UCI Wine Quality).

Запуск: python3 main.py
Другой файл: python3 main.py --data winequality-red.csv
Выходные файлы: results/
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RANDOM_STATE = 42
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "wine-quality/"
)


def metric_values(y_true, y_pred):

    return float(np.sqrt(mean_squared_error(y_true, y_pred))), float(mean_absolute_error(y_true, y_pred))


def save_plot(output: Path, filename: str):
    plt.tight_layout()
    plt.savefig(output / filename, dpi=160, bbox_inches="tight")
    plt.close()


def get_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        if path.name not in {"winequality-white.csv", "winequality-red.csv"}:
            raise FileNotFoundError(f"Не найден файл: {path}")
        print(f"Файл {path.name} отсутствует. Пробуем скачать с UCI...")
        try:
            urlretrieve(DATA_URL + path.name, str(path))
        except Exception as exc:
            raise RuntimeError(
                "Не получилось скачать датасет. Скачайте winequality-white.csv "
                f"в папку рядом с main.py. Исходная ошибка: {exc}"
            ) from exc
    data = pd.read_csv(path, sep=";")
    if "quality" not in data.columns or data.shape[1] < 2:
        raise ValueError("В CSV не найден столбец quality. Проверьте разделитель ';' и файл.")
    if data.isna().any().any():
        raise ValueError("Обнаружены пропуски. Нужно отдельно выбрать обработку пропусков.")
    if not all(pd.api.types.is_numeric_dtype(dt) for dt in data.dtypes):
        raise ValueError("Обнаружены нечисловые столбцы. Проверьте содержимое CSV.")
    return data


def eda(train: pd.DataFrame, output: Path, notes: list[str]):

    train.describe().T.to_csv(output / "train_describe.csv", encoding="utf-8-sig")
    train.isna().sum().rename("missing").to_csv(output / "missing.csv", encoding="utf-8-sig")
    counts = train["quality"].value_counts().sort_index()
    counts.rename("count").to_csv(output / "quality_counts_train.csv", encoding="utf-8-sig")

    plt.figure(figsize=(8, 4))
    sns.countplot(data=train, x="quality", color="steelblue", order=sorted(train["quality"].unique()))
    plt.title("Распределение quality — train")
    plt.xlabel("Оценка quality")
    plt.ylabel("Количество")
    save_plot(output, "01_quality_distribution.png")

    corr_all = train.corr(numeric_only=True)
    corr = corr_all["quality"].drop("quality").sort_values()
    corr.rename("pearson_r").to_csv(output / "correlations_quality.csv", encoding="utf-8-sig")
    plt.figure(figsize=(10, 5))
    corr.plot(kind="barh", color="steelblue")
    plt.title("Корреляции признаков с quality — train")
    plt.xlabel("Коэффициент корреляции Пирсона")
    save_plot(output, "02_correlations_quality.png")

    plt.figure(figsize=(12, 9))
    sns.heatmap(corr_all, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Матрица корреляций — train")
    save_plot(output, "03_correlation_matrix.png")

    features = train.drop(columns="quality")
    
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, col in zip(axes.flat, features.columns):
        sns.boxplot(x=features[col], ax=ax, color="steelblue", fliersize=2)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
    for ax in list(axes.flat)[len(features.columns):]:
        ax.axis("off")
    fig.suptitle("Потенциальные выбросы в признаках — train", y=1.01)
    save_plot(output, "04_feature_boxplots.png")

    strongest = corr.abs().idxmax()
    mode = counts.idxmax()
    notes.extend([
        f"EDA проводился только на train ({len(train)} строк).",
        f"Самая частая оценка quality в train: {mode} ({counts.loc[mode]} объектов).",
        f"Максимальная по модулю линейная корреляция с quality: "
        f"{strongest} (r={corr.loc[strongest]:+.3f}).",
        "Корреляция не доказывает причинность; точки за усами boxplot "
        "являются кандидатами в выбросы, а не автоматически ошибочными данными.",
    ])


def plot_importance(values: np.ndarray, columns: list[str], output: Path, filename: str, title: str):
    data = pd.Series(values, index=columns).sort_values()
    data.rename("importance").to_csv(output / filename.replace(".png", ".csv"), encoding="utf-8-sig")
    plt.figure(figsize=(9, 5))
    data.plot.barh(color="steelblue")
    plt.title(title)
    plt.xlabel("Важность / стандартизированный коэффициент")
    save_plot(output, filename)
    return data


def analyze_errors(y_test, predictions, output: Path, notes: list[str]):
    report = pd.DataFrame({
        "true_quality": y_test.to_numpy(),
        "predicted_quality": predictions,
    }, index=y_test.index)
    report.index.name = "original_row_index"
    report["error"] = report["predicted_quality"] - report["true_quality"]
    report["abs_error"] = report["error"].abs()
    report.sort_values("abs_error", ascending=False).to_csv(
        output / "test_predictions_sorted_by_error.csv", encoding="utf-8-sig"
    )

    plt.figure(figsize=(8, 5))
    sns.histplot(report["error"], bins=30, color="steelblue")
    plt.axvline(0, color="black", linestyle="--")
    plt.title("Распределение ошибок лучшей модели на test")
    plt.xlabel("Предсказание − реальное значение")
    save_plot(output, "08_best_model_error_histogram.png")

    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=report, x="true_quality", y="predicted_quality", alpha=0.4)
    limits = [min(report["true_quality"].min(), report["predicted_quality"].min()),
              max(report["true_quality"].max(), report["predicted_quality"].max())]
    plt.plot(limits, limits, "k--", label="Идеальное предсказание")
    plt.legend()
    plt.title("Истинное и предсказанное quality — test")
    save_plot(output, "09_true_vs_predicted.png")

    grouped = report.groupby("true_quality").agg(
        count=("abs_error", "size"),
        mae=("abs_error", "mean"),
        bias=("error", "mean"),
    )
    grouped.to_csv(output / "errors_by_quality.csv", encoding="utf-8-sig")
    plt.figure(figsize=(8, 4))
    grouped["mae"].plot(kind="bar", color="steelblue")
    plt.ylabel("MAE внутри группы")
    plt.xlabel("Истинное quality")
    plt.title("Ошибки по значениям quality — test")
    save_plot(output, "10_error_by_quality.png")
    worst = report.sort_values("abs_error", ascending=False).head(3)
    notes.append("Три крупнейшие ошибки лучшей модели (индекс, истина, прогноз): " +
                 "; ".join(f"{idx}: {row.true_quality:.0f} → {row.predicted_quality:.2f}"
                            for idx, row in worst.iterrows()) + ".")
    notes.append("Проверьте errors_by_quality.csv: для редких классов ошибки могут "
                 "быть больше из-за малого числа обучающих примеров. "
                 "Это гипотеза, требующая проверки на ваших результатах.")


def main():
    parser = argparse.ArgumentParser(description="Лабораторная №1 — регрессия качества вина")
    parser.add_argument("--data", default="winequality-white.csv", help="CSV-файл (рядом со скриптом или путь)")
    parser.add_argument("--out", default="results", help="Папка результатов")
    args = parser.parse_args()
    path = Path(args.data)
    if not path.is_absolute():
        path = ROOT / path
    output = Path(args.out)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = get_data(path)
    print(f"Загружен {path.name}: {df.shape[0]} строк, {df.shape[1]} столбцов")
    print("\nЧисло пропусков:\n", df.isna().sum().to_string())
    print("\nРаспределение quality:\n", df["quality"].value_counts().sort_index().to_string())

    X = df.drop(columns="quality")
    y = df["quality"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    notes = [
        "ЛР №1: регрессия Wine Quality (белое вино, если указан файл white).",
        f"Выборка: train={len(X_train)}, test={len(X_test)}; test_size=0.20; "
        f"random_state={RANDOM_STATE}; stratify=y.",
        "Test использовался только после фиксации моделей. Для подбора подходов "
        "можно применять кросс-валидацию на train, а не многократное сравнение на test.",
        "MAE — средний модуль ошибки; RMSE — корень средней квадратичной ошибки, "
        "сильнее штрафует крупные отклонения.",
        "Baseline: DummyRegressor(strategy='mean') — оптимальная константа для MSE/RMSE "
        "по обучающей выборке.",
    ]
    eda(X_train.assign(quality=y_train), output, notes)

    models = {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
        ),
    }

    
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    fitted = {}
    for name, model in models.items():
        print(f"Кросс-валидация: {name} ...", flush=True)
        scores = cross_validate(
            model, X_train, y_train, cv=cv,
            scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
            n_jobs=1,
        )
        cv_rows.append({
            "model": name,
            "cv_rmse_mean": -scores["test_rmse"].mean(),
            "cv_rmse_std": scores["test_rmse"].std(),
            "cv_mae_mean": -scores["test_mae"].mean(),
        })
        model.fit(X_train, y_train)
        fitted[name] = model

    cv_table = pd.DataFrame(cv_rows).sort_values("cv_rmse_mean")
    cv_table.to_csv(output / "cv_metrics_train.csv", index=False, encoding="utf-8-sig")
    best_name = str(cv_table.iloc[0]["model"])
    notes.append(f"Лучшая по средней RMSE кросс-валидации на train: {best_name}.")
    print("\nКросс-валидация (только train):\n", cv_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    
    rows = []
    preds_by_name = {}
    for name, model in fitted.items():
        pred = model.predict(X_test)
        preds_by_name[name] = pred
        rmse, mae = metric_values(y_test, pred)
        rows.append({"model": name, "RMSE": rmse, "MAE": mae})
    metrics = pd.DataFrame(rows).sort_values("RMSE")
    metrics.to_csv(output / "final_test_metrics.csv", index=False, encoding="utf-8-sig")
    print("\nИТОГОВАЯ ТАБЛИЦА (test):\n", metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    columns = list(X.columns)
    linear = fitted["Linear Regression"].named_steps["linearregression"]
    coef = plot_importance(
        linear.coef_, columns, output, "05_linear_standardized_coefficients.png",
        "Коэффициенты линейной регрессии после StandardScaler"
    )
    rf_imp = plot_importance(
        fitted["Random Forest"].feature_importances_, columns, output,
        "06_random_forest_importance.png", "Важность признаков Random Forest"
    )
    gb_imp = plot_importance(
        fitted["Gradient Boosting"].feature_importances_, columns, output,
        "07_gradient_boosting_importance.png", "Важность признаков Gradient Boosting"
    )
    notes.extend([
        f"Наиболее выраженный стандартизированный коэффициент Linear Regression: "
        f"{coef.abs().idxmax()} ({coef.loc[coef.abs().idxmax()]:+.3f}).",
        f"Наиболее важный признак Random Forest (impurity importance): {rf_imp.idxmax()}.",
        f"Наиболее важный признак Gradient Boosting (impurity importance): {gb_imp.idxmax()}.",
        "Важность признака у дерева — ассоциация с качеством прогнозов, "
        "не доказательство причинно-следственного влияния.",
        "Сильно коррелирующие признаки могут разделять важность между собой; "
        "сравнение коэффициентов линейной регрессии осмысленно после масштабирования.",
    ])
    analyze_errors(y_test, preds_by_name[best_name], output, notes)
    best_test = float(metrics.loc[metrics["model"] == best_name, "RMSE"].iloc[0])
    notes.append(f"RMSE на локальном test у выбранной по CV модели {best_name}: {best_test:.4f}.")
    notes.append("Порог по заданию: RMSE < 0.70 на скрытой тестовой выборке. "
                 "Локальный результат не гарантирует прохождение скрытого теста.")
    (output / "conclusions.txt").write_text("\n\n".join(notes) + "\n", encoding="utf-8")
    print(f"\nГотово. Графики, таблицы и выводы: {output}")
    print(f"Лучший по CV: {best_name}; локальный test RMSE = {best_test:.4f}")


if __name__ == "__main__":
    main()
