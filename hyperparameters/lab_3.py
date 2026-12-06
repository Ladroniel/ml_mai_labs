import argparse
import time
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)


BASE = Path(__file__).resolve().parent
SEED = 42
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"


def load_data(path):
    if not path.exists():
        if path.name != "winequality-white.csv":
            raise FileNotFoundError(f"Не нашёл файл {path}")
        print("Файла с вином нет, попробую скачать...")
        try:
            urlretrieve(URL, path)
        except Exception as error:
            raise RuntimeError("Не получилось скачать CSV. Положи winequality-white.csv рядом с main.py.") from error
    data = pd.read_csv(path, sep=";")
    if "quality" not in data or data.shape[1] < 2:
        raise ValueError("В файле нет столбца quality или данные прочитались неправильно")
    if data.isna().any().any():
        raise ValueError("В датасете есть пропуски")
    if not all(pd.api.types.is_numeric_dtype(t) for t in data.dtypes):
        raise ValueError("В датасете есть нечисловые столбцы")
    return data


def make_model(**params):
    return RandomForestRegressor(random_state=SEED, n_jobs=1, **params)


def stats(y_true, prediction):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "MAE": float(mean_absolute_error(y_true, prediction)),
    }


def check_folds(model, X, y, cv):
    result = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
        n_jobs=-1,
    )
    return -result["test_rmse"], -result["test_mae"]


def save_plot(folder, filename):
    plt.tight_layout()
    plt.savefig(folder / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_parameters(results, folder, name):
    table = pd.DataFrame(results.cv_results_)
    columns = ["params", "mean_test_score", "std_test_score", "mean_train_score", "rank_test_score", "mean_fit_time"]
    table[columns].to_csv(folder / f"{name.lower()}_candidates.csv", index=False)
    parameters = ["n_estimators", "max_depth", "min_samples_leaf"]
    for key in parameters:
        groups = []
        for value in table["params"].apply(lambda p: p[key]).unique():
            subset = table[table["params"].apply(lambda p: p[key] == value)]
            groups.append((str(value), -subset["mean_test_score"].mean(), -subset["mean_train_score"].mean()))
        groups.sort(key=lambda t: (t[0] == "None", float(t[0]) if t[0] != "None" else float("inf")))
        labels = [g[0] for g in groups]
        positions = np.arange(len(groups))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(positions, [g[1] for g in groups], marker="o", label="CV")
        ax.plot(positions, [g[2] for g in groups], marker="s", label="Train")
        ax.set_xticks(positions, labels)
        ax.set_xlabel(key)
        ax.set_ylabel("RMSE (меньше — лучше)")
        ax.set_title(f"{name}: {key}")
        ax.legend()
        save_plot(folder, f"{name.lower()}_{key}.png")
    return table


def plot_folds(folds, folder):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, scores in folds.items():
        ax.plot(range(1, len(scores) + 1), scores, marker="o", label=name)
    ax.set_xticks(range(1, len(next(iter(folds.values()))) + 1))
    ax.set_xlabel("Fold")
    ax.set_ylabel("RMSE")
    ax.set_title("RMSE по разбиениям")
    ax.legend()
    save_plot(folder, "folds.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="winequality-white.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    path = Path(args.data)
    if not path.is_absolute():
        path = BASE / path
    folder = Path(args.out)
    if not folder.is_absolute():
        folder = BASE / folder
    folder.mkdir(parents=True, exist_ok=True)

    data = load_data(path)
    X = data.drop(columns="quality")
    y = data["quality"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"Wine Quality: {len(data)} строк, train {len(X_train)}, test {len(X_test)}")
    print("Модель — Random Forest. Сравню исходные параметры, сетку и случайный поиск.")

    initial = {"n_estimators": 250, "max_depth": None, "min_samples_leaf": 2}
    grid = {
        "n_estimators": [120, 240],
        "max_depth": [8, None],
        "min_samples_leaf": [1, 3, 5],
    }
    random_space = {
        "n_estimators": [80, 120, 160, 200, 240],
        "max_depth": [6, 10, 16, None],
        "min_samples_leaf": [1, 2, 3, 5],
    }
    budget = int(np.prod([len(values) for values in grid.values()]))
    print(f"Grid Search: {budget} комбинаций. Random Search: {budget} комбинаций.")

    baseline = make_model(**initial)
    started = time.perf_counter()
    baseline_rmse, baseline_mae = check_folds(baseline, X_train, y_train, cv)
    baseline_time = time.perf_counter() - started
    print(f"Исходный лес: CV RMSE {baseline_rmse.mean():.4f}")

    grid_search = GridSearchCV(
        make_model(), grid, scoring="neg_root_mean_squared_error", cv=cv,
        n_jobs=-1, refit=True, return_train_score=True,
    )
    print("Запустил Grid Search...")
    started = time.perf_counter()
    grid_search.fit(X_train, y_train)
    grid_time = time.perf_counter() - started
    print(f"Grid: RMSE {-grid_search.best_score_:.4f}, параметры {grid_search.best_params_}")

    random_search = RandomizedSearchCV(
        make_model(), random_space, n_iter=budget,
        scoring="neg_root_mean_squared_error", cv=cv,
        n_jobs=-1, refit=True, random_state=SEED, return_train_score=True,
    )
    print("Запустил Random Search...")
    started = time.perf_counter()
    random_search.fit(X_train, y_train)
    random_time = time.perf_counter() - started
    print(f"Random: RMSE {-random_search.best_score_:.4f}, параметры {random_search.best_params_}")

    grid_table = plot_parameters(grid_search, folder, "grid")
    random_table = plot_parameters(random_search, folder, "random")

    options = {
        "Исходная": (baseline, initial, baseline_time, None),
        "Grid Search": (grid_search.best_estimator_, grid_search.best_params_, grid_time, grid_search),
        "Random Search": (random_search.best_estimator_, random_search.best_params_, random_time, random_search),
    }
    fold_rows = []
    fold_curves = {}
    cv_rows = []
    for name, (model, params, elapsed, search) in options.items():
        if name == "Исходная":
            rmse_values, mae_values = baseline_rmse, baseline_mae
        else:
            rmse_values, mae_values = check_folds(model, X_train, y_train, cv)
        fold_curves[name] = rmse_values
        for i, (rmse, mae) in enumerate(zip(rmse_values, mae_values), 1):
            fold_rows.append({"model": name, "fold": i, "RMSE": rmse, "MAE": mae})
        cv_rows.append({
            "model": name,
            "CV_RMSE": rmse_values.mean(),
            "CV_RMSE_std": rmse_values.std(ddof=1),
            "CV_MAE": mae_values.mean(),
            "seconds": elapsed,
            "combinations": 1 if search is None else len(search.cv_results_["params"]),
            "params": str(params),
        })
    pd.DataFrame(fold_rows).to_csv(folder / "fold_scores.csv", index=False)
    cv_summary = pd.DataFrame(cv_rows)
    cv_summary.to_csv(folder / "cv_summary.csv", index=False)
    plot_folds(fold_curves, folder)

    selected_name = min(options, key=lambda n: (
        baseline_rmse.mean() if n == "Исходная" else -options[n][3].best_score_
    ))
    print(f"По CV выбран вариант: {selected_name}")
    print("Параметры зафиксированы. Проверяю три варианта на test.")
    final_rows = []
    for name, (model, params, _, _) in options.items():
        if name == "Исходная":
            model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        final_rows.append({"model": name, **stats(y_test, prediction)})
    final = pd.DataFrame(final_rows)
    final.to_csv(folder / "test_scores.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(final["model"], final["RMSE"])
    ax.axhline(0.7, linestyle="--", linewidth=1, label="Порог 0.70")
    ax.set_ylabel("RMSE")
    ax.set_title("Итоговая проверка на test")
    ax.legend()
    save_plot(folder, "test_comparison.png")

    best_grid = -grid_search.best_score_
    best_random = -random_search.best_score_
    baseline_cv = baseline_rmse.mean()
    lines = [
        "Лабораторная №3 — подбор гиперпараметров Random Forest",
        f"Данные: {len(data)} вин, train {len(X_train)}, test {len(X_test)}. Разбиение 80/20, random_state=42, с сохранением долей quality.",
        "Кросс-валидация: 5-fold KFold с перемешиванием. Пять проверок уменьшают зависимость оценки от одного разбиения.",
        "Тестовая выборка не использовалась для выбора гиперпараметров; решения принимались по CV внутри train.",
        "Многократный подбор параметров по test приводил бы к утечке и завышенной оценке качества.",
        "n_estimators: число деревьев; обычно стабилизирует предсказания, но увеличивает время работы.",
        "max_depth: ограничивает глубину; слишком малая может дать недообучение, слишком большая — переобучение.",
        "min_samples_leaf: минимум объектов в листе; большие значения сглаживают прогнозы и ограничивают сложность.",
        f"Исходная модель: {initial}; CV RMSE {baseline_cv:.4f}, разброс {baseline_rmse.std(ddof=1):.4f}.",
        f"Grid Search: {len(grid_table)} комбинаций; CV RMSE {best_grid:.4f}, время {grid_time:.1f} с, параметры {grid_search.best_params_}.",
        f"Random Search: {len(random_table)} комбинаций; CV RMSE {best_random:.4f}, время {random_time:.1f} с, параметры {random_search.best_params_}.",
        "При большом пространстве комбинаций случайный поиск может быстрее найти сильные настройки без полного перебора.",
        "Графики влияния параметров усредняют результаты по другим параметрам. Они показывают ассоциации, а не изолированный эффект.",
        f"Выбран по CV: {selected_name}. Тестовые результаты приведены ниже и не использовались для выбора.",
    ]
    for row in final.itertuples(index=False):
        lines.append(f"{row.model}: test RMSE {row.RMSE:.4f}, MAE {row.MAE:.4f}.")
    lines.append("Различия CV и test объясняются случайностью разбиения и ограниченным объёмом данных; CV с меньшим std обычно стабильнее.")
    lines.append("Недообучение предполагается при высокой train и CV ошибке; переобучение — при заметном разрыве между train и CV. Проверяйте графики и fold_scores.csv.")
    lines.append("Близкое среднее CV не гарантирует одинаковую устойчивость: разброс по folds может быть различным.")
    (folder / "conclusions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nПроверка на test:")
    print(final.round(4).to_string(index=False))
    print(f"Готово. Таблицы и графики лежат в {folder}")


if __name__ == "__main__":
    main()
