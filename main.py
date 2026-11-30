"""
main.py
Корреляционный и факторный анализ датасета Titanic.

Новые задачи (этот итерации):
  • Оценка числа факторов по критерию Кайзера (eigenvalue > 1).
  • Оценка числа факторов по критерию каменистой осыпи (Cattell, kneedle-эльбоу).
  • Параллельный анализ Хорна (вспомогательный, для устойчивости).
  • Совмещённый скри-график с разметкой обоих критериев + таблица решений.

Все артефакты складываются в data/.

Запуск:
    python main.py
"""

import os
import warnings
import inspect

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Импорт factor_analyzer + совместимость со sklearn >= 1.6
# ---------------------------------------------------------------------------
try:
    from factor_analyzer import FactorAnalyzer
    from factor_analyzer.factor_analyzer import (
        calculate_kmo, calculate_bartlett_sphericity,
    )
    HAS_FA = True
except ImportError:
    HAS_FA = False


def _patch_factor_analyzer_for_sklearn() -> None:
    if not HAS_FA:
        return
    try:
        import factor_analyzer.factor_analyzer as _fa_mod
        from sklearn.utils.validation import check_array as _sk_check

        params = inspect.signature(_sk_check).parameters
        if "force_all_finite" in params or "ensure_all_finite" not in params:
            return

        def _compat_check_array(*args, **kwargs):
            if "force_all_finite" in kwargs:
                kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
            return _sk_check(*args, **kwargs)

        _fa_mod.check_array = _compat_check_array
        try:
            import factor_analyzer.confirmatory_factor_analyzer as _cfa
            _cfa.check_array = _compat_check_array
        except Exception:
            pass

        print("  [compat] factor_analyzer.check_array адаптирован под sklearn>=1.6")
    except Exception as e:
        print(f"  [compat] патч не применён: {e}")


_patch_factor_analyzer_for_sklearn()


OUT_DIR = "data"
DATA_PATH = "Titanic-Dataset.csv"


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------

def ensure_out_dir() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Sex_male"] = (d["Sex"] == "male").astype(int)
    d["Embarked"] = d["Embarked"].fillna("Unknown")
    d = pd.concat([d, pd.get_dummies(d["Embarked"], prefix="Emb", dtype=int)], axis=1)
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["Age"] = d["Age"].fillna(d["Age"].median())
    return d


# ---------------------------------------------------------------------------
# Корреляционный анализ
# ---------------------------------------------------------------------------

NUMERIC_COLS = [
    "Survived", "Pclass", "Age", "SibSp", "Parch", "Fare",
    "FamilySize", "IsAlone", "Sex_male",
    "Emb_C", "Emb_Q", "Emb_S", "Emb_Unknown",
]


def correlation_matrix(d: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    cols = [c for c in NUMERIC_COLS if c in d.columns]
    return d[cols].corr(method=method)


def correlation_with_target(corr: pd.DataFrame, target: str = "Survived") -> pd.Series:
    s = corr[target].drop(target)
    return s.reindex(s.abs().sort_values(ascending=False).index)


def interpret(value: float) -> str:
    a = abs(value)
    if a < 0.1:
        return "практически отсутствует"
    if a < 0.3:
        return "слабая"
    if a < 0.5:
        return "умеренная"
    if a < 0.7:
        return "заметная"
    if a < 0.9:
        return "высокая"
    return "очень высокая"


def run_correlation_analysis(d: pd.DataFrame) -> None:
    pearson = correlation_matrix(d, "pearson")
    spearman = correlation_matrix(d, "spearman")

    pearson.round(4).to_csv(os.path.join(OUT_DIR, "correlation_matrix_pearson.csv"))
    spearman.round(4).to_csv(os.path.join(OUT_DIR, "correlation_matrix_spearman.csv"))

    target_corr = correlation_with_target(pearson)
    target_corr.round(4).to_csv(os.path.join(OUT_DIR, "correlations_with_target.csv"))

    plt.figure(figsize=(12, 10))
    sns.heatmap(pearson, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                cbar_kws={"shrink": 0.8})
    plt.title("Корреляционная матрица (Пирсон)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "correlation_heatmap.png"), dpi=120)
    plt.close()

    print("\n--- Корреляции с Survived (Пирсон) ---")
    for feat, val in target_corr.items():
        print(f"  {feat:<12} r = {val:+.3f}  ({interpret(val)})")
    print("Корреляционный анализ сохранён в data/\n")


# ---------------------------------------------------------------------------
# Оценка числа факторов (Кайзер + каменистая осыпь + параллельный анализ)
# ---------------------------------------------------------------------------

FA_FEATURES = [
    "Age", "Fare", "Pclass",
    "SibSp", "Parch", "Sex_male",
    "Emb_C", "Emb_Q",
]


def _eigenvalues(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Собственные значения корреляционной матрицы по убыванию + сама матрица."""
    corr = np.corrcoef(X.values, rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(corr))[::-1]
    return ev, corr


def kaiser_criterion(ev: np.ndarray) -> int:
    """Критерий Кайзера: число собственных значений > 1."""
    return int((ev > 1.0).sum())


def scree_elbow_kneedle(ev: np.ndarray) -> tuple[int, int]:
    """
    Критерий каменистой осыпи (Cattell) через метод «колена» (kneedle):
    находим точку максимального перпендикулярного расстояния до прямой,
    соединяющей первый и последний узлы нормированной кривой.

    Возвращает (n_factors, elbow_index).
    n_factors — число факторов, которые следует оставить (включая «колено»).
    """
    n = len(ev)
    x = np.arange(n, dtype=float)
    y = ev.astype(float)

    # нормировка в [0, 1], чтобы оси были сопоставимы
    x_n = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_n = (y - y.min()) / (y.max() - y.min() + 1e-12)

    # прямая от первой точки к последней: a*x + b*y + c = 0
    x1, y1 = x_n[0], y_n[0]
    x2, y2 = x_n[-1], y_n[-1]
    a = y2 - y1
    b = -(x2 - x1)
    c = x2 * y1 - y2 * x1

    dist = np.abs(a * x_n + b * y_n + c) / (np.hypot(a, b) + 1e-12)
    # крайние точки всегда лежат на прямой -> исключаем их из поиска
    dist[0] = -np.inf
    dist[-1] = -np.inf
    elbow_idx = int(np.argmax(dist))
    n_factors = max(1, elbow_idx + 1)
    return n_factors, elbow_idx


def parallel_analysis(
    X: pd.DataFrame,
    n_iter: int = 200,
    percentile: float = 95.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Параллельный анализ Хорна: 95-й процентиль собственных значений,
    полученных на случайных данных того же размера.
    Фактор считается значимым, если его eigenvalue > соответствующего порога.
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    rand_evs = np.zeros((n_iter, p))
    for i in range(n_iter):
        rand = rng.standard_normal((n, p))
        rand_corr = np.corrcoef(rand, rowvar=False)
        rand_evs[i] = np.sort(np.linalg.eigvalsh(rand_corr))[::-1]
    return np.percentile(rand_evs, percentile, axis=0)


def run_factor_count_analysis(d: pd.DataFrame) -> int:
    """
    Оценивает достаточное число факторов.
    Возвращает итоговое n_factors (минимум из Кайзера и осыпи, >= 2).
    """
    X = d[FA_FEATURES].dropna()
    ev, corr = _eigenvalues(X)
    p = len(ev)

    # --- Кайзер
    n_kaiser = kaiser_criterion(ev)

    # --- Осыпь
    n_scree, elbow_idx = scree_elbow_kneedle(ev)

    # --- Параллельный анализ (вспомогательный)
    pa_threshold = parallel_analysis(X)
    n_parallel = int((ev > pa_threshold).sum())

    # --- Итог: берём минимальное из двух основных критериев (консервативно)
    n_factors = max(2, min(n_kaiser, n_scree, 5))

    # --- Таблица собственных значений
    var_pct = ev / ev.sum() * 100.0
    cum_pct = np.cumsum(var_pct)

    table = pd.DataFrame({
        "Component": np.arange(1, p + 1),
        "Eigenvalue": ev.round(4),
        "Variance_%": var_pct.round(2),
        "Cumulative_%": cum_pct.round(2),
        "Kaiser_keep": ev > 1.0,
        "Scree_elbow": np.arange(1, p + 1) <= n_scree,
        "PA_threshold_95": pa_threshold.round(4),
        "PA_keep": ev > pa_threshold,
    })
    table.to_csv(os.path.join(OUT_DIR, "factor_count_analysis.csv"), index=False)

    # --- Совмещённый скри-график
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(1, p + 1)
    ax.plot(x, ev, "o-", color="#333333", linewidth=1.8,
            markersize=7, label="Собственные значения")
    ax.axhline(1.0, color="#d95f5f", linestyle="--",
               label="Кайзер: порог = 1")
    ax.axvline(n_kaiser + 0.5, color="#d95f5f", linestyle=":",
               alpha=0.7, label=f"Кайзер: n = {n_kaiser}")

    ax.axvline(elbow_idx + 1, color="#2a9d8f", linestyle=":",
               linewidth=2.0, label=f"Осыпь (kneedle): n = {n_scree}")
    ax.scatter([elbow_idx + 1], [ev[elbow_idx]],
               s=180, marker="^", color="#2a9d8f",
               edgecolor="black", zorder=5)

    ax.plot(x, pa_threshold, "s--", color="#8e7cc3",
            alpha=0.85, markersize=5,
            label="Параллельный анализ (95%)")

    ax.set_xlabel("Номер компоненты")
    ax.set_ylabel("Собственное значение")
    ax.set_title("Критерии Кайзера и каменистой осыпи — выбор числа факторов")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "factor_count_criteria.png"), dpi=120)
    plt.close()

    # --- Консольный отчёт
    print("\n" + "=" * 70)
    print("ВЫБОР ЧИСЛА ФАКТОРОВ")
    print("=" * 70)
    print(table.to_string(index=False))
    print()
    print(f"  Кайзер (eigenvalue > 1)         : n = {n_kaiser}")
    print(f"  Каменистая осыпь (kneedle)      : n = {n_scree}  "
          f"(колено на компоненте {elbow_idx + 1})")
    print(f"  Параллельный анализ (Хорн, 95%) : n = {n_parallel}")
    print(f"  ИТОГОВОЕ ЧИСЛО ФАКТОРОВ         : n = {n_factors}")
    print()
    print("Таблица сохранена в data/factor_count_analysis.csv")
    print("Скри-график сохранён в data/factor_count_criteria.png\n")

    return n_factors


# ---------------------------------------------------------------------------
# Факторный анализ (нагрузки до/после вращения + scatter-плоты)
# ---------------------------------------------------------------------------

def _loadings_df(fa: FactorAnalyzer, features: list) -> pd.DataFrame:
    cols = [f"F{i+1}" for i in range(fa.loadings_.shape[1])]
    return pd.DataFrame(fa.loadings_, index=features, columns=cols)


def _annotate_loadings(loadings: pd.DataFrame) -> pd.DataFrame:
    out = loadings.copy()
    out["dominant_factor"] = loadings.abs().idxmax(axis=1)
    out["max_abs_loading"] = loadings.abs().max(axis=1)
    return out.round(3)


def _heatmap_loadings(loadings: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, (name, ld) in zip(axes, loadings.items()):
        v = max(float(np.abs(ld.values).max()), 1.0)
        sns.heatmap(ld, annot=True, fmt=".2f", cmap="RdBu_r",
                    center=0, vmin=-v, vmax=v, ax=ax,
                    cbar_kws={"shrink": 0.7})
        ax.set_title(name.replace("_", " ").title())
    plt.suptitle("Факторные нагрузки до и после вращения", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "factor_loadings_heatmaps.png"), dpi=120)
    plt.close()


def _scatter_grid(scores_df: pd.DataFrame, n_factors: int) -> None:
    factor_cols = [f"F{i+1}" for i in range(n_factors)]
    palette = {0: "#d95f5f", 1: "#2a9d8f"}
    labels = {0: "Погиб", 1: "Выжил"}

    fig, axes = plt.subplots(n_factors, n_factors,
                             figsize=(4 * n_factors, 4 * n_factors))
    if n_factors == 1:
        axes = np.array([[axes]])

    for i in range(n_factors):
        for j in range(n_factors):
            ax = axes[i, j]
            xj, yi = factor_cols[j], factor_cols[i]

            if i == j:
                for s in [0, 1]:
                    sub = scores_df[scores_df["Survived"] == s]
                    ax.hist(sub[xj], bins=25, alpha=0.55,
                            color=palette[s], label=labels[s])
                ax.set_ylabel("частота")
            else:
                for s in [0, 1]:
                    sub = scores_df[scores_df["Survived"] == s]
                    ax.scatter(sub[xj], sub[yi],
                               s=14, alpha=0.45,
                               color=palette[s], label=labels[s])

            ax.grid(alpha=0.25)
            if i == n_factors - 1:
                ax.set_xlabel(xj)
            if j == 0:
                ax.set_ylabel(yi)

    axes[0, 0].legend(fontsize=9, loc="best")
    plt.suptitle("Парные диаграммы рассеяния факторных оценок (varimax)",
                 y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "factor_scatter_plots.png"), dpi=120)
    plt.close()


def _scatter_pairs(scores_df: pd.DataFrame, n_factors: int) -> None:
    factor_cols = [f"F{i+1}" for i in range(n_factors)]
    palette = {0: "#d95f5f", 1: "#2a9d8f"}
    labels = {0: "Погиб", 1: "Выжил"}

    pairs = [(i, j) for i in range(min(n_factors, 3))
                      for j in range(i + 1, min(n_factors, 3))]
    if not pairs:
        return

    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.6))
    if len(pairs) == 1:
        axes = [axes]

    for ax, (i, j) in zip(axes, pairs):
        for s in [0, 1]:
            sub = scores_df[scores_df["Survived"] == s]
            ax.scatter(sub[factor_cols[j]], sub[factor_cols[i]],
                       s=22, alpha=0.55,
                       color=palette[s], label=labels[s],
                       edgecolor="white", linewidth=0.3)
        ax.set_xlabel(factor_cols[j])
        ax.set_ylabel(factor_cols[i])
        ax.set_title(f"{factor_cols[j]} vs {factor_cols[i]}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    plt.suptitle("Диаграммы рассеяния: пары главных факторов (varimax)",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "factor_scatter_pairs.png"), dpi=120)
    plt.close()


def run_factor_analysis(d: pd.DataFrame, n_factors: int) -> None:
    if not HAS_FA:
        print("factor_analyzer не установлен — факторный анализ пропущен\n")
        return

    X = d[FA_FEATURES].dropna()
    print(f"--- Факторный анализ: {X.shape[0]} наблюдений, "
          f"{X.shape[1]} признаков, n_factors = {n_factors} ---")

    chi2, p_value = calculate_bartlett_sphericity(X)
    _, kmo_model = calculate_kmo(X)
    print(f"Бартлетт: chi2={chi2:.2f}, p={p_value:.4g} "
          f"({'пригодно' if p_value < 0.05 else 'непригодно'})")
    print(f"KMO = {kmo_model:.3f} "
          f"({'приемлемо' if kmo_model >= 0.5 else 'низкое'})")

    results = {}
    for name, rotation in [("no_rotation", None),
                           ("varimax", "varimax"),
                           ("promax", "promax")]:
        fa = FactorAnalyzer(n_factors=n_factors, rotation=rotation)
        fa.fit(X)
        results[name] = fa

    loadings = {name: _loadings_df(fa, FA_FEATURES) for name, fa in results.items()}
    for name, ld in loadings.items():
        _annotate_loadings(ld).to_csv(
            os.path.join(OUT_DIR, f"factor_loadings_{name}.csv"))

    communalities = pd.DataFrame(
        {name: fa.get_communalities() for name, fa in results.items()},
        index=FA_FEATURES,
    )
    communalities.round(3).to_csv(os.path.join(OUT_DIR, "factor_communalities.csv"))

    _heatmap_loadings(loadings)

    for name, ld in loadings.items():
        print(f"\nНагрузки ({name}):")
        print(_annotate_loadings(ld).to_string())

    scores = results["varimax"].transform(X)
    scores_df = pd.DataFrame(scores,
                             index=X.index,
                             columns=[f"F{i+1}" for i in range(n_factors)])
    scores_df["Survived"] = d.loc[X.index, "Survived"].values
    scores_df.round(4).to_csv(os.path.join(OUT_DIR, "factor_scores_varimax.csv"))

    _scatter_grid(scores_df, n_factors)
    _scatter_pairs(scores_df, n_factors)

    print("\nФакторный анализ сохранён в data/\n")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ensure_out_dir()
    df = load_data()
    d = prepare_features(df)

    run_correlation_analysis(d)

    n_factors = run_factor_count_analysis(d)
    run_factor_analysis(d, n_factors=n_factors)

    print(f"Все артефакты сохранены в папку '{OUT_DIR}/'")


if __name__ == "__main__":
    main()