"""
main.py
Корреляционный и факторный анализ датасета Titanic.
"""

import inspect
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd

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
        calculate_bartlett_sphericity,
        calculate_kmo,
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
# ВАРИАНТ A: сокращённый набор признаков (без dummy порта).
# Обоснование: Emb_C/Emb_Q образовывали псевдофактор F3 с нагрузкой ≈ 0.98
# и Heywood case (h² > 1 в promax).
# ---------------------------------------------------------------------------
FA_FEATURES = [
    "Age", "Fare", "Pclass",
    "SibSp", "Parch", "Sex_male",
]

# Фиксируем 2 фактора (по результатам параллельного анализа Хорна).
N_FACTORS_OVERRIDE = 2

MAX_FACTORS_CAP = 3
HEYWOOD_THRESHOLD = 1.0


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
    """Кодирование категорий и производные признаки."""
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
# Пригодность данных: Bartlett + KMO
# ---------------------------------------------------------------------------

def _interpret_kmo(v: float) -> str:
    if v >= 0.9:
        return "marvelous (восхитительно)"
    if v >= 0.8:
        return "meritorious (достойно)"
    if v >= 0.7:
        return "middling (средне)"
    if v >= 0.6:
        return "mediocre (посредственно)"
    if v >= 0.5:
        return "miserable (плохо)"
    return "unacceptable (неприемлемо)"


def run_suitability_analysis(d: pd.DataFrame) -> dict:
    if not HAS_FA:
        print("factor_analyzer не установлен — проверки KMO/Бартлетта пропущены\n")
        return {}

    X = d[FA_FEATURES].dropna()
    n, p = X.shape

    chi2, p_value = calculate_bartlett_sphericity(X)
    df_bartlett = p * (p - 1) // 2

    if p_value < 0.001:
        p_str = "p < 0.001"
    else:
        p_str = f"p = {p_value:.4f}"

    bartlett_ok = p_value < 0.05
    bartlett_decision = (
        "H0 отвергается → данные ПРИГОДНЫ для факторного анализа"
        if bartlett_ok
        else "H0 НЕ отвергается → данные НЕпригодны"
    )

    kmo_per_item, kmo_total = calculate_kmo(X)

    if kmo_total >= 0.6:
        kmo_decision = "KMO ≥ 0.6 → пригодно"
    elif kmo_total >= 0.5:
        kmo_decision = "0.5 ≤ KMO < 0.6 → условно пригодно"
    else:
        kmo_decision = "KMO < 0.5 → НЕпригодно"

    summary = pd.DataFrame([
        {
            "Test": "Bartlett's test of sphericity",
            "Statistic": round(float(chi2), 4),
            "df": df_bartlett,
            "p_value": float(p_value),
            "Criterion": "p < 0.05",
            "Decision": "ПРИГОДНО" if bartlett_ok else "НЕПРИГОДНО",
        },
        {
            "Test": "Kaiser-Meyer-Olkin (KMO)",
            "Statistic": round(float(kmo_total), 4),
            "df": "",
            "p_value": "",
            "Criterion": "KMO ≥ 0.6",
            "Decision": (
                "ПРИГОДНО" if kmo_total >= 0.6
                else "УСЛОВНО" if kmo_total >= 0.5
                else "НЕПРИГОДНО"
            ),
        },
    ])
    summary.to_csv(os.path.join(OUT_DIR, "fa_suitability_summary.csv"), index=False)

    kmo_df = pd.DataFrame({
        "Variable": FA_FEATURES,
        "MSA": np.round(kmo_per_item, 4),
        "Interpretation": [_interpret_kmo(v) for v in kmo_per_item],
        "Keep_for_FA": kmo_per_item >= 0.5,
    })
    kmo_df.to_csv(os.path.join(OUT_DIR, "fa_kmo_per_variable.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colors = ["#2a9d8f" if v >= 0.5 else "#d95f5f" for v in kmo_per_item]
    ax.barh(FA_FEATURES, kmo_per_item, color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(0.5, color="red", linestyle="--", label="Порог MSA = 0.5")
    ax.axvline(kmo_total, color="#333333", linewidth=2.0,
               label=f"KMO (общий) = {kmo_total:.3f}")
    for i, v in enumerate(kmo_per_item):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("MSA (мера выборочной адекватности)")
    ax.set_title(f"KMO по переменным и общий KMO (вариант A, {p} признаков)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fa_kmo_barplot.png"), dpi=120)
    plt.close()

    print("\n" + "=" * 74)
    print(f"ПРИГОДНОСТЬ ДАННЫХ (вариант A: {p} признаков)")
    print("=" * 74)
    print(f"Наблюдений: {n}, признаков: {p}\n")

    print("КРИТЕРИЙ БАРТЛЕТТА О СФЕРИЧНОСТИ")
    print("  H0: корреляционная матрица единичная (факторы бесполезны)")
    print(f"  chi² = {chi2:.2f}, df = {df_bartlett}, {p_str}")
    print(f"  Вывод: {bartlett_decision}\n")

    print("KMO (КАЙЗЕРА-МЕЙЕРА-ОЛКИНА)")
    print(f"  Общий KMO = {kmo_total:.4f} — {_interpret_kmo(kmo_total)}")
    print(f"  Вывод: {kmo_decision}\n")

    print("MSA ПО ПЕРЕМЕННЫМ")
    print(kmo_df.to_string(index=False))
    problems = kmo_df[~kmo_df["Keep_for_FA"]]["Variable"].tolist()
    if problems:
        print(f"\n  ВНИМАНИЕ: MSA < 0.5 для {problems} — рассмотреть исключение.")
    else:
        print("\n  Все признаки имеют MSA ≥ 0.5.")
    print()

    if bartlett_ok and kmo_total >= 0.6:
        overall = "ДАННЫЕ ПРИГОДНЫ (оба критерия пройдены)."
    elif bartlett_ok and kmo_total >= 0.5:
        overall = "ДАННЫЕ УСЛОВНО ПРИГОДНЫ: Bartlett OK, KMO в серой зоне."
    elif bartlett_ok:
        overall = "KMO < 0.5 — ФА не рекомендуется."
    else:
        overall = "ДАННЫЕ НЕПРИГОДНЫ: Bartlett H0 не отвергается."
    print(f"ИТОГ: {overall}\n")

    return {
        "kmo_total": float(kmo_total),
        "bartlett_chi2": float(chi2),
        "bartlett_p": float(p_value),
        "suitable": bool(bartlett_ok and kmo_total >= 0.5),
    }


# ---------------------------------------------------------------------------
# Определение числа факторов
# ---------------------------------------------------------------------------

def _eigenvalues(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    corr = np.corrcoef(X.values, rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(corr))[::-1]
    return ev, corr


def kaiser_criterion(ev: np.ndarray) -> int:
    return int((ev > 1.0).sum())


def scree_elbow_kneedle(ev: np.ndarray) -> tuple[int, int]:
    n = len(ev)
    x = np.arange(n, dtype=float)
    y = ev.astype(float)
    x_n = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_n = (y - y.min()) / (y.max() - y.min() + 1e-12)
    x1, y1 = x_n[0], y_n[0]
    x2, y2 = x_n[-1], y_n[-1]
    a = y2 - y1
    b = -(x2 - x1)
    c = x2 * y1 - y2 * x1
    dist = np.abs(a * x_n + b * y_n + c) / (np.hypot(a, b) + 1e-12)
    dist[0] = -np.inf
    dist[-1] = -np.inf
    elbow_idx = int(np.argmax(dist))
    return max(1, elbow_idx + 1), elbow_idx


def parallel_analysis(
    X: pd.DataFrame, n_iter: int = 200, percentile: float = 95.0, seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, p = X.shape
    rand_evs = np.zeros((n_iter, p))
    for i in range(n_iter):
        rand = rng.standard_normal((n, p))
        rand_corr = np.corrcoef(rand, rowvar=False)
        rand_evs[i] = np.sort(np.linalg.eigvalsh(rand_corr))[::-1]
    return np.percentile(rand_evs, percentile, axis=0)


def run_factor_count_analysis(d: pd.DataFrame, override: int | None = None) -> int:
    X = d[FA_FEATURES].dropna()
    ev, _ = _eigenvalues(X)
    p = len(ev)

    n_kaiser = kaiser_criterion(ev)
    n_scree, elbow_idx = scree_elbow_kneedle(ev)

    pa_threshold = parallel_analysis(X)
    n_parallel = int((ev > pa_threshold).sum())

    # Консервативный выбор: минимум по всем трём критериям, ограничение [2, MAX]
    n_from_criteria = max(2, min(n_kaiser, n_scree, n_parallel, MAX_FACTORS_CAP))
    n_factors = override if override is not None else n_from_criteria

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

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(1, p + 1)
    ax.plot(x, ev, "o-", color="#333333", linewidth=1.8, markersize=7,
            label="Собственные значения")
    ax.axhline(1.0, color="#d95f5f", linestyle="--", label="Кайзер: порог = 1")
    ax.axvline(n_kaiser + 0.5, color="#d95f5f", linestyle=":",
               alpha=0.7, label=f"Кайзер: n = {n_kaiser}")
    ax.axvline(elbow_idx + 1, color="#2a9d8f", linestyle=":", linewidth=2.0,
               label=f"Осыпь (kneedle): n = {n_scree}")
    ax.scatter([elbow_idx + 1], [ev[elbow_idx]], s=180, marker="^",
               color="#2a9d8f", edgecolor="black", zorder=5)
    ax.plot(x, pa_threshold, "s--", color="#8e7cc3", alpha=0.85, markersize=5,
            label="Параллельный анализ (95%)")
    ax.axvline(n_factors, color="#333333", linestyle="-", linewidth=1.5,
               alpha=0.6, label=f"Выбрано: n = {n_factors}")
    ax.set_xlabel("Номер компоненты")
    ax.set_ylabel("Собственное значение")
    ax.set_title("Критерии Кайзера / осыпи / параллельный анализ — выбор числа факторов")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "factor_count_criteria.png"), dpi=120)
    plt.close()

    print("\n" + "=" * 70)
    print("ВЫБОР ЧИСЛА ФАКТОРОВ")
    print("=" * 70)
    print(table.to_string(index=False))
    print()
    print(f"  Кайзер (eigenvalue > 1)         : n = {n_kaiser}")
    print(f"  Каменистая осыпь (kneedle)      : n = {n_scree}  "
          f"(колено на компоненте {elbow_idx + 1})")
    print(f"  Параллельный анализ (Хорн, 95%) : n = {n_parallel}")
    print(f"  По критериям                    : n = {n_from_criteria}")
    if override is not None:
        print(f"  Переопределено вручную          : n = {override}  (вариант A)")
    print(f"  ИТОГОВОЕ ЧИСЛО ФАКТОРОВ         : n = {n_factors}")
    print("Скри-график сохранён в data/factor_count_criteria.png\n")

    return n_factors


# ---------------------------------------------------------------------------
# Факторный анализ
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
    n_panels = len(loadings)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 5.0))
    if n_panels == 1:
        axes = [axes]
    for ax, (name, ld) in zip(axes, loadings.items()):
        v = max(float(np.abs(ld.values).max()), 1.0)
        sns.heatmap(ld, annot=True, fmt=".2f", cmap="RdBu_r",
                    center=0, vmin=-v, vmax=v, ax=ax,
                    cbar_kws={"shrink": 0.7})
        ax.set_title(name.replace("_", " ").title())
    plt.suptitle(f"Факторные нагрузки (вариант A: {len(FA_FEATURES)} признаков)",
                 y=1.02)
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
                    ax.scatter(sub[xj], sub[yi], s=14, alpha=0.45,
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


def _scatter_pair(scores_df: pd.DataFrame) -> None:
    """Один крупный scatter F1 vs F2 для варианта A."""
    palette = {0: "#d95f5f", 1: "#2a9d8f"}
    labels = {0: "Погиб", 1: "Выжил"}

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for s in [0, 1]:
        sub = scores_df[scores_df["Survived"] == s]
        ax.scatter(sub["F1"], sub["F2"], s=26, alpha=0.55,
                   color=palette[s], label=labels[s],
                   edgecolor="white", linewidth=0.3)
    ax.set_xlabel("F1 — социально-экономический статус (Pclass/Fare)")
    ax.set_ylabel("F2 — семья / пол (SibSp/Parch/Age/Sex)")
    ax.set_title("Диаграмма рассеяния F1 vs F2 (varimax, вариант A)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "factor_scatter_pairs.png"), dpi=120)
    plt.close()


def _check_heywood(communalities: pd.DataFrame) -> pd.DataFrame:
    """Heywood case: коммунальность > 1 — признак перепараметризации."""
    mask = (communalities > HEYWOOD_THRESHOLD).any(axis=1)
    return communalities[mask]


def run_factor_analysis(d: pd.DataFrame, n_factors: int) -> dict:
    if not HAS_FA:
        print("factor_analyzer не установлен — факторный анализ пропущен\n")
        return {}

    X = d[FA_FEATURES].dropna()
    print("=" * 70)
    print(f"ФАКТОРНЫЙ АНАЛИЗ (вариант A)")
    print("=" * 70)
    print(f"  Наблюдений: {X.shape[0]}, признаков: {X.shape[1]}, "
          f"n_factors = {n_factors}")
    print(f"  Признаки: {FA_FEATURES}\n")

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

    # Heywood check
    heywood = _check_heywood(communalities)
    heywood_found = not heywood.empty
    if heywood_found:
        heywood.round(3).to_csv(os.path.join(OUT_DIR, "factor_heywood_cases.csv"))
        print("⚠  HEYWOOD CASE обнаружен:")
        print(heywood.round(3).to_string())
        print()
    else:
        print("✓ Heywood case не обнаружен (все коммунальности ≤ 1.0)\n")

    _heatmap_loadings(loadings)

    # Дисперсия
    variance = pd.DataFrame({
        name: fa.get_factor_variance()[1]
        for name, fa in results.items()
    }, index=[f"F{i+1}" for i in range(n_factors)])
    var_pct = pd.DataFrame({
        name: fa.get_factor_variance()[2]
        for name, fa in results.items()
    }, index=[f"F{i+1}" for i in range(n_factors)])
    variance.round(4).to_csv(os.path.join(OUT_DIR, "factor_variance.csv"))
    var_pct.round(4).to_csv(os.path.join(OUT_DIR, "factor_variance_pct.csv"))

    for name, ld in loadings.items():
        print(f"Нагрузки ({name}):")
        print(_annotate_loadings(ld).to_string())
        print()

    print("Коммунальности:")
    print(communalities.round(3).to_string())
    print()

    print("Дисперсия по факторам (varimax):")
    print(variance.round(4).to_string())
    print()

    # Факторные оценки по varimax
    scores = results["varimax"].transform(X)
    scores_df = pd.DataFrame(scores, index=X.index,
                             columns=[f"F{i+1}" for i in range(n_factors)])
    scores_df["Survived"] = d.loc[X.index, "Survived"].values
    scores_df.round(4).to_csv(os.path.join(OUT_DIR, "factor_scores_varimax.csv"))

    # Корреляции факторов с Survived — главный индикатор полезности
    factor_corr = scores_df.corr()["Survived"].drop("Survived")
    factor_corr.round(4).to_csv(os.path.join(OUT_DIR, "factor_correlations_with_target.csv"))
    print("Корреляции факторов с Survived:")
    for f, v in factor_corr.items():
        print(f"  {f}: r = {v:+.3f}  ({interpret(v)})")
    print()

    # Визуализация
    _scatter_grid(scores_df, n_factors)
    if n_factors >= 2:
        _scatter_pair(scores_df)

    # Сводка
    summary = {
        "n_factors": n_factors,
        "cumulative_variance_varimax": float(
            results["varimax"].get_factor_variance()[2][-1] * 100
        ),
        "heywood_found": heywood_found,
        "factor_corr_with_target": factor_corr.round(4).to_dict(),
    }
    pd.DataFrame([{
        "n_factors": summary["n_factors"],
        "cum_varimax_%": round(summary["cumulative_variance_varimax"], 2),
        "heywood_found": summary["heywood_found"],
        **{f"r_{f}_Survived": v
           for f, v in summary["factor_corr_with_target"].items()},
    }]).to_csv(os.path.join(OUT_DIR, "factor_analysis_summary.csv"), index=False)

    print("=" * 70)
    print("СВОДКА")
    print("=" * 70)
    print(f"  Число факторов               : {n_factors}")
    print(f"  Кумулятивная дисперсия       : "
          f"{summary['cumulative_variance_varimax']:.2f}%")
    print(f"  Heywood case                 : "
          f"{'ДА' if heywood_found else 'НЕТ'}")
    print(f"  Факторные артефакты в data/ сохранены.\n")

    return summary


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ensure_out_dir()
    df = load_data()
    d = prepare_features(df)

    run_correlation_analysis(d)
    suitability = run_suitability_analysis(d)
    n_factors = run_factor_count_analysis(d, override=N_FACTORS_OVERRIDE)
    fa_summary = run_factor_analysis(d, n_factors=n_factors)

    print("=" * 70)
    print("ИТОГОВЫЙ ОТЧЁТ (вариант A)")
    print("=" * 70)
    if suitability:
        print(f"  KMO                          : {suitability['kmo_total']:.3f}")
        print(f"  Bartlett p                   : {suitability['bartlett_p']:.4g}")
    print(f"  Число факторов               : {n_factors}")
    if fa_summary:
        print(f"  Кумулятивная дисперсия       : "
              f"{fa_summary['cumulative_variance_varimax']:.2f}%")
        print(f"  Heywood case                 : "
              f"{'ДА' if fa_summary['heywood_found'] else 'НЕТ'}")
        for f, v in fa_summary["factor_corr_with_target"].items():
            print(f"  Корреляция {f} с Survived     : {v:+.3f}")
    print(f"\nВсе артефакты сохранены в папку '{OUT_DIR}/'")


if __name__ == "__main__":
    main()