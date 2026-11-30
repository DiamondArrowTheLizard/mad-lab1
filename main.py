"""
main.py
Корреляционный анализ датасета Titanic.

Запуск:
    python main.py
Требуется файл Titanic-Dataset.csv в той же директории.
"""

import numpy as np
import pandas as pd


def load_data(path: str = "Titanic-Dataset.csv") -> pd.DataFrame:
    """Загружает датасет и возвращает DataFrame."""
    df = pd.read_csv(path)
    print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов\n")
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Готовит числовые признаки для корреляционного анализа.
    - Кодирует Sex и Embarked в числовой вид.
    - Создаёт FamilySize.
    - Pclass оставляем как порядковый числовой признак.
    """
    d = df.copy()

    # Бинарное кодирование пола
    d["Sex_male"] = (d["Sex"] == "male").astype(int)

    # One-hot для порта посадки (пропуски -> отдельная категория)
    d["Embarked"] = d["Embarked"].fillna("Unknown")
    d = pd.concat(
        [d, pd.get_dummies(d["Embarked"], prefix="Emb", dtype=int)],
        axis=1,
    )

    # Производные признаки
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)

    # Заполнение пропусков возраста медианой (для корреляций)
    d["Age"] = d["Age"].fillna(d["Age"].median())

    return d


NUMERIC_COLS = [
    "Survived",
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "Sex_male",
    "Emb_C",
    "Emb_Q",
    "Emb_S",
    "Emb_Unknown",
]


def correlation_matrix(d: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Считает корреляционную матрицу по выбранным числовым признакам."""
    cols = [c for c in NUMERIC_COLS if c in d.columns]
    return d[cols].corr(method=method)


def correlation_with_target(corr: pd.DataFrame, target: str = "Survived") -> pd.Series:
    """Возвращает корреляции каждого признака с целевой переменной, по убыванию |r|."""
    s = corr[target].drop(target)
    return s.reindex(s.abs().sort_values(ascending=False).index)


def top_pairs(corr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Топ-n пар признаков с наибольшей абсолютной корреляцией
    (без диагонали и без дублирования пар).
    """
    c = corr.where(~np.eye(len(corr), dtype=bool))
    stacked = c.abs().stack()
    # Оставляем только верхний треугольник, чтобы не дублировать пары
    np.triu(np.ones(c.shape, dtype=bool), k=1).T.flatten()
    pairs = (
        pd.DataFrame(
            {
                "pair": [
                    f"{a} ~ {b}"
                    for a, b in stacked.index
                ],
                "corr": [
                    c.loc[a, b] for a, b in stacked.index
                ],
                "abs_corr": stacked.values,
            }
        )
        .drop_duplicates("pair")
        .sort_values("abs_corr", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
    return pairs


def interpret(value: float) -> str:
    """Словесная интерпретация силы корреляции (по шкале Чеддока)."""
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


def main() -> None:
    df = load_data()
    d = prepare_features(df)

    # 1) Пирсоновская корреляция
    pearson = correlation_matrix(d, method="pearson")

    print("=" * 70)
    print("МАТРИЦА КОРРЕЛЯЦИЙ ПИРСОНА")
    print("=" * 70)
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(pearson.round(3))
    print()

    # 2) Корреляции с целевой переменной
    print("=" * 70)
    print("КОРРЕЛЯЦИИ С Survived (по убыванию |r|)")
    print("=" * 70)
    target_corr = correlation_with_target(pearson)
    for feat, val in target_corr.items():
        print(f"{feat:<12} r = {val:+.3f}   ({interpret(val)})")
    print()

    # 3) Самые сильные пары признаков
    print("=" * 70)
    print("ТОП-10 СИЛЬНЕЙШИХ ПАР ПРИЗНАКОВ")
    print("=" * 70)
    print(top_pairs(pearson, n=10).to_string(index=False))
    print()

    # 4) Спирмен (устойчив к выбросам и нелинейности монотонного типа)
    spearman = correlation_matrix(d, method="spearman")
    print("=" * 70)
    print("КОРРЕЛЯЦИИ СПИРМЕНА С Survived")
    print("=" * 70)
    print(correlation_with_target(spearman).round(3).to_string())
    print()

    # 5) Сохранение матрицы
    pearson.round(4).to_csv("correlation_matrix.csv")
    print("Матрица корреляций сохранена в correlation_matrix.csv")


if __name__ == "__main__":
    main()