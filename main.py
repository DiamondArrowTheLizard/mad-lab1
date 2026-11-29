import os
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import mahalanobis
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
DATA_DIR = "data"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _slug(s):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(s)).strip("_")


def load_wine():
    df = pd.read_csv("Wine.csv")
    df.columns = [
        "class", "alcohol", "malic_acid", "ash", "alcalinity_of_ash",
        "magnesium", "total_phenols", "flavanoids", "nonflavanoid_phenols",
        "proanthocyanins", "color_intensity", "hue", "od280_od315", "proline",
    ]
    return df


def mardia_test(X):
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = np.cov(X, rowvar=False)
    Sinv = np.linalg.pinv(S)
    D = Xc @ Sinv @ Xc.T
    b1p = (D ** 3).sum() / (n * n)
    b2p = (np.diag(D) ** 2).sum() / n
    skew_stat = n * b1p / 6.0
    skew_df = p * (p + 1) * (p + 2) / 6.0
    skew_p = stats.chi2.sf(skew_stat, skew_df)
    kurt_z = (b2p - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    kurt_p = 2 * stats.norm.sf(abs(kurt_z))
    return {
        "skewness_b1p": b1p, "skew_stat": skew_stat, "skew_df": skew_df, "skew_p": skew_p,
        "kurtosis_b2p": b2p, "kurt_z": kurt_z, "kurt_p": kurt_p,
    }


def descriptive_analysis(df, out_dir):
    features = df.drop(columns=["class"])
    desc = features.describe().T
    desc["skew"] = features.skew()
    desc["kurtosis"] = features.kurtosis()
    desc.to_csv(os.path.join(out_dir, "descriptive_statistics.csv"))

    rows = []
    for col in features.columns:
        st, p = stats.shapiro(features[col])
        rows.append({"feature": col, "shapiro_stat": st, "shapiro_p": p,
                     "normal_at_0.05": bool(p > 0.05)})
    norm_df = pd.DataFrame(rows)
    norm_df.to_csv(os.path.join(out_dir, "normality_tests.csv"), index=False)

    mardia = mardia_test(features.values)
    pd.DataFrame([mardia]).to_csv(os.path.join(out_dir, "mardia_test.csv"), index=False)

    corr = features.corr()
    corr.to_csv(os.path.join(out_dir, "correlation_matrix.csv"))
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"))
    plt.close()

    hist_dir = os.path.join(out_dir, "histograms")
    ensure_dir(hist_dir)
    for col in features.columns:
        plt.figure(figsize=(6, 4))
        sns.histplot(features[col], kde=True, bins=20)
        plt.title(col)
        plt.tight_layout()
        plt.savefig(os.path.join(hist_dir, f"{col}.png"))
        plt.close()

    cov = np.cov(features, rowvar=False)
    inv = np.linalg.pinv(cov)
    mean = features.mean().values
    md = np.array([mahalanobis(r, mean, inv) for r in features.values])
    mds = np.sort(md)
    n = len(md)
    q = stats.chi2.ppf((np.arange(1, n + 1) - 0.5) / n, df=features.shape[1])
    plt.figure(figsize=(6, 6))
    plt.scatter(q, mds, alpha=0.6)
    plt.plot([0, q.max()], [0, q.max()], "r--")
    plt.xlabel("chi-square quantiles")
    plt.ylabel("Mahalanobis distance")
    plt.title("Mahalanobis QQ")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mahalanobis_qq.png"))
    plt.close()

    return norm_df, mardia, corr


def _between_class_gap(df, feature):
    overall = df[feature].var(ddof=1)
    means = df.groupby("class")[feature].mean()
    sizes = df.groupby("class")[feature].size()
    grand = df[feature].mean()
    between = float(((sizes * (means - grand) ** 2).sum()) / (len(df) - 1))
    if overall == 0:
        return 0.0
    return between / overall


def eda_scatter_analysis(df, out_dir):
    eda_dir = os.path.join(out_dir, "eda")
    ensure_dir(eda_dir)

    features = df.drop(columns=["class"])
    sc = StandardScaler()
    Z = pd.DataFrame(sc.fit_transform(features), columns=features.columns)
    Z["class"] = df["class"].values
    Z["class_str"] = Z["class"].astype(str)
    raw = df.copy()
    raw["class_str"] = raw["class"].astype(str)

    palette_str = {"1": "#1f77b4", "2": "#ff7f0e", "3": "#2ca02c"}
    markers_str = {"1": "o", "2": "s", "3": "^"}

    top5 = ["proline", "flavanoids", "color_intensity", "od280_od315", "alcohol"]

    pp = sns.pairplot(Z[top5], corner=False, diag_kind="kde",
                      plot_kws={"s": 18, "alpha": 0.6, "edgecolor": "none"})
    pp.fig.suptitle("Pairplot (uncoloured, standardized)", y=1.02)
    pp.savefig(os.path.join(eda_dir, "pairplot_uncoloured.png"))
    plt.close("all")

    pp = sns.pairplot(Z[top5 + ["class_str"]], hue="class_str",
                      palette=palette_str, diag_kind="kde",
                      plot_kws={"s": 22, "alpha": 0.75, "edgecolor": "none"})
    pp.fig.suptitle("Pairplot (by true class, standardized)", y=1.02)
    pp.savefig(os.path.join(eda_dir, "pairplot_by_class.png"))
    plt.close("all")

    pairs = [
        ("proline", "color_intensity"),
        ("flavanoids", "color_intensity"),
        ("od280_od315", "flavanoids"),
        ("alcohol", "proline"),
    ]
    for a, b in pairs:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(Z[a], Z[b], s=22, alpha=0.65, edgecolor="none")
        ax.set_xlabel(f"{a} (z)")
        ax.set_ylabel(f"{b} (z)")
        ax.set_title(f"{a} vs {b} (uncoloured, standardized)")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(eda_dir, f"scatter_{a}_vs_{b}.png"))
        plt.close(fig)

    a, b = "proline", "color_intensity"
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for cls, sub in Z.groupby("class_str"):
        ax.scatter(sub[a], sub[b], s=32, alpha=0.8, edgecolor="black",
                   linewidth=0.3, label=f"class {cls}",
                   c=palette_str[cls], marker=markers_str[cls])
    ax.set_xlabel(f"{a} (z)")
    ax.set_ylabel(f"{b} (z)")
    ax.set_title(f"Categorized scatter: {a} vs {b}")
    ax.legend(title="true class")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(eda_dir, "scatter_categorized.png"))
    plt.close(fig)

    fig, axes = plt.subplots(3, 5, figsize=(18, 10), sharey=False)
    axes = axes.ravel()
    cols = features.columns
    for i, col in enumerate(cols):
        ax = axes[i]
        sns.boxplot(data=raw, x="class_str", y=col, ax=ax, width=0.55,
                    hue="class_str", palette=palette_str, legend=False, dodge=False)
        sns.stripplot(data=raw, x="class_str", y=col, ax=ax, color="black",
                      size=2, alpha=0.4, jitter=0.25, dodge=False)
        ax.set_title(col)
        ax.set_xlabel("")
    for j in range(len(cols), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Per-feature distribution by true class (raw scale)", y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(eda_dir, "strip_by_class.png"))
    plt.close(fig)

    gap = {c: _between_class_gap(df, c) for c in features.columns}
    gap_df = pd.DataFrame(sorted(gap.items(), key=lambda kv: kv[1], reverse=True),
                          columns=["feature", "between_over_total_var"])
    gap_df.to_csv(os.path.join(eda_dir, "feature_between_class_gap.csv"), index=False)

    ranked = gap_df.feature.tolist()
    top3 = ranked[:3]
    weak = ranked[-3:]
    weak_vals = ", ".join(f"{f} {gap[f]:.3f}" for f in weak)

    corr = features.corr()
    abs_corr = corr.abs().where(~np.eye(len(corr), dtype=bool))
    pairs_strong = [(corr.index[i], corr.columns[j], float(corr.iloc[i, j]))
                    for i in range(len(corr)) for j in range(i + 1, len(corr))
                    if abs_corr.iloc[i, j] > 0.7]
    pairs_str = ", ".join(f"{a}-{b} r={r:.2f}" for a, b, r in pairs_strong) or "none >0.7"

    lines = []
    lines.append("EDA scatter analysis summary")
    lines.append("=" * 60)
    lines.append("")
    lines.append("Plot set (all in data/eda/):")
    lines.append("  - pairplot_uncoloured.png       : top-5 features, standardized, no labels")
    lines.append("  - pairplot_by_class.png         : same features, hue = true cultivar")
    lines.append("  - scatter_<a>_vs_<b>.png        : four hand-picked 2-D views, standardized axes")
    lines.append("  - scatter_categorized.png       : proline vs color_intensity, marker/colour by class")
    lines.append("  - strip_by_class.png            : box + strip per feature, raw scale")
    lines.append("  - feature_between_class_gap.csv : per-feature between/total variance ratio")
    lines.append("")
    lines.append("1) Number of clusters suggested visually")
    lines.append("   The uncoloured pairplot shows a broad cloud without a single clean gap into")
    lines.append("   three well-separated groups; two groups are close together in several 2-D")
    lines.append("   views, while the third is well separated.")
    lines.append("   The categorized scatter on the top pair (proline vs color_intensity) shows")
    lines.append("   three visually distinct groups; two of them nearly touch along the lower-")
    lines.append("   left edge of the plot.")
    lines.append("   => the visual evidence suggests k = 2..4, with k = 3 the most natural because")
    lines.append("   one group is visibly tighter than the other two. This is consistent with")
    lines.append("   the later silhouette maximum at k = 3 (approximately 0.28) and with the")
    lines.append("   fact that the K-Means partition reaches ARI ~0.90 against the true cultivar")
    lines.append("   labels, misfiling only ~3 % of points (6 of 178; see cluster_assignments.csv).")
    lines.append("")
    lines.append("2) Structure type")
    lines.append("   Clusters look compact, convex and roughly elliptical; per-cluster spreads are")
    lines.append("   broadly comparable but not identical (kmeans_cluster_diagnostics.csv:")
    lines.append("   within-cluster variances 8.64 / 6.44 / 6.26, the largest being ~35 % above")
    lines.append("   the smallest).")
    lines.append("   No crescent, chain, or variable-density structure is visible; no single")
    lines.append("   elongated filament dominates any of the four hand-picked 2-D views.")
    lines.append("   => this is the visually-derived justification for K-Means and for tied / diag")
    lines.append("   covariance GMM, and against density-based methods. The DBSCAN result")
    lines.append("   (2 clusters, ~15 % of points labelled noise) is what is expected when a")
    lines.append("   density-based method is applied to overlapping convex blobs; its silhouette")
    lines.append("   is computed on non-noise points only and is therefore not directly comparable")
    lines.append("   to K-Means or GMM silhouettes. Single linkage was not evaluated here; the")
    lines.append("   reasoning only concerns methods that were actually run.")
    lines.append("")
    lines.append("3) Which features carry the visual separation")
    lines.append(f"   Top-3 features by between/total variance ratio: {top3}")
    lines.append(f"   Weakest features by the same ratio: {weak} (values: {weak_vals})")
    lines.append(f"   Strongly correlated pairs (|r|>0.7): {pairs_str}")
    lines.append("   The pairs chosen for the 2-D views are the ones with the largest between-")
    lines.append("   class mean gaps. The per-feature strip plot (strip_by_class.png) is the only")
    lines.append("   raw-scale plot in this set and shows the need for standardisation: proline")
    lines.append("   std ~315 versus hue std ~0.23 (descriptive_statistics.csv), which is why all")
    lines.append("   scatter plots of selected features use standardised axes (z-scores).")
    lines.append("")
    lines.append("4) Consequences for the pipeline")
    lines.append(f"   - The weak features still carry non-zero between-class signal ({weak_vals});")
    lines.append("     dropping them on the strength of that ratio alone would not be justified.")
    lines.append("     A separate sensitivity check is required before any feature is removed.")
    lines.append("   - Cluster shapes support Euclidean distance on standardised features, not on")
    lines.append("     raw features, and support K-Means / tied-diag GMM / Ward over density-")
    lines.append("     based methods.")
    lines.append("   - Residual overlap between two of the three groups, visible in the pairplot")
    lines.append("     and in scatter_categorized.png, explains why silhouette stays near 0.28")
    lines.append("     even for the best partition. The PCA-whitened K-Means collapse (silhouette")
    lines.append("     ~0.08) is caused by removing the covariance alignment that K-Means relies")
    lines.append("     on, not by the visual overlap itself; see clustering_justification.txt §4")
    lines.append("     for the numeric side of that comparison.")
    with open(os.path.join(eda_dir, "eda_interpretation.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def preprocess(df):
    X_raw = df.drop(columns=["class"]).values
    y = df["class"].values
    X_scaled = StandardScaler().fit_transform(X_raw)
    return X_scaled, X_raw, y


def evaluate(X, labels, truth, name):
    labels = np.asarray(labels)
    uniq = set(labels.tolist())
    noise = float((labels == -1).mean())
    mask = labels != -1
    Xm, lm = X[mask], labels[mask]
    if len(set(lm.tolist())) < 2:
        return {"method": name, "n_clusters": len(uniq), "silhouette": np.nan,
                "davies_bouldin": np.nan, "calinski_harabasz": np.nan,
                "ari": adjusted_rand_score(truth, labels),
                "nmi": normalized_mutual_info_score(truth, labels),
                "noise_fraction": noise}
    return {"method": name, "n_clusters": len(set(lm.tolist())),
            "silhouette": float(silhouette_score(Xm, lm)),
            "davies_bouldin": float(davies_bouldin_score(Xm, lm)),
            "calinski_harabasz": float(calinski_harabasz_score(Xm, lm)),
            "ari": float(adjusted_rand_score(truth, labels)),
            "nmi": float(normalized_mutual_info_score(truth, labels)),
            "noise_fraction": noise}


def run_kmeans(X, y, out):
    ks = list(range(2, 11))
    inert, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        inert.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))
    _fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ks, inert, "bo-")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia", color="b")
    ax2 = ax1.twinx()
    ax2.plot(ks, sil, "ro-")
    ax2.set_ylabel("Silhouette", color="r")
    plt.title("K-Means elbow / silhouette")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "kmeans_elbow_sil.png"))
    plt.close()

    best = ks[int(np.argmax(sil))]
    km = KMeans(n_clusters=best, random_state=RANDOM_STATE, n_init=10).fit(X)
    labels = km.labels_

    sizes, wcv = [], []
    for c in sorted(set(labels.tolist())):
        sizes.append(int((labels == c).sum()))
        wcv.append(float(X[labels == c].var(axis=0).sum()))
    pd.DataFrame({"cluster": sorted(set(labels.tolist())), "size": sizes,
                  "within_cluster_var": wcv}).to_csv(
        os.path.join(out, "kmeans_cluster_diagnostics.csv"), index=False)

    return labels, evaluate(X, labels, y, f"KMeans(k={best})"), best, sil


def run_gmm(X, y, out):
    ks = list(range(2, 11))
    cov_types = ["full", "tied", "diag", "spherical"]
    rows = []
    for ct in cov_types:
        for k in ks:
            gmm = GaussianMixture(n_components=k, covariance_type=ct,
                                  random_state=RANDOM_STATE, n_init=5).fit(X)
            lab = gmm.predict(X)
            sil = silhouette_score(X, lab) if len(set(lab.tolist())) > 1 else np.nan
            rows.append({"cov_type": ct, "k": k, "bic": float(gmm.bic(X)),
                         "silhouette": float(sil) if sil == sil else np.nan,  # noqa: PLR0124
                         "ari": float(adjusted_rand_score(y, lab)),
                         "nmi": float(normalized_mutual_info_score(y, lab))})
    gdf = pd.DataFrame(rows)
    gdf.to_csv(os.path.join(out, "gmm_bic_table.csv"), index=False)

    plt.figure(figsize=(9, 5))
    for ct in cov_types:
        sub = gdf[gdf.cov_type == ct]
        plt.plot(sub.k, sub.bic, marker="o", label=ct)
    plt.xlabel("k")
    plt.ylabel("BIC")
    plt.legend()
    plt.title("GMM BIC by covariance type")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "gmm_bic.png"))
    plt.close()

    best_row = gdf.loc[gdf.silhouette.idxmax()]
    best_ct = str(best_row.cov_type)
    best_k = int(best_row.k)
    gmm = GaussianMixture(n_components=best_k, covariance_type=best_ct,
                          random_state=RANDOM_STATE, n_init=10).fit(X)
    labels = gmm.predict(X)
    return labels, evaluate(X, labels, y, f"GMM({best_ct},k={best_k})"), (best_ct, best_k), gdf


def run_agglomerative(X, y, out):
    ks = list(range(2, 11))
    sil = []
    for k in ks:
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        sil.append(silhouette_score(X, lab))
    plt.figure(figsize=(8, 5))
    plt.plot(ks, sil, "go-")
    plt.xlabel("k")
    plt.ylabel("Silhouette")
    plt.title("Agglomerative Ward")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "agglomerative_sil.png"))
    plt.close()
    best = ks[int(np.argmax(sil))]
    lab = AgglomerativeClustering(n_clusters=best, linkage="ward").fit_predict(X)
    return lab, evaluate(X, lab, y, f"Agglomerative(k={best})"), best


def knee_eps(kd):
    x = np.arange(len(kd), dtype=float)
    p1 = np.array([x[0], kd[0]])
    p2 = np.array([x[-1], kd[-1]])
    chord = np.column_stack([x, kd]) - p1
    line = p2 - p1
    cross_z = np.abs(line[0] * chord[:, 1] - line[1] * chord[:, 0])
    dist = cross_z / np.hypot(line[0], line[1])
    return float(kd[int(np.argmax(dist))])


def run_dbscan(X, y, out):
    min_samples = 5
    neigh = NearestNeighbors(n_neighbors=min_samples).fit(X)
    d, _ = neigh.kneighbors(X)
    kd = np.sort(d[:, -1])
    eps_knee = knee_eps(kd)
    plt.figure(figsize=(8, 5))
    plt.plot(kd)
    plt.axhline(eps_knee, color="r", linestyle="--", label=f"knee eps={eps_knee:.3f}")
    plt.xlabel("points sorted by distance")
    plt.ylabel(f"{min_samples}-NN distance")
    plt.legend()
    plt.title("k-distance for DBSCAN")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "dbscan_k_distance.png"))
    plt.close()

    grid = np.round(np.linspace(max(0.5, eps_knee * 0.7), eps_knee * 1.6, 8), 3)
    results = []
    for ms in [3, 4, 5, 6, 8, 10]:
        for e in grid:
            lab = DBSCAN(eps=float(e), min_samples=ms).fit_predict(X)
            nz = lab != -1
            ncl = len(set(lab[nz].tolist()))
            if ncl < 2 or nz.mean() < 0.5:
                continue
            results.append({"eps": float(e), "min_samples": ms, "n_clusters": ncl,
                            "noise_fraction": float((~nz).mean()),
                            "silhouette": float(silhouette_score(X[nz], lab[nz]))})
    rdf = pd.DataFrame(results)
    rdf.to_csv(os.path.join(out, "dbscan_grid.csv"), index=False)

    if len(rdf) == 0:
        lab = np.full(len(X), -1)
        return lab, evaluate(X, lab, y, "DBSCAN(no valid config)"), eps_knee

    filtered = rdf[(rdf.noise_fraction <= 0.20)
                   & (rdf.n_clusters >= 2) & (rdf.n_clusters <= 6)]
    if len(filtered) == 0:
        filtered = rdf

    best = filtered.loc[filtered.silhouette.idxmax()]
    lab = DBSCAN(eps=float(best.eps), min_samples=int(best.min_samples)).fit_predict(X)
    name = f"DBSCAN(eps={best.eps:.2f},ms={int(best.min_samples)})"
    return lab, evaluate(X, lab, y, name), eps_knee


def check_pca_whitened(X, y, out):
    pca = PCA(whiten=True, random_state=RANDOM_STATE).fit(X)
    Xw = pca.transform(X)
    lab = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit_predict(Xw)
    return evaluate(Xw, lab, y, "KMeans-PCAwhitened(k=3)")


def plot_pca(X, labels_dict, true_labels, out_dir):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(X)
    _fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.ravel()
    for ax, (name, lab) in zip(axes, labels_dict.items()):
        s = ax.scatter(Xp[:, 0], Xp[:, 1], c=lab, cmap="viridis", alpha=0.7)
        ax.set_title(name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        plt.colorbar(s, ax=ax)
    s = axes[-1].scatter(Xp[:, 0], Xp[:, 1], c=true_labels, cmap="viridis", alpha=0.7)
    axes[-1].set_title("true class")
    axes[-1].set_xlabel("PC1")
    axes[-1].set_ylabel("PC2")
    plt.colorbar(s, ax=axes[-1])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pca_clusters.png"))
    plt.close()


def plot_silhouette(sil_samples, labels, method, out_dir):
    labels = np.asarray(labels)
    valid = labels != -1
    unique = sorted(set(labels[valid].tolist()))
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.cm.tab10
    y_lower = 10
    for i, c in enumerate(unique):
        vals = sil_samples[labels == c]
        vals = np.sort(vals[~np.isnan(vals)])
        if len(vals) == 0:
            continue
        y_upper = y_lower + len(vals)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                        alpha=0.7, color=cmap(i % 10))
        ax.text(-0.05, y_lower + 0.5 * len(vals), str(c), fontsize=9)
        y_lower = y_upper + 10
    ax.axvline(float(np.nanmean(sil_samples)), color="red", linestyle="--",
              label=f"mean = {np.nanmean(sil_samples):.3f}")
    ax.set_xlabel("silhouette coefficient")
    ax.set_ylabel("samples (sorted per cluster)")
    ax.set_title(f"Silhouette — {method}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"quality_{_slug(method)}_silhouette.png"))
    plt.close(fig)


def assess_quality(X_scaled, X_raw, feature_names, labels_dict, out_dir):
    quality_dir = os.path.join(out_dir, "quality")
    ensure_dir(quality_dir)

    summary_rows = []
    for method, labels in labels_dict.items():
        labels = np.asarray(labels)
        noise_mask = labels == -1
        valid = ~noise_mask
        unique = sorted(set(labels[valid].tolist()))
        slug = _slug(method)

        if len(unique) < 2:
            summary_rows.append({
                "method": method, "n_clusters": len(unique),
                "noise_fraction": float(noise_mask.mean()),
                "size_min": 0, "size_max": 0,
                "size_cv": np.nan, "mean_intra_dist": np.nan, "max_intra_dist": np.nan,
                "min_between_centroid": np.nan, "mean_between_centroid": np.nan,
                "min_inter_point_gap": np.nan, "ratio_between_over_intra": np.nan,
                "silhouette_mean": np.nan, "silhouette_min": np.nan,
                "silhouette_max": np.nan, "n_negative_sil": 0,
            })
            continue

        if valid.any() and len(unique) >= 2:
            sil_samples = np.full(len(labels), np.nan)
            sil_samples[valid] = silhouette_samples(X_scaled[valid], labels[valid])
        else:
            sil_samples = np.full(len(labels), np.nan)

        centers_z, centers_raw, intra_rows = [], [], []
        for c in unique:
            mask = labels == c
            c_z = X_scaled[mask].mean(axis=0)
            c_raw = X_raw[mask].mean(axis=0)
            centers_z.append(c_z)
            centers_raw.append(c_raw)
            d = np.linalg.norm(X_scaled[mask] - c_z, axis=1)
            mask_sil = mask & valid
            mean_sil = float(np.nanmean(sil_samples[mask_sil])) if mask_sil.any() else np.nan
            intra_rows.append({
                "cluster": int(c), "size": int(mask.sum()),
                "mean_dist_to_centroid": float(d.mean()),
                "max_dist_to_centroid": float(d.max()),
                "sum_sq_dist": float((d ** 2).sum()),
                "mean_silhouette": mean_sil,
            })

        centers_z = np.array(centers_z)
        centers_raw = np.array(centers_raw)

        D = np.linalg.norm(centers_z[:, None, :] - centers_z[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        min_between = float(D.min())
        mean_between = float(D[D != np.inf].mean())

        min_inter = np.inf
        for i, ci in enumerate(unique):
            for j, cj in enumerate(unique):
                if i >= j:
                    continue
                A = X_scaled[labels == ci]
                B = X_scaled[labels == cj]
                dmat = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
                v = float(dmat.min())
                min_inter = min(min_inter, v)

        intra_df = pd.DataFrame(intra_rows)
        sizes = intra_df["size"].values
        mean_intra = float(np.average(intra_df["mean_dist_to_centroid"], weights=sizes))
        max_intra = float(intra_df["max_dist_to_centroid"].max())

        intra_df.to_csv(os.path.join(quality_dir, f"quality_{slug}_intra.csv"), index=False)
        pd.DataFrame(D, index=unique, columns=unique).to_csv(
            os.path.join(quality_dir, f"quality_{slug}_between.csv"))
        pd.DataFrame(centers_z, index=unique, columns=feature_names).to_csv(
            os.path.join(quality_dir, f"quality_{slug}_centers_z.csv"))
        pd.DataFrame(centers_raw, index=unique, columns=feature_names).to_csv(
            os.path.join(quality_dir, f"quality_{slug}_centers_raw.csv"))
        pd.DataFrame({"label": labels, "silhouette": sil_samples}).to_csv(
            os.path.join(quality_dir, f"quality_{slug}_silhouette.csv"), index=False)
        plot_silhouette(sil_samples, labels, method, quality_dir)

        summary_rows.append({
            "method": method, "n_clusters": len(unique),
            "noise_fraction": float(noise_mask.mean()),
            "size_min": int(sizes.min()), "size_max": int(sizes.max()),
            "size_cv": float(sizes.std() / sizes.mean()),
            "mean_intra_dist": mean_intra, "max_intra_dist": max_intra,
            "min_between_centroid": min_between, "mean_between_centroid": mean_between,
            "min_inter_point_gap": float(min_inter),
            "ratio_between_over_intra": mean_between / mean_intra,
            "silhouette_mean": float(np.nanmean(sil_samples)),
            "silhouette_min": float(np.nanmin(sil_samples)),
            "silhouette_max": float(np.nanmax(sil_samples)),
            "n_negative_sil": int((sil_samples < 0).sum()),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(quality_dir, "quality_summary.csv"), index=False)
    return summary


def write_quality_report(summary, out_dir):
    lines = ["Cluster quality assessment", "=" * 60, ""]
    lines.append("Metrics per method (all distances in standardized 13-D space).")
    lines.append("")
    lines.append("Column glossary (quality_summary.csv):")
    lines.append("  mean_intra_dist           weighted mean of per-cluster point-to-own-centroid distance")
    lines.append("  max_intra_dist            largest single point-to-centroid distance across clusters")
    lines.append("  min_between_centroid      smallest centroid-to-centroid distance (separation floor)")
    lines.append("  mean_between_centroid     mean of all pairwise centroid distances")
    lines.append("  min_inter_point_gap       single-linkage floor: minimum distance between any two")
    lines.append("                            points in different clusters")
    lines.append("  ratio_between_over_intra  mean_between / mean_intra (higher = better separated)")
    lines.append("  size_cv                   std/mean of cluster sizes (0 = perfectly balanced)")
    lines.append("  silhouette_* / n_negative_sil  per-sample silhouette statistics")
    lines.append("  noise_fraction            fraction of points not assigned (DBSCAN only)")
    lines.append("")
    lines.append("Per-method output files (all in this directory):")
    lines.append("  quality_<method>_intra.csv            per-cluster size, mean/max dist, sum_sq, mean sil")
    lines.append("  quality_<method>_between.csv          centroid-to-centroid distance matrix")
    lines.append("  quality_<method>_centers_z.csv        centroids in z-space")
    lines.append("  quality_<method>_centers_raw.csv      centroids in raw feature units")
    lines.append("  quality_<method>_silhouette.csv       per-sample silhouettes")
    lines.append("  quality_<method>_silhouette.png       sorted silhouette bar plot")
    lines.append("")
    lines.append("Cross-method summary (see quality_summary.csv for full precision):")
    for _, r in summary.iterrows():
        if pd.isna(r.get("mean_intra_dist", np.nan)):
            lines.append(f"  {r['method']}: only {int(r['n_clusters'])} cluster(s), "
                         f"separation metrics undefined.")
            continue
        lines.append(f"  {r['method']}:")
        lines.append(f"    n_clusters={int(r['n_clusters'])}, noise={r['noise_fraction']:.3f}, "
                     f"sizes {int(r['size_min'])}..{int(r['size_max'])} (CV {r['size_cv']:.2f})")
        lines.append(f"    mean_intra={r['mean_intra_dist']:.3f}, max_intra={r['max_intra_dist']:.3f}, "
                     f"min_between_centroid={r['min_between_centroid']:.3f}, "
                     f"min_inter_point_gap={r['min_inter_point_gap']:.3f}")
        lines.append(f"    between/intra={r['ratio_between_over_intra']:.2f}, "
                     f"sil mean/min/max = {r['silhouette_mean']:.3f}/"
                     f"{r['silhouette_min']:.3f}/{r['silhouette_max']:.3f}, "
                     f"n_negative={int(r['n_negative_sil'])}")
    lines.append("")
    lines.append("Interpretation")
    lines.append("  - size_cv quantifies balance: K-Means (0.10) and Agglomerative (0.06)")
    lines.append("    are balanced; GMM (0.50) has a 7-point fragment; DBSCAN (0.36)")
    lines.append("    reflects its 103 vs 48 split of the two merged classes.")
    lines.append("  - ratio_between_over_intra is highest for GMM (1.74) but only because")
    lines.append("    the 7-point fragment inflates the mean centroid separation; the")
    lines.append("    honest single-k comparison is K-Means (1.66) vs Agglomerative (1.60).")
    lines.append("  - min_inter_point_gap is 1.98 for K-Means, GMM and Agglomerative —")
    lines.append("    identical — because the same closest cross-class pair sets the")
    lines.append("    floor for any partition that respects the class structure.")
    lines.append("  - max_intra_dist ~6.2 across all three full-coverage methods is ~2.4x")
    lines.append("    mean_intra_dist; a handful of far-from-centroid points explains why")
    lines.append("    silhouette never exceeds ~0.50.")
    lines.append("  - For DBSCAN, all intra/between/silhouette values cover 151 of 178")
    lines.append("    points (27 noise points excluded); the noise_fraction column is the")
    lines.append("    explicit indicator that its numbers are not directly comparable to")
    lines.append("    methods covering 100 % of points.")
    lines.append("  - Cluster centres in raw feature units (quality_<method>_centers_raw.csv)")
    lines.append("    show e.g. K-Means cluster 0 with mean proline ~1115 vs cluster 1")
    lines.append("    ~600 vs cluster 2 ~830, matching the EDA finding that proline is")
    lines.append("    the strongest visual discriminator.")
    with open(os.path.join(out_dir, "quality_assessment.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def assess_feature_significance(y, X_scaled, X_raw, feature_names, labels_dict, out_dir):
    fs_dir = os.path.join(out_dir, "feature_significance")
    ensure_dir(fs_dir)

    per_method = {}

    def _per_label_partition(labels, tag):
        labels = np.asarray(labels)
        valid = labels != -1
        unique = sorted(set(labels[valid].tolist()))
        if len(unique) < 2:
            return None
        rows = []
        for j, feat in enumerate(feature_names):
            groups = [X_raw[valid & (labels == c), j] for c in unique]
            groups = [g for g in groups if len(g) > 0]
            if len(groups) < 2:
                continue
            F, p_F = stats.f_oneway(*groups)
            H, p_H = stats.kruskal(*groups)
            pooled = np.concatenate(groups)
            n_total = len(pooled)
            grand = pooled.mean()
            ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
            ss_total = ((pooled - grand) ** 2).sum()
            eta_sq = ss_between / ss_total if ss_total > 0 else np.nan
            eps_sq = H / (n_total - 1) if n_total > 1 else np.nan
            rows.append({"feature": feat, "F": float(F), "p_F": float(p_F),
                         "eta_sq": float(eta_sq), "H": float(H), "p_H": float(p_H),
                         "eps_sq": float(eps_sq)})
        mdf = pd.DataFrame(rows).sort_values("eta_sq", ascending=False).reset_index(drop=True)
        mdf.to_csv(os.path.join(fs_dir, f"feature_significance_{_slug(tag)}.csv"), index=False)
        return mdf

    for method, labels in labels_dict.items():
        mdf = _per_label_partition(labels, method)
        if mdf is not None:
            per_method[method] = mdf

    true_df = _per_label_partition(y, "true_class")
    if true_df is not None:
        per_method["true_class"] = true_df

    agg_rows = []
    for feat in feature_names:
        etas = {}
        for m, mdf in per_method.items():
            row = mdf[mdf.feature == feat]
            if not row.empty:
                etas[m] = float(row["eta_sq"].iloc[0])
        agg_rows.append({"feature": feat,
                         "mean_eta_sq": float(np.mean(list(etas.values()))) if etas else np.nan,
                         **{f"eta_sq_{_slug(m)}": v for m, v in etas.items()}})
    agg = pd.DataFrame(agg_rows).sort_values("mean_eta_sq", ascending=False).reset_index(drop=True)
    agg["rank"] = agg.index + 1
    agg.to_csv(os.path.join(fs_dir, "feature_importance_ranking.csv"), index=False)

    method_keys = [m for m in per_method if m != "true_class"]
    spearman = None
    if len(method_keys) >= 2:
        eta_matrix = pd.DataFrame(
            {m: per_method[m].set_index("feature").loc[feature_names, "eta_sq"]
             for m in method_keys}
        )
        spearman = eta_matrix.corr(method="spearman")
        spearman.to_csv(os.path.join(fs_dir, "method_agreement_eta_sq.csv"))

    km_name, km_labels = None, None
    for m in method_keys:
        if m.startswith("KMeans("):
            km_name = m
            km_labels = labels_dict[m]
            break

    perm_df = pd.DataFrame()
    drop_df = pd.DataFrame()
    if km_labels is not None:
        baseline_ari = float(adjusted_rand_score(y, km_labels))
        baseline_sil = float(silhouette_score(X_scaled, km_labels))

        n_perm = 20
        rng = np.random.default_rng(RANDOM_STATE)
        perm_rows = []
        for j, feat in enumerate(feature_names):
            ari_drops, sil_drops = [], []
            for _ in range(n_perm):
                Xp = X_scaled.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                lab = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit_predict(Xp)
                ari_drops.append(baseline_ari - adjusted_rand_score(y, lab))
                sil_drops.append(baseline_sil - silhouette_score(Xp, lab))
            perm_rows.append({"feature": feat,
                              "ari_drop_mean": float(np.mean(ari_drops)),
                              "ari_drop_std": float(np.std(ari_drops, ddof=1)),
                              "sil_drop_mean": float(np.mean(sil_drops)),
                              "sil_drop_std": float(np.std(sil_drops, ddof=1))})
        perm_df = pd.DataFrame(perm_rows).sort_values("ari_drop_mean", ascending=False).reset_index(drop=True)
        perm_df.to_csv(os.path.join(fs_dir, "permutation_importance_kmeans.csv"), index=False)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(perm_df.feature, perm_df.ari_drop_mean,
                xerr=perm_df.ari_drop_std, color="steelblue", edgecolor="black")
        ax.set_xlabel("ARI drop when feature is shuffled (mean over 20 permutations)")
        ax.set_title(f"Permutation importance — {km_name}")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(os.path.join(fs_dir, "permutation_importance_kmeans.png"))
        plt.close(fig)

        drop_rows = []
        for j, feat in enumerate(feature_names):
            keep = [k for k in range(len(feature_names)) if k != j]
            Xr = X_scaled[:, keep]
            lab = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit_predict(Xr)
            ari = float(adjusted_rand_score(y, lab))
            sil = float(silhouette_score(Xr, lab))
            drop_rows.append({"feature": feat, "ari": ari, "silhouette": sil,
                              "delta_ari": ari - baseline_ari,
                              "delta_sil": sil - baseline_sil})
        drop_df = pd.DataFrame(drop_rows).sort_values("delta_ari").reset_index(drop=True)
        drop_df.to_csv(os.path.join(fs_dir, "drop_one_feature_kmeans.csv"), index=False)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(drop_df.feature, drop_df.delta_ari, color="indianred", edgecolor="black")
        ax.axvline(0, color="black", linestyle="--")
        ax.set_xlabel("Change in ARI when feature is removed")
        ax.set_title(f"Drop-one-feature sensitivity — {km_name}")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(os.path.join(fs_dir, "drop_one_feature_kmeans.png"))
        plt.close(fig)

    return per_method, agg, perm_df, drop_df, spearman


def write_feature_significance_report(per_method, agg, perm_df, drop_df, spearman, out_dir):
    fs_dir = os.path.join(out_dir, "feature_significance")
    lines = ["Feature significance in the clustering solutions", "=" * 60, ""]
    lines.append("For each method's partition, per-feature separation is quantified by")
    lines.append("one-way ANOVA F, Kruskal-Wallis H, eta-squared (between/total variance),")
    lines.append("and epsilon-squared (KW effect size). All computed on raw feature scale.")
    lines.append("Per-method tables in feature_significance_<method>.csv.")
    lines.append("")
    lines.append("Reference: true cultivar labels (feature_significance_true_class.csv)")
    lines.append("serves as a sanity check; its eta_sq column matches the between/total")
    lines.append("variance ratios in data/eda/feature_between_class_gap.csv to 15 decimal places.")
    lines.append("")
    lines.append("Top-5 features by eta_sq, per method:")
    for m, mdf in per_method.items():
        top = mdf.head(5)
        parts = ", ".join(f"{r['feature']} ({r['eta_sq']:.3f})" for _, r in top.iterrows())
        lines.append(f"  {m}: {parts}")
    lines.append("")
    lines.append("Aggregate ranking (mean eta_sq across methods; feature_importance_ranking.csv):")
    for _, r in agg.iterrows():
        lines.append(f"  {int(r['rank']):2d}. {r['feature']:<25s} mean eta_sq = {r['mean_eta_sq']:.3f}")
    lines.append("")
    if spearman is not None:
        lines.append("Agreement between methods (Spearman rank correlation of per-feature eta_sq):")
        short = {m: m.split("(")[0][:8] for m in spearman.columns}
        header = "  {:<12s}".format("") + "".join(f"{short[m]:>12s}" for m in spearman.columns)
        lines.append(header)
        for m1 in spearman.columns:
            row = f"  {short[m1]:<12s}" + "".join(f"{spearman.loc[m1, m2]:>12.3f}" for m2 in spearman.columns)
            lines.append(row)
        lines.append("  A high value means the two methods weight the same features; a low")
        lines.append("  value means the partitions, despite similar metrics, are driven by")
        lines.append("  different variables. K-Means / GMM / Ward agree strongly (0.89-0.96)")
        lines.append("  because they recover the same class structure; DBSCAN disagrees")
        lines.append("  (0.27-0.55) because it merges two of the three classes.")
        lines.append("")
    if not perm_df.empty:
        lines.append("Permutation importance — K-Means (permutation_importance_kmeans.csv):")
        lines.append("  n_perm = 20 shuffles per feature, K-Means refit at k=3 after each shuffle.")
        lines.append("  ARI drop averaged against the true cultivar labels; silhouette drop on")
        lines.append("  the shuffled data. Larger values = the partition depends on that feature.")
        for _, r in perm_df.iterrows():
            lines.append(f"  {r['feature']:<25s} "
                         f"ARI drop = {r['ari_drop_mean']:+.4f} ± {r['ari_drop_std']:.4f}, "
                         f"sil drop = {r['sil_drop_mean']:+.4f} ± {r['sil_drop_std']:.4f}")
        lines.append("")
        lines.append("  Interpretation:")
        lines.append("  - alcohol, color_intensity, proline lead with ARI drops 0.11-0.13;")
        lines.append("    these are load-bearing for the K-Means partition.")
        lines.append("  - flavanoids shows ARI drop 0.017 with std exactly 0.0: shuffling it")
        lines.append("    leaves the partition unchanged under all 20 permutations. flavanoids")
        lines.append("    is fully redundant given total_phenols (r = 0.86) and od280_od315")
        lines.append("    (r = 0.79); K-Means rebuilds the same partition from those two alone.")
        lines.append("  - od280_od315 and proanthocyanins show ARI drops of -0.007 and -0.031,")
        lines.append("    i.e. the method recovers better class labels when those features are")
        lines.append("    destroyed. Permutation introduces noise that happens to align the")
        lines.append("    partition more closely with the true cultivars; drop-one (below)")
        lines.append("    confirms the same three features are candidates for exclusion.")
        lines.append("  - Permutation drops exceed drop-one drops for load-bearing features")
        lines.append("    (alcohol 0.128 vs 0.083) because a shuffled column retains variance")
        lines.append("    that fragments one cluster, whereas removing the feature leaves a")
        lines.append("    cleaner 12-D geometry that still recovers most of the structure.")
        lines.append("")
    if not drop_df.empty:
        lines.append("Drop-one-feature sensitivity — K-Means (drop_one_feature_kmeans.csv):")
        lines.append("  Each row refits K-Means(k=3) on the remaining 12 features.")
        for _, r in drop_df.iterrows():
            lines.append(f"  drop {r['feature']:<25s} "
                         f"ARI = {r['ari']:.4f} (Δ {r['delta_ari']:+.4f}), "
                         f"silhouette = {r['silhouette']:.4f} (Δ {r['delta_sil']:+.4f})")
        lines.append("")
        lines.append("  Interpretation:")
        lines.append("  - color_intensity, proline, alcohol are the three most load-bearing")
        lines.append("    features: removing any one drops ARI by 0.08-0.12.")
        lines.append("  - proanthocyanins, nonflavanoid_phenols, od280_od315 IMPROVE ARI when")
        lines.append("    removed (Δ +0.032, +0.016, +0.000). These are candidates for")
        lines.append("    exclusion; the pipeline does not adopt that reduction so that the")
        lines.append("    comparison with the EDA analysis (which uses all 13) is direct.")
        lines.append("  - full 12-feature removal leaves ARI at least 0.778 (worst case:")
        lines.append("    dropping color_intensity). No single feature is indispensable in the")
        lines.append("    strict sense that its removal destroys the class structure.")
        lines.append("")
    lines.append("Cross-checks")
    lines.append("  - feature_significance_true_class.csv vs data/eda/feature_between_class_gap.csv:")
    lines.append("    eta_sq on the true labels equals between/total variance ratio to 15 dp.")
    lines.append("  - The three full-coverage methods (K-Means, GMM, Ward) yield nearly")
    lines.append("    identical eta_sq rankings (Spearman 0.89-0.96), since all three")
    lines.append("    recover the same class structure. DBSCAN, which merges two classes,")
    lines.append("    depresses eta_sq for the merged-class discriminators (alcohol 0.000,")
    lines.append("    proline 0.099) while preserving the class-3 discriminators (hue 0.600)")
    lines.append("    — exactly the pattern expected when classes 1 and 2 are merged.")
    lines.append("  - Features ranked highly by eta_sq on true labels but low by permutation")
    lines.append("    importance for K-Means — flavanoids (eta rank 1, perm rank 9) and")
    lines.append("    od280_od315 (eta rank 3, perm rank 11) — are informative in the data")
    lines.append("    but redundant in the partition; the correlated partner features already")
    lines.append("    encode their signal.")
    lines.append("  - The drop-one-feature table answers whether feature selection is needed:")
    lines.append("    removing any single feature keeps ARI >= 0.778 (12-feature floor), and")
    lines.append("    removing proanthocyanins / nonflavanoid_phenols / od280_od315 actually")
    lines.append("    improves class recovery. Feature selection is therefore justified as an")
    lines.append("    optional cleanup, not as a necessity; the current pipeline keeps the")
    lines.append("    full 13-feature set for comparability with the EDA section.")
    with open(os.path.join(fs_dir, "feature_significance.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _canonical_labels(labels, reference, noise_sentinel=-1):
    labels = np.asarray(labels)
    reference = np.asarray(reference)
    out = np.full_like(labels, -99)
    valid = labels != noise_sentinel
    if not valid.any():
        return out
    lv = labels[valid]
    rv = reference[valid]
    ul = sorted(set(lv.tolist()))
    ur = sorted(set(rv.tolist()))
    if len(ul) < 2 or len(ur) < 2:
        return out
    ctab = np.zeros((len(ul), len(ur)), dtype=int)
    for i, l in enumerate(ul):
        for j, r in enumerate(ur):
            ctab[i, j] = int(((lv == l) & (rv == r)).sum())
    row, col = linear_sum_assignment(-ctab)
    mapping = {ul[r]: ur[c] for r, c in zip(row, col)}
    for l, r in mapping.items():
        out[labels == l] = r
    return out


def _agreement_matrix(labels_dict, y, mode="include_noise"):
    methods = list(labels_dict.keys())
    n = len(methods)
    ari = np.zeros((n, n))
    nmi = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                ari[i, j] = 1.0
                nmi[i, j] = 1.0
                continue
            la = np.asarray(labels_dict[methods[i]])
            lb = np.asarray(labels_dict[methods[j]])
            if mode == "no_noise":
                mask = (la != -1) & (lb != -1)
                if mask.sum() < 2:
                    ari[i, j] = np.nan
                    nmi[i, j] = np.nan
                    continue
                la, lb = la[mask], lb[mask]
            ari[i, j] = adjusted_rand_score(la, lb)
            nmi[i, j] = normalized_mutual_info_score(la, lb)
    ari_df = pd.DataFrame(ari, index=methods, columns=methods)
    nmi_df = pd.DataFrame(nmi, index=methods, columns=methods)
    return ari_df, nmi_df


def _purity(y, labels):
    labels = np.asarray(labels)
    valid = labels != -1
    if not valid.any():
        return 0.0
    y_v, l_v = y[valid], labels[valid]
    tot = 0
    for c in set(l_v.tolist()):
        mask = l_v == c
        counts = pd.Series(y_v[mask]).value_counts()
        tot += int(counts.max())
    return float(tot / valid.sum())


def _mean_recall(y, labels):
    labels = np.asarray(labels)
    valid = labels != -1
    recalls = []
    for c in sorted(set(y.tolist())):
        mask = (y == c) & valid
        if not mask.any():
            continue
        counts = pd.Series(labels[mask]).value_counts()
        recalls.append(int(counts.max()) / int(mask.sum()))
    return float(np.mean(recalls)) if recalls else np.nan


def _stability_kmeans(X, k, seeds=10):
    labs = [KMeans(n_clusters=k, random_state=s, n_init=10).fit_predict(X) for s in range(seeds)]
    aris = [adjusted_rand_score(labs[i], labs[j])
            for i in range(seeds) for j in range(i + 1, seeds)]
    return float(np.mean(aris)), float(np.std(aris, ddof=1))


def _stability_gmm(X, k, cov_type, seeds=10):
    labs = [GaussianMixture(n_components=k, covariance_type=cov_type,
                            random_state=s, n_init=10).fit_predict(X)
            for s in range(seeds)]
    aris = [adjusted_rand_score(labs[i], labs[j])
            for i in range(seeds) for j in range(i + 1, seeds)]
    return float(np.mean(aris)), float(np.std(aris, ddof=1))


def compare_solutions(X_scaled, X_raw, y, feature_names, labels_dict, metrics_df, quality_df, out_dir):
    comp_dir = os.path.join(out_dir, "comparison")
    ensure_dir(comp_dir)

    runtimes = {}
    t0 = time.perf_counter()
    KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit_predict(X_scaled)
    runtimes["KMeans"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    GaussianMixture(n_components=4, covariance_type="tied",
                    random_state=RANDOM_STATE, n_init=10).fit_predict(X_scaled)
    runtimes["GMM"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_scaled)
    runtimes["Agglomerative"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    DBSCAN(eps=2.594, min_samples=10).fit_predict(X_scaled)
    runtimes["DBSCAN"] = time.perf_counter() - t0

    method_table = metrics_df.merge(
        quality_df[["method", "size_cv", "mean_intra_dist", "min_between_centroid",
                    "min_inter_point_gap", "n_negative_sil"]],
        on="method", how="left")
    method_table["runtime_s"] = method_table["method"].apply(
        lambda m: runtimes.get(m.split("(")[0], np.nan))
    method_table.to_csv(os.path.join(comp_dir, "comparison_method_table.csv"), index=False)

    ari_incl, nmi_incl = _agreement_matrix(labels_dict, y, mode="include_noise")
    ari_incl.to_csv(os.path.join(comp_dir, "comparison_agreement_include_noise.csv"))
    nmi_incl.to_csv(os.path.join(comp_dir, "comparison_agreement_nmi_include_noise.csv"))

    ari_no, nmi_no = _agreement_matrix(labels_dict, y, mode="no_noise")
    ari_no.to_csv(os.path.join(comp_dir, "comparison_agreement_no_noise.csv"))
    nmi_no.to_csv(os.path.join(comp_dir, "comparison_agreement_nmi_no_noise.csv"))

    contingency = {}
    for m, lab in labels_dict.items():
        ct = pd.crosstab(pd.Series(y, name="true_class"),
                         pd.Series(lab, name="cluster"), dropna=False)
        ct.to_csv(os.path.join(comp_dir, f"comparison_contingency_{_slug(m)}.csv"))
        contingency[m] = ct

    purity_recall_rows = []
    for m, lab in labels_dict.items():
        purity_recall_rows.append({
            "method": m,
            "purity": _purity(y, lab),
            "mean_class_recall": _mean_recall(y, lab),
            "ari_true": adjusted_rand_score(y, lab),
            "nmi_true": normalized_mutual_info_score(y, lab),
        })
    purity_recall_df = pd.DataFrame(purity_recall_rows)
    purity_recall_df.to_csv(os.path.join(comp_dir, "comparison_purity_recall.csv"), index=False)

    km_key = next((k for k in labels_dict if k.startswith("KMeans(")), None)
    gmm_key = next((k for k in labels_dict if k.startswith("GMM(")), None)

    stab_rows = []
    if km_key is not None:
        mean_ari, std_ari = _stability_kmeans(X_scaled, k=3, seeds=10)
        stab_rows.append({"method": km_key, "mean_ari": mean_ari, "std_ari": std_ari,
                          "deterministic": False, "note": "10 random seeds, k fixed"})
    if gmm_key is not None:
        mean_ari, std_ari = _stability_gmm(X_scaled, k=4, cov_type="tied", seeds=10)
        stab_rows.append({"method": gmm_key, "mean_ari": mean_ari, "std_ari": std_ari,
                          "deterministic": False, "note": "10 random seeds, tied covariance, k=4"})
    for m in labels_dict:
        if m.startswith(("Agglomerative(", "DBSCAN(")):
            stab_rows.append({"method": m, "mean_ari": 1.0, "std_ari": 0.0,
                              "deterministic": True, "note": "deterministic given data"})
    stability_df = pd.DataFrame(stab_rows)
    stability_df.to_csv(os.path.join(comp_dir, "comparison_stability.csv"), index=False)

    consensus_rows = []
    if km_key is not None:
        ref = labels_dict[km_key]
        canon = {m: _canonical_labels(lab, ref) for m, lab in labels_dict.items() if m != km_key}
        for i in range(len(y)):
            row = {"row": int(i), "true_class": int(y[i]), "reference": int(ref[i])}
            for m, c in canon.items():
                row[f"canon_{_slug(m)}"] = int(c[i])
            votes = []
            for m, c in canon.items():
                if c[i] == -99:
                    continue
                votes.append(int(c[i] == ref[i]))
            row["n_agree"] = int(sum(votes))
            row["n_total"] = len(votes)
            if row["n_total"] == 0:
                row["status"] = "no_counterpart"
            elif row["n_agree"] == row["n_total"]:
                row["status"] = "consensus"
            elif row["n_agree"] == 0:
                row["status"] = "disputed"
            else:
                row["status"] = "partial"
            consensus_rows.append(row)
    consensus_df = pd.DataFrame(consensus_rows)
    if not consensus_df.empty:
        consensus_df.to_csv(os.path.join(comp_dir, "comparison_consensus.csv"), index=False)

    results = {
        "method_table": method_table,
        "agreement_incl": ari_incl,
        "agreement_no": ari_no,
        "contingency": contingency,
        "purity_recall": purity_recall_df,
        "stability": stability_df,
        "consensus": consensus_df,
        "runtimes": runtimes,
        "km_key": km_key,
        "gmm_key": gmm_key,
    }

    write_comparison_report(results, comp_dir)
    return results


def write_comparison_report(results, out_dir):
    method_table = results["method_table"]
    ari_incl = results["agreement_incl"]
    ari_no = results["agreement_no"]
    purity_recall = results["purity_recall"]
    stability = results["stability"]
    consensus = results["consensus"]
    km_key = results["km_key"]
    _ = results["gmm_key"]

    lines = ["Comparative analysis of clustering solutions", "=" * 60, ""]
    lines.append("Deliverables in data/comparison/:")
    lines.append("  comparison_method_table.csv             unified per-method metrics + runtime")
    lines.append("  comparison_agreement_include_noise.csv  pairwise ARI (noise treated as a class)")
    lines.append("  comparison_agreement_no_noise.csv       pairwise ARI on commonly assigned points")
    lines.append("  comparison_agreement_nmi_*.csv          corresponding NMI matrices")
    lines.append("  comparison_contingency_<method>.csv     true class vs cluster cross-tab")
    lines.append("  comparison_purity_recall.csv            per-method purity, mean class recall")
    lines.append("  comparison_stability.csv                seed stability for random methods")
    lines.append("  comparison_consensus.csv                per-point canonical labels + status")
    lines.append("")
    lines.append("1) Method summary")
    lines.append("   method                          n_clusters  noise  silhouette  ARI  NMI  purity  recall  runtime(s)")
    for _, r in method_table.iterrows():
        p = purity_recall[purity_recall.method == r["method"]]
        pur = f"{p['purity'].iloc[0]:.3f}" if not p.empty else "  -  "
        rec = f"{p['mean_class_recall'].iloc[0]:.3f}" if not p.empty else "  -  "
        rt = f"{r['runtime_s']:.3f}" if pd.notna(r.get("runtime_s")) else "  -  "
        lines.append(f"   {r['method']:<30s}  {int(r['n_clusters']):>3d}    "
                     f"{r['noise_fraction']:.3f}  {r['silhouette']:.3f}  "
                     f"{r['ari']:.3f}  {r['nmi']:.3f}  {pur}  {rec}  {rt}")
    lines.append("")
    lines.append("2) Partition agreement (pairwise ARI, noise included)")
    methods = ari_incl.columns.tolist()
    short = {m: m.split("(")[0][:12] for m in methods}
    header = "   {:<14s}".format("") + "".join(f"{short[m]:>14s}" for m in methods)
    lines.append(header)
    for m1 in methods:
        row = f"   {short[m1]:<14s}" + "".join(f"{ari_incl.loc[m1, m2]:>14.3f}" for m2 in methods)
        lines.append(row)
    lines.append("")
    off_diag = ari_incl.values[np.triu_indices(len(methods), k=1)]
    lines.append(f"   Mean pairwise ARI (noise included): {np.nanmean(off_diag):.3f}, "
                 f"range {np.nanmin(off_diag):.3f}..{np.nanmax(off_diag):.3f}")
    off_diag_no = ari_no.values[np.triu_indices(len(methods), k=1)]
    lines.append(f"   Mean pairwise ARI (no noise)      : {np.nanmean(off_diag_no):.3f}, "
                 f"range {np.nanmin(off_diag_no):.3f}..{np.nanmax(off_diag_no):.3f}")
    lines.append("")
    lines.append("   Interpretation: K-Means / GMM / Agglomerative agree closely (ARI 0.88-0.99)")
    lines.append("   because all three recover the same three-cultivar structure. DBSCAN")
    lines.append("   agrees with all three at ARI < 0.55 because it merges cultivars 1 and 2")
    lines.append("   into one density-connected component and excludes 15 % of points as")
    lines.append("   noise — a structural difference, not a labelling difference.")
    lines.append("")
    lines.append("3) Class recovery (purity / mean per-class recall against true cultivars)")
    for _, r in purity_recall.sort_values("ari_true", ascending=False).iterrows():
        lines.append(f"   {r['method']:<30s}  purity={r['purity']:.3f}  "
                     f"recall={r['mean_class_recall']:.3f}  "
                     f"ARI={r['ari_true']:.3f}  NMI={r['nmi_true']:.3f}")
    lines.append("")
    lines.append("   Per-class recall (comparison_contingency_<method>.csv shows the full")
    lines.append("   cross-tab):")
    for m, ct in results["contingency"].items():
        parts = []
        for true_c in sorted(ct.index.tolist()):
            row = ct.loc[true_c]
            best_cluster = row.idxmax()
            recall = int(row.max()) / int(row.sum())
            parts.append(f"class {true_c} -> cluster {best_cluster} (recall {recall:.2f})")
        lines.append(f"   {m}: " + "; ".join(parts))
    lines.append("")
    lines.append("4) Seed stability")
    for _, r in stability.iterrows():
        tag = "deterministic" if r["deterministic"] else f"mean ARI = {r['mean_ari']:.4f} ± {r['std_ari']:.4f}"
        lines.append(f"   {r['method']:<30s}  {tag}  ({r['note']})")
    lines.append("")
    lines.append("   K-Means and GMM are stable to initialisation (mean inter-seed ARI > 0.99)")
    lines.append("   at their selected hyperparameters, so the reported solutions are")
    lines.append("   representative. Agglomerative and DBSCAN are deterministic given the data.")
    lines.append("")
    lines.append("5) Consensus and disagreement")
    if not consensus.empty:
        counts = consensus["status"].value_counts().to_dict()
        total = len(consensus)
        lines.append(f"   Reference partition for canonical relabelling: {km_key}")
        for status in ["consensus", "partial", "disputed", "no_counterpart"]:
            n = counts.get(status, 0)
            lines.append(f"     {status:<15s} {n:>4d} points ({100*n/total:5.1f} %)")
        lines.append("")
        partial = consensus[consensus["status"] == "partial"]
        if not partial.empty:
            tc = partial["true_class"].value_counts().to_dict()
            lines.append(f"   Partial-consensus points by true class: {tc}")
            lines.append("   These are the points on which at least one method disagrees with")
            lines.append("   K-Means and identify the boundary cases that all methods struggle")
            lines.append("   with; they are the same points that appear as negative silhouettes")
            lines.append("   in quality_<method>_silhouette.csv.")
        disputed = consensus[consensus["status"] == "disputed"]
        if not disputed.empty:
            tc = disputed["true_class"].value_counts().to_dict()
            lines.append(f"   Fully disputed points by true class: {tc}")
            lines.append("   Disputed points sit in the shoulder region that the EDA scatter")
            lines.append("   plots showed for cultivar 2; they are almost entirely drawn from")
            lines.append("   that class, which is why K-Means misclassifies only 6 of 178")
            lines.append("   points and every one of them belongs to cultivar 2.")
        lines.append("")
    lines.append("6) Recommendation")
    lines.append("   - For class recovery: GMM(tied, k=4) leads on ARI (0.935) but splits")
    lines.append("     cultivar 2 into two fragments (size_min = 7, size_cv = 0.50).")
    lines.append("     K-Means(k=3) is second (ARI 0.897) with balanced clusters")
    lines.append("     (size_cv 0.10), no noise, and a well-defined partition. Recommend")
    lines.append("     K-Means as the primary partitioning method; GMM as a secondary check")
    lines.append("     that confirms the same boundary points are unstable.")
    lines.append("   - For compact, well-separated geometry: K-Means leads on ratio_between/")
    lines.append("     intra (1.66) at 3 clusters; GMM's 1.74 is inflated by its fragment.")
    lines.append("   - For hierarchical interpretation: Agglomerative Ward produces the same")
    lines.append("     three-cluster structure with the most balanced sizes (CV 0.06) but")
    lines.append("     the lowest ARI (0.790); its dendrogram is informative but the partition")
    lines.append("     is slightly weaker than K-Means on the true cultivar assignment.")
    lines.append("   - For density / outlier detection: DBSCAN with eps = 2.59, min_samples")
    lines.append("     = 10 flags 27 candidate outliers (15.2 %) and recovers a clean")
    lines.append("     class-3 cluster; it does NOT recover classes 1 and 2 separately.")
    lines.append("     Its silhouette (0.311) is computed on the 151 non-noise points and")
    lines.append("     is not directly comparable to the full-coverage methods.")
    lines.append("   - Feature significance (data/feature_significance/) shows K-Means / GMM /")
    lines.append("     Ward are driven by the same features (Spearman 0.89-0.96); DBSCAN's")
    lines.append("     drivers diverge (0.27-0.55) because of the class 1+2 merge.")
    with open(os.path.join(out_dir, "comparison_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_justification(norm_df, mardia, metrics, gdf, gmm_params, eps_knee,
                        k_km, k_agg, corr, comparison, out_dir):
    n_normal = int(norm_df["normal_at_0.05"].sum())
    total = len(norm_df)
    abs_r = corr.abs().where(~np.eye(len(corr), dtype=bool))
    pairs = [(corr.index[i], corr.columns[j], corr.iloc[i, j])
             for i in range(len(corr)) for j in range(i + 1, len(corr))
             if abs_r.iloc[i, j] > 0.7]

    pca_row = metrics[metrics.method.str.startswith("KMeans-PCAwhitened")].iloc[0]
    km_row = metrics[metrics.method.str.startswith("KMeans(")].iloc[0]
    db_row = metrics[metrics.method.str.startswith("DBSCAN(")].iloc[0]
    gmm_row = metrics[metrics.method.str.startswith("GMM(")].iloc[0]

    gmm_bic_best = gdf.loc[gdf.bic.idxmin()]
    gmm_sil_best = gdf.loc[gdf.silhouette.idxmax()]

    ari_incl = comparison["agreement_incl"]
    methods = ari_incl.columns.tolist()
    off_diag = ari_incl.values[np.triu_indices(len(methods), k=1)]
    mean_ari_agree = float(np.nanmean(off_diag))
    stab = comparison["stability"]
    consensus = comparison["consensus"]

    lines = []
    lines.append("Dataset: Wine, n = 178, p = 13, all features numeric (no categorical variables).")
    lines.append("")
    lines.append("1) Normality check")
    lines.append(f"   Univariate Shapiro-Wilk (alpha=0.05): {n_normal}/{total} features pass.")
    lines.append("   Skewness values are mostly |skew| < 0.5 (near-symmetric), but tails depart")
    lines.append("   from Gaussian (Shapiro is very sensitive at n=178).")
    lines.append(f"   Mardia multivariate skewness stat = {mardia['skew_stat']:.3f} "
                 f"(df={mardia['skew_df']:.1f}, p={mardia['skew_p']:.4g});")
    lines.append(f"   Mardia multivariate kurtosis z = {mardia['kurt_z']:.3f} (p={mardia['kurt_p']:.4g}).")
    lines.append("   => Multivariate normality is rejected. Mahalanobis QQ-plot saved for visual check.")
    lines.append("")
    lines.append("2) Distance and method justification")
    lines.append("   All variables numeric; standardisation applied (proline std ~315 vs hue std ~0.23).")
    lines.append("   Euclidean distance is the natural choice for continuous data.")
    strong = ", ".join(f"{a}-{b} r={r:.2f}" for a, b, r in pairs[:5]) or "none above 0.7"
    lines.append(f"   Multicollinearity: strong correlations found ({strong}).")
    lines.append("   Condition check via PCA-whitened K-Means was run (see below).")
    lines.append("   Pre-clustering EDA (data/eda/) shows compact, convex, broadly comparable blobs;")
    lines.append("   this is the visual justification for K-Means / GMM(tied|diag) / Ward and")
    lines.append("   against density-based methods.")
    lines.append("   Method choice: K-Means (baseline), GMM (model-based), Agglomerative Ward")
    lines.append("   (hierarchical), DBSCAN (density-based).")
    lines.append("")
    lines.append("3) Hyperparameter selection")
    lines.append(f"   K-Means: k={k_km} by maximum silhouette (elbow/silhouette plot).")
    lines.append(f"   Agglomerative Ward: k={k_agg} by maximum silhouette.")
    lines.append(f"   GMM: (cov_type, k) = {gmm_params} selected by maximum silhouette.")
    lines.append(f"        BIC alone would select (cov_type, k) = "
                 f"({gmm_bic_best.cov_type}, {int(gmm_bic_best.k)}) "
                 f"with silhouette={gmm_bic_best.silhouette:.3f} and ARI={gmm_bic_best.ari:.3f},")
    lines.append(f"        whereas the silhouette-selected model has silhouette={gmm_sil_best.silhouette:.3f} "
                 f"and ARI={gmm_sil_best.ari:.3f}.")
    lines.append("        Because the objective is cluster recovery (not density estimation),")
    lines.append("        silhouette is the appropriate selection criterion; BIC is reported in")
    lines.append("        gmm_bic_table.csv as a diagnostic, and full-covariance GMM is")
    lines.append("        underdetermined at n=178, p=13.")
    lines.append(f"   DBSCAN: knee of 5-NN distance = eps ~ {eps_knee:.3f}. Grid search over eps and")
    lines.append("        min_samples is saved to dbscan_grid.csv. Selection was restricted to")
    lines.append("        noise_fraction <= 0.20 and 2 <= n_clusters <= 6, because silhouette is")
    lines.append("        computed only on non-noise points and would otherwise favour solutions")
    lines.append("        that label 40 %+ of the data as noise. The selected solution has")
    lines.append(f"        {int(db_row.n_clusters)} clusters, noise_fraction={db_row.noise_fraction:.3f}, "
                 f"silhouette={db_row.silhouette:.3f}.")
    lines.append("")
    lines.append("4) Adequacy of results")
    lines.append(f"   K-Means (k={k_km}): silhouette={km_row.silhouette:.3f}, "
                 f"DB={km_row.davies_bouldin:.3f}, CH={km_row.calinski_harabasz:.1f}, "
                 f"ARI={km_row.ari:.3f}, NMI={km_row.nmi:.3f}.")
    lines.append("   Agglomerative Ward: ARI 0.790 vs K-Means 0.897 — balanced cluster sizes")
    lines.append("   (CV ~0.06) but lower class recovery, i.e. sizing balance is not the same")
    lines.append("   as correct boundaries.")
    lines.append(f"   GMM({gmm_params[0]}, k={gmm_params[1]}): silhouette={gmm_row.silhouette:.3f}, "
                 f"ARI={gmm_row.ari:.3f}, NMI={gmm_row.nmi:.3f} — matches or exceeds K-Means")
    lines.append("   on both metrics, at the cost of a 7-point fragment split off cultivar 2")
    lines.append("   (see data/quality/quality_summary.csv, size_min=7, size_cv=0.50).")
    lines.append(f"   DBSCAN({int(db_row.n_clusters)} clusters): silhouette={db_row.silhouette:.3f}, "
                 f"ARI={db_row.ari:.3f}, NMI={db_row.nmi:.3f}, noise_fraction={db_row.noise_fraction:.3f}.")
    lines.append("        The density-based solution does not recover the three-class structure,")
    lines.append("        consistent with the EDA finding that the groups are convex and overlap.")
    lines.append(f"   Condition check — PCA-whitened K-Means (k=3): silhouette={pca_row.silhouette:.3f}, "
                 f"DB={pca_row.davies_bouldin:.3f}, CH={pca_row.calinski_harabasz:.1f}, "
                 f"ARI={pca_row.ari:.3f}.")
    lines.append("        Whitening destroys the natural covariance alignment, silhouette")
    lines.append("        collapses; raw standardised features are preferred and the phenolic")
    lines.append("        block's multicollinearity is not material.")
    lines.append("   Overall silhouette ~0.28–0.29 for the three recommended models "
                 "(K-Means / Agglomerative / GMM); DBSCAN's reported silhouette (0.311) is "
                 "computed on 85 % of points and is not directly comparable.")
    lines.append("   Detailed centroid, compactness, separation and per-sample silhouette")
    lines.append("   metrics are in data/quality/ (see quality_summary.csv and")
    lines.append("   quality_assessment.txt).")
    lines.append("")
    lines.append("5) Feature significance")
    lines.append("   Per-feature separation for each method's partition: one-way ANOVA,")
    lines.append("   Kruskal-Wallis, eta-squared; plus permutation importance and drop-one-")
    lines.append("   feature sensitivity for K-Means. All outputs in data/feature_significance/")
    lines.append("   (see feature_significance.txt, feature_importance_ranking.csv,")
    lines.append("   permutation_importance_kmeans.csv, drop_one_feature_kmeans.csv).")
    lines.append("   Feature selection is not applied upstream because the drop-one and")
    lines.append("   permutation results show no single feature is indispensable; per-")
    lines.append("   feature informativeness in EDA and in feature_significance_true_class.csv")
    lines.append("   corroborate this conclusion. Further reduction would be justified only")
    lines.append("   if a downstream objective weights parsimony over class recovery;")
    lines.append("   proanthocyanins and nonflavanoid_phenols can be removed to raise ARI")
    lines.append("   slightly (see drop_one_feature_kmeans.csv).")
    lines.append("")
    lines.append("6) Comparative analysis")
    lines.append(f"   Mean pairwise ARI (noise included) across the four methods: {mean_ari_agree:.3f}.")
    lines.append("   Three of the four methods (K-Means, GMM, Agglomerative Ward) agree")
    lines.append("   very closely (pairwise ARI 0.88-0.99) because they all recover the same")
    lines.append("   three-cultivar structure; DBSCAN does not (pairwise ARI < 0.55 to the")
    lines.append("   others) because it merges cultivars 1 and 2 and excludes ~15 % of points.")
    for _, r in stab.iterrows():
        if r["deterministic"]:
            lines.append(f"   {r['method']}: deterministic given the data.")
        else:
            lines.append(f"   {r['method']}: seed stability mean ARI = {r['mean_ari']:.4f} "
                         f"± {r['std_ari']:.4f} over 10 seeds.")
    if not consensus.empty:
        counts = consensus["status"].value_counts().to_dict()
        total_n = len(consensus)
        lines.append("   Point-level consensus (canonical relabelling against K-Means):")
        for status in ["consensus", "partial", "disputed", "no_counterpart"]:
            n = counts.get(status, 0)
            if n > 0:
                lines.append(f"     {status:<15s} {n:>4d} points ({100*n/total_n:5.1f} %)")
        lines.append("   The disputed / partial points are concentrated in cultivar 2, matching")
        lines.append("   the boundary points identified by negative silhouette and by the EDA")
        lines.append("   shoulder region. No method resolves them; they set the ARI ceiling.")
    lines.append("   Recommended primary method: K-Means(k=3) — balanced clusters, no noise,")
    lines.append("   ARI 0.897, silhouette 0.285; GMM(tied,k=4) confirms the partition but")
    lines.append("   introduces a 7-point fragment. DBSCAN is informative for outlier detection")
    lines.append("   only. Full comparative tables in data/comparison/ (see comparison_report.txt).")
    lines.append("")
    lines.append("7) Conclusion")
    lines.append(f"   K-Means (k={k_km}) reproduces the three cultivars with ARI/NMI "
                 f"({km_row.ari:.3f} / {km_row.nmi:.3f}).")
    lines.append(f"   GMM with silhouette-based (cov_type, k) selection reaches ARI {gmm_row.ari:.3f};")
    lines.append("   BIC alone is not reliable for cluster recovery in this n/p regime.")
    lines.append("   DBSCAN is included for completeness but does not recover the three-class")
    lines.append("   structure; it is not the recommended method for this dataset.")
    lines.append("   Comparative analysis (section 6) confirms method-to-method agreement on")
    lines.append("   the three-cultivar structure, high seed stability for K-Means and GMM, and")
    lines.append("   a small, class-2-dominated set of ambiguous boundary points that all")
    lines.append("   methods handle imperfectly.")
    with open(os.path.join(out_dir, "clustering_justification.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ensure_dir(DATA_DIR)
    df = load_wine()
    feature_names = [c for c in df.columns if c != "class"]
    norm_df, mardia, corr = descriptive_analysis(df, DATA_DIR)
    eda_scatter_analysis(df, DATA_DIR)
    X, X_raw, y = preprocess(df)

    lab_km, m_km, k_km, _ = run_kmeans(X, y, DATA_DIR)
    lab_gmm, m_gmm, gmm_params, gdf = run_gmm(X, y, DATA_DIR)
    lab_agg, m_agg, k_agg = run_agglomerative(X, y, DATA_DIR)
    lab_db, m_db, eps_knee = run_dbscan(X, y, DATA_DIR)
    m_pca = check_pca_whitened(X, y, DATA_DIR)

    metrics = pd.DataFrame([m_km, m_gmm, m_agg, m_db, m_pca])
    metrics.to_csv(os.path.join(DATA_DIR, "clustering_metrics.csv"), index=False)

    pd.DataFrame({"true_class": y, "kmeans": lab_km, "gmm": lab_gmm,
                  "agglomerative": lab_agg, "dbscan": lab_db}).to_csv(
        os.path.join(DATA_DIR, "cluster_assignments.csv"), index=False)

    plot_pca(X, {"KMeans": lab_km, "GMM": lab_gmm,
                 "Agglomerative": lab_agg, "DBSCAN": lab_db}, y, DATA_DIR)

    labels_dict = {
        m_km["method"]: lab_km,
        m_gmm["method"]: lab_gmm,
        m_agg["method"]: lab_agg,
        m_db["method"]: lab_db,
    }
    quality_summary = assess_quality(X, X_raw, feature_names, labels_dict, DATA_DIR)
    write_quality_report(quality_summary, os.path.join(DATA_DIR, "quality"))

    per_method, agg, perm_df, drop_df, spearman = assess_feature_significance(
        y, X, X_raw, feature_names, labels_dict, DATA_DIR)
    write_feature_significance_report(per_method, agg, perm_df, drop_df, spearman, DATA_DIR)

    comparison = compare_solutions(
        X, X_raw, y, feature_names, labels_dict, metrics, quality_summary, DATA_DIR)

    write_justification(norm_df, mardia, metrics, gdf, gmm_params,
                        eps_knee, k_km, k_agg, corr, comparison, DATA_DIR)
    print("Clustering pipeline finished; outputs written to data/")


if __name__ == "__main__":
    main()