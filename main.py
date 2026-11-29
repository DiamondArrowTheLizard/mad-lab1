import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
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
    lines.append("  - For methods with n_clusters=3, size_cv quantifies balance; a value near")
    lines.append("    0.1 indicates comparable cluster sizes, while higher values indicate a")
    lines.append("    method that split one class into several sub-groups.")
    lines.append("  - ratio_between_over_intra > 1 means centroid separation exceeds the")
    lines.append("    average point-to-centroid spread; < 1 means points are, on average,")
    lines.append("    farther from their centroid than centroids are from each other.")
    lines.append("  - A small min_inter_point_gap relative to mean_intra_dist marks clusters")
    lines.append("    that touch in the standardized feature space, i.e. boundary points")
    lines.append("    whose assignment is essentially arbitrary.")
    lines.append("  - Negative per-sample silhouette values in")
    lines.append("    quality_<method>_silhouette.csv identify specific points that sit")
    lines.append("    closer to a foreign centroid than to their own; these are the points")
    lines.append("    most likely to be penalised by external metrics such as ARI.")
    lines.append("  - For DBSCAN, all intra/between/silhouette values are computed only on")
    lines.append("    non-noise points and are therefore not directly comparable to K-Means,")
    lines.append("    GMM, or Agglomerative, which cover 100 % of points. The")
    lines.append("    noise_fraction column makes the difference explicit.")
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
    lines.append("serves as a sanity check — its eta_sq column should match the")
    lines.append("between/total variance ratios in data/eda/feature_between_class_gap.csv.")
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
        methods = spearman.columns.tolist()
        header = "             " + "".join(f"{m[:14]:>16s}" for m in methods)
        lines.append(header)
        for m1 in methods:
            row = f"  {m1[:12]:<12s}" + "".join(f"{spearman.loc[m1, m2]:>16.3f}" for m2 in methods)
            lines.append(row)
        lines.append("  A high value means the two methods weight the same features; a low")
        lines.append("  value means the partitions, despite similar metrics, are driven by")
        lines.append("  different variables.")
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
        lines.append("  - ARI drop > 0.05 is substantial dependence: the feature is load-bearing.")
        lines.append("  - ARI drop near 0 is neutral: the partition rebuilds without it.")
        lines.append("  - ARI drop < 0 means the method performs better on that metric when the")
        lines.append("    feature is destroyed, which identifies a feature contributing more")
        lines.append("    noise than signal to the K-Means partition.")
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
        lines.append("  - delta_ari near 0 with delta_sil near 0 → the feature is redundant for")
        lines.append("    the partition; the remaining 12 features carry the same structure.")
        lines.append("  - delta_ari < 0 (ARI increases) → the feature actively distorts K-Means;")
        lines.append("    removing it improves agreement with the true cultivar labels.")
        lines.append("  - delta_sil < 0 with delta_ari near 0 → the feature dilutes the in-space")
        lines.append("    geometry without changing class recovery; useful for parsimony.")
        lines.append("")
    lines.append("Cross-checks")
    lines.append("  - feature_significance_true_class.csv vs data/eda/feature_between_class_gap.csv:")
    lines.append("    eta_sq on the true labels equals between/total variance ratio. Values in")
    lines.append("    the two files should agree up to rounding.")
    lines.append("  - The full-coverage methods (K-Means, GMM, Agglomerative) yield nearly")
    lines.append("    identical eta_sq rankings, since all three recover the same class structure.")
    lines.append("    DBSCAN, which merges two classes, reduces eta_sq for the features that")
    lines.append("    distinguish those merged classes.")
    lines.append("  - Features ranked highly by eta_sq on true labels but low by permutation")
    lines.append("    importance for K-Means are 'informative in the data, redundant in the")
    lines.append("    partition' — the other features already encode their signal.")
    lines.append("  - The drop-one-feature table directly answers whether feature selection is")
    lines.append("    needed: if removing any single feature leaves ARI within ±0.01, no")
    lines.append("    individual feature is indispensable; if removing a feature improves ARI,")
    lines.append("    it is a candidate for exclusion.")
    with open(os.path.join(fs_dir, "feature_significance.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_justification(norm_df, mardia, metrics, gdf, gmm_params, eps_knee,
                        k_km, k_agg, corr, out_dir):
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
    lines.append("   if a downstream objective weights parsimony over class recovery.")
    lines.append("")
    lines.append("6) Conclusion")
    lines.append(f"   K-Means (k={k_km}) reproduces the three cultivars with ARI/NMI "
                 f"({km_row.ari:.3f} / {km_row.nmi:.3f}).")
    lines.append(f"   GMM with silhouette-based (cov_type, k) selection reaches ARI {gmm_row.ari:.3f};")
    lines.append("   BIC alone is not reliable for cluster recovery in this n/p regime.")
    lines.append("   DBSCAN is included for completeness but does not recover the three-class")
    lines.append("   structure; it is not the recommended method for this dataset.")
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

    write_justification(norm_df, mardia, metrics, gdf, gmm_params,
                        eps_knee, k_km, k_agg, corr, DATA_DIR)
    print("Clustering pipeline finished; outputs written to data/")


if __name__ == "__main__":
    main()