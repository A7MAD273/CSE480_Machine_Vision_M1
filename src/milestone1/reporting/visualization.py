"""All required figures (saved as PNG in results/milestone1/figures/). Every number plotted is read
from the files produced by the stages - nothing is typed in by hand.

Colours: one categorical order (blue = Euclidean / main series, orange = cosine / second
series), one-hue sequential scale (Blues) for confusion matrices and magnitudes.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.milestone1.data import dataset
from src.milestone1.preprocessing import preprocessing as pp
from src.milestone1.features.handcrafted.lbp import lbp_codes, uniform_lut
from src.milestone1.features.handcrafted.glcm import glcm, quantize, glcm_stats, STATS as GSTATS
from src.milestone1.features.handcrafted.hog import hog_visual, gradients
from src.milestone1.features.handcrafted.color_features import color_features

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
CAT = [BLUE, ORANGE, AQUA, YELLOW]
GREY_TXT = "#666666"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.edgecolor": "#999999",
                     "xtick.color": GREY_TXT, "ytick.color": GREY_TXT, "axes.labelcolor": "#333333"})

FIG = config.FIGURES_DIR
SET_LABEL = {"color": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "pooled_hog": "Pooled HOG",
             "handcrafted": "All handcrafted", "transformer": "Swin-T backbone", "bovw": "BoVW", "all": "ALL"}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return name


def _df():
    return pd.read_csv(config.DATA_DIR / "dataset_index.csv")


def example_ids(n=4, seed=3):
    """A few VAL images of different breeds (fixed, reproducible choice) - 2 cats, 2 dogs."""
    df = _df()
    v = df[df.split == "val"]
    rng = np.random.default_rng(seed)
    cats = v[v.species == "cat"].breed.unique(); dogs = v[v.species == "dog"].breed.unique()
    breeds = list(rng.choice(cats, n // 2, replace=False)) + list(rng.choice(dogs, n - n // 2, replace=False))
    return [int(v[v.breed == b].image_id.iloc[0]) for b in breeds], breeds


def _img(image_id, size=128):
    return np.asarray(np.load(config.CACHE_DIR / f"images_{size}.npy", mmap_mode="r")[image_id])


def _vhist(ax, rgb, color, title):
    v = pp.to_hsv(rgb)[..., 2]
    h = pp.histogram256(v)
    ax.bar(np.arange(256), h, width=1.0, color=color)
    ax.set_title(title); ax.set_xlim(0, 255); ax.set_xlabel("intensity V (0-255)"); ax.set_ylabel("pixels")


# ------------------------------------------------------------------ dataset
def fig_dataset():
    df = _df()
    names = json.load(open(config.DATA_DIR / "breeds.json"))["label_to_breed"]
    ids = [int(df[df.label == c].image_id.iloc[0]) for c in range(0, 37, 3)][:12]
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
    for ax, i in zip(axes.ravel(), ids):
        ax.imshow(_img(i)); ax.set_title(df.breed[i].replace("_", " "), fontsize=8); ax.axis("off")
    _save(fig, "dataset_examples.png")
    dist = pd.read_csv(config.TABLES_DIR / "dataset_breed_distribution.csv")
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(dist))
    b = 0
    for col, c in [("train", BLUE), ("val", ORANGE), ("test", AQUA)]:
        ax.bar(x, dist[col], bottom=b, color=c, label=col.upper(), edgecolor="white", linewidth=0.5)
        b = b + dist[col]
    ax.set_xticks(x); ax.set_xticklabels([n.replace("_", " ") for n in dist.breed], rotation=75, fontsize=7)
    ax.set_ylabel("images"); ax.set_title("Images per breed in TRAIN / VAL / TEST (stratified split)")
    ax.legend(ncol=3, frameon=False)
    return _save(fig, "dataset_breed_distribution.png")


# ------------------------------------------------------------------ Figure 1: preprocessing examples
OPS = [("mean", "Mean filter 3x3", lambda x: pp.mean_filter(x)),
       ("gaussian", "Gaussian filter 5x5, sigma 1", lambda x: pp.gaussian_filter(x)),
       ("median", "Median filter 3x3", lambda x: pp.median_filter(x)),
       ("hist_eq", "Histogram equalisation (V channel)", lambda x: pp.hist_equalize(x)),
       ("stretch", "Contrast stretching 2-98 % (V channel)", lambda x: pp.contrast_stretch(x)),
       ("per_image", "Per-image intensity normalisation", lambda x: pp.intensity_normalize(x))]


def fig_preprocessing_examples():
    ids, breeds = example_ids()
    i = ids[0]
    img = _img(i)
    out = []
    for code, title, fn in OPS:
        proc = fn(img)
        fig, ax = plt.subplots(2, 2, figsize=(7, 5.4))
        ax[0, 0].imshow(img); ax[0, 0].set_title("Original (128x128)"); ax[0, 0].axis("off")
        ax[0, 1].imshow(proc); ax[0, 1].set_title(title); ax[0, 1].axis("off")
        _vhist(ax[1, 0], img, BLUE, "Histogram before"); _vhist(ax[1, 1], proc, ORANGE, "Histogram after")
        out.append(_save(fig, f"prep_{code}.png"))
    full = np.asarray(dataset.load_rgb(_df().image_name.map(lambda n: str(config.dataset_path() / "images" / f"{n}.jpg"))[i]))
    fig, ax = plt.subplots(2, 3, figsize=(9, 5.4))
    for k, s in enumerate((128, 96, 64)):
        r = pp.resize(full, s)
        ax[0, k].imshow(r, interpolation="nearest"); ax[0, k].set_title(f"{s}x{s}"); ax[0, k].axis("off")
        _vhist(ax[1, k], r, [BLUE, ORANGE, AQUA][k], f"Histogram {s}x{s}")
    out.append(_save(fig, "prep_resize.png"))
    # one overview of all operations on 3 images
    fig, ax = plt.subplots(3, 7, figsize=(14, 6.3))
    for r, i in enumerate(ids[:3]):
        im = _img(i)
        ax[r, 0].imshow(im); ax[r, 0].set_title("original" if r == 0 else ""); ax[r, 0].set_ylabel(breeds[r])
        for c, (code, title, fn) in enumerate(OPS):
            ax[r, c + 1].imshow(fn(im)); ax[r, c + 1].set_title(code if r == 0 else "")
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    out.append(_save(fig, "prep_overview.png"))
    return out


# ------------------------------------------------------------------ Figure 2: preprocessing accuracy
def fig_preprocessing_accuracy():
    t = pd.read_csv(config.TABLES_DIR / "table_1_1_preprocessing.csv")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    base = t.val_accuracy_1nn.iloc[0]
    colors = [GREY_TXT if e == "B0" else (BLUE if a > base else "#9cc3ee") for e, a in zip(t.experiment, t.val_accuracy_1nn)]
    ax.bar(t.experiment + "\n" + t.configuration.str.replace("128x128 + ", "").str.replace("128x128", "baseline"),
           100 * t.val_accuracy_1nn, color=colors, edgecolor="white")
    ax.axhline(100 * base, color=GREY_TXT, lw=1, ls="--"); ax.text(len(t) - 0.5, 100 * base, " baseline", va="bottom", ha="right", color=GREY_TXT)
    for k, a in enumerate(t.val_accuracy_1nn):
        ax.text(k, 100 * a + 0.2, f"{100*a:.1f}", ha="center", fontsize=8)
    ax.set_ylabel("VAL 1-NN accuracy (%)"); ax.set_title("Table 1.1: one preprocessing change at a time (all handcrafted features, 1-NN)")
    ax.tick_params(axis="x", labelsize=7)
    return _save(fig, "fig2_preprocessing_val_accuracy.png")


# ------------------------------------------------------------------ Figure 3: handcrafted visualisations
def fig_handcrafted():
    ids, breeds = example_ids()
    cfg = config.load("feature"); sel = config.load("preprocessing")["SELECTED"]
    imgs = [pp.apply_pipeline(_img(i, sel["resize"]), sel) for i in ids]
    fig, ax = plt.subplots(3, 4, figsize=(13, 7.5))
    nb = cfg["RGB_HIST_BINS"]
    for c, (im, b) in enumerate(zip(imgs, breeds)):
        ax[0, c].imshow(_img(ids[c])); ax[0, c].set_title(b.replace("_", " ")); ax[0, c].axis("off")
        v = color_features(im)
        h = v[24:24 + 3 * nb].reshape(3, nb)
        for k, (col, name) in enumerate(zip([RED, GREEN, BLUE], "RGB")):
            ax[1, c].plot(np.arange(nb), h[k], color=col, lw=2, label=name)
        ax[1, c].set_title("RGB histograms"); ax[1, c].set_xlabel(f"bin (of {nb})"); ax[1, c].set_ylabel("fraction")
        if c == 0:
            ax[1, c].legend(frameon=False)
        hue = v[24 + 3 * nb:]
        ax[2, c].bar(np.arange(len(hue)) * 360 / len(hue), hue, width=360 / len(hue) * 0.9, color=VIOLET, align="edge")
        ax[2, c].set_title("Hue histogram"); ax[2, c].set_xlabel("hue (deg)"); ax[2, c].set_ylabel("fraction")
    out = [_save(fig, "fig3_color_histograms.png")]

    P, R = cfg["LBP_NEIGHBORS"], cfg["LBP_RADIUS"]
    _, nbins = uniform_lut(P)
    fig, ax = plt.subplots(3, 4, figsize=(13, 7.5))
    for c, (im, b) in enumerate(zip(imgs, breeds)):
        codes = lbp_codes(pp.to_gray(im))
        ax[0, c].imshow(pp.to_gray(im), cmap="gray"); ax[0, c].set_title(f"{b.replace('_',' ')} (grey)"); ax[0, c].axis("off")
        ax[1, c].imshow(codes, cmap="viridis", interpolation="nearest"); ax[1, c].set_title(f"uniform LBP codes P={P} R={R}"); ax[1, c].axis("off")
        h = np.bincount(codes.ravel(), minlength=nbins) / codes.size
        ax[2, c].bar(np.arange(nbins), h, color=AQUA, width=0.9)
        ax[2, c].set_title("full-image LBP histogram"); ax[2, c].set_xlabel("pattern bin (last = non-uniform)"); ax[2, c].set_ylabel("fraction")
    out.append(_save(fig, "fig3_lbp_histograms.png"))

    L = cfg["GLCM_GRAY_LEVELS"]
    fig, ax = plt.subplots(2, 4, figsize=(13, 5.5))
    stats = []
    for c, (im, b) in enumerate(zip(imgs, breeds)):
        q = quantize(pp.to_gray(im), L)
        Pm = glcm(q, 0, 1, L)
        ax[0, c].imshow(Pm, cmap="Blues"); ax[0, c].set_title(f"GLCM d=1, 0 deg: {b.replace('_',' ')}")
        ax[0, c].set_xlabel("level j"); ax[0, c].set_ylabel("level i"); ax[0, c].grid(False)
        stats.append(glcm_stats(Pm))
    stats = np.array(stats)
    for k, s in enumerate(GSTATS[:4]):
        a = ax[1, k]
        a.bar(np.arange(4), stats[:, k], color=CAT, edgecolor="white")
        a.set_xticks(np.arange(4)); a.set_xticklabels([b.replace("_", "\n") for b in breeds], fontsize=7)
        a.set_title(f"GLCM {s} (d=1, 0 deg)")
    out.append(_save(fig, "fig3_glcm_statistics.png"))
    return out


# ------------------------------------------------------------------ Figure 4: VAL accuracy vs K
def fig_knn():
    g = pd.read_csv(config.TABLES_DIR / "table_1_3_knn_grid.csv")
    t = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv")
    sets = list(dict.fromkeys(g.feature_set))
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
    for ax, s in zip(axes.ravel(), sets):
        for dist, col in [("euclidean", BLUE), ("cosine", ORANGE)]:
            d = g[(g.feature_set == s) & (g.distance == dist)]
            ax.plot(d.K, 100 * d.val_acc, "-o", color=col, lw=2, ms=6, label=dist)
        nn1 = 100 * t[t.feature_set == s].nn1_val_acc.iloc[0]
        ax.axhline(nn1, color=GREY_TXT, ls="--", lw=1); ax.text(15, nn1, "1-NN", color=GREY_TXT, fontsize=7, va="bottom", ha="right")
        ch = g[(g.feature_set == s) & (g.chosen)]
        ax.plot(ch.K, 100 * ch.val_acc, "o", ms=12, mfc="none", mec="#191919", mew=1.5)
        ax.set_title(SET_LABEL[s]); ax.set_xticks([3, 5, 9, 15]); ax.set_ylabel("VAL acc (%)")
    axes[0, 0].legend(frameon=False)
    for a in axes[-1]:
        a.set_xlabel("K")
    fig.suptitle("VAL accuracy vs K (circle = chosen setting)", fontweight="bold")
    return _save(fig, "fig4_val_accuracy_vs_k.png")


# ------------------------------------------------------------------ Figure 5: mRMR
def fig_mrmr():
    t = pd.read_csv(config.TABLES_DIR / "table_1_4_feature_selection.csv")
    t12 = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(t.k, 100 * t.val_acc, "-o", color=BLUE, lw=2, ms=7, label="mRMR subset, K-NN of ALL")
    ax[0].axhline(100 * t12.loc["all", "knn_val_acc"], color=GREY_TXT, ls="--", lw=1)
    ax[0].text(100, 100 * t12.loc["all", "knn_val_acc"], f"ALL ({int(t12.loc['all','feature_count'])} features)", ha="right", va="bottom", color=GREY_TXT, fontsize=8)
    for k, a in zip(t.k, t.val_acc):
        ax[0].text(k, 100 * a + 0.5, f"{100*a:.1f}", ha="center", fontsize=8)
    ax[0].set_xticks(t.k); ax[0].set_xlabel("number of selected features k"); ax[0].set_ylabel("VAL accuracy (%)")
    ax[0].set_title("VAL accuracy vs k (mRMR on ALL)")
    b = np.zeros(len(t))
    for col, c, lab in [("n_handcrafted", BLUE, "handcrafted"), ("n_transformer", ORANGE, "transformer"), ("n_bovw", AQUA, "BoVW")]:
        ax[1].bar(t.k.astype(str), t[col], bottom=b, color=c, label=lab, edgecolor="white"); b += t[col].to_numpy()
    ax[1].set_xlabel("k"); ax[1].set_ylabel("selected features"); ax[1].set_title("Selected features per method"); ax[1].legend(frameon=False)
    return _save(fig, "fig5_mrmr_val_accuracy.png")


# ------------------------------------------------------------------ Figure 6: confusion matrices
def fig_confusions():
    names = json.load(open(config.DATA_DIR / "breeds.json"))["label_to_breed"]
    out = []
    t = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set")
    for s in ["handcrafted", "transformer", "bovw", "all"]:
        for split in ("val", "test"):
            C = np.load(config.METRICS_DIR / f"cm_{s}_knn_{split}.npy")
            Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
            fig, ax = plt.subplots(figsize=(8.5, 7.5))
            im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(37)); ax.set_yticks(range(37))
            ax.set_xticklabels([n.replace("_", " ") for n in names], rotation=90, fontsize=6)
            ax.set_yticklabels([n.replace("_", " ") for n in names], fontsize=6); ax.grid(False)
            ax.set_xlabel("predicted breed"); ax.set_ylabel("true breed")
            r = t.loc[s]
            acc = r[f"knn_{split}_acc"]
            ax.set_title(f"{SET_LABEL[s]} - K-NN (K={int(r.knn_K)}, {r.knn_distance}) - {split.upper()} accuracy {100*acc:.1f} %")
            fig.colorbar(im, ax=ax, fraction=0.04, label="fraction of the true class")
            out.append(_save(fig, f"fig6_confusion_{s}_{split}.png"))
    # the remaining feature sets in one figure (TEST)
    rest = ["color", "lbp", "glcm", "hog", "pooled_hog"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
    for ax, s in zip(axes.ravel(), rest):
        C = np.load(config.METRICS_DIR / f"cm_{s}_knn_test.npy")
        Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
        im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_xlabel("predicted breed"); ax.set_ylabel("true breed")
        r = t.loc[s]
        ax.set_title(f"{SET_LABEL[s]} - K={int(r.knn_K)}, {r.knn_distance} - TEST {100 * r.knn_test_acc:.1f} %", fontsize=10)
    last = axes.ravel()[-1]; last.axis("off")
    fig.colorbar(im, cax=last.inset_axes([0.1, 0.1, 0.07, 0.8]), label="fraction of the true class")
    out.append(_save(fig, "fig6_confusion_other_test.png"))
    return out


# ------------------------------------------------------------------ Figure 7: descriptor visualisations
def fig_descriptors():
    import cv2
    from src.milestone1.features.bovw import sift_one
    ids, breeds = example_ids()
    fig, ax = plt.subplots(4, 4, figsize=(12, 12))
    cfg = config.load("feature")
    for c, (i, b) in enumerate(zip(ids, breeds)):
        im = _img(i, 128)
        ax[0, c].imshow(im); ax[0, c].set_title(b.replace("_", " "))
        ax[1, c].imshow(hog_visual(im, cell=8), cmap="gray"); ax[1, c].set_title("HOG cells (shown at 128px, 8px cells)")
        ax[2, c].imshow(lbp_codes(pp.to_gray(im)), cmap="viridis"); ax[2, c].set_title("uniform LBP code map")
        im224 = _img(i, 224)
        kps, _ = sift_one(im224)
        vis = cv2.drawKeypoints(im224, kps, None, color=(255, 64, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        ax[3, c].imshow(vis); ax[3, c].set_title(f"SIFT keypoints: {len(kps)}")
        for r in range(4):
            ax[r, c].axis("off")
    out = [_save(fig, "fig7_descriptor_visualisations.png")]
    # gradient steps of HOG for one image
    im = _img(ids[0], 128)
    gx, gy, mag, ang = gradients(pp.to_gray(im))
    fig, ax = plt.subplots(1, 5, figsize=(14, 3))
    for a, (arr, t, cm) in zip(ax, [(pp.to_gray(im), "grey", "gray"), (gx, "Gx", "RdBu_r"), (gy, "Gy", "RdBu_r"),
                                     (mag, "magnitude", "gray"), (ang, "orientation (0-180)", "twilight")]):
        a.imshow(arr, cmap=cm); a.set_title(t); a.axis("off")
    out.append(_save(fig, "fig7_hog_gradient_steps.png"))
    return out


# ------------------------------------------------------------------ extra: tuning, BoVW, cost
def fig_tuning():
    t = pd.read_csv(config.TABLES_DIR / "stage2_descriptor_tuning.csv")
    groups = list(dict.fromkeys(zip(t.family, t.parameter)))
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.5))
    for ax, (f, p) in zip(axes.ravel(), groups):
        d = t[(t.family == f) & (t.parameter == p)]
        ax.bar(d.value.astype(str), 100 * d.val_accuracy_1nn, color=[BLUE if s else "#9cc3ee" for s in d.selected], edgecolor="white")
        for k, (a, n) in enumerate(zip(d.val_accuracy_1nn, d.feature_count)):
            ax.text(k, 100 * a, f"{100*a:.1f}\n({n}D)", ha="center", va="bottom", fontsize=7)
        ax.set_title(f"{f}: {p}"); ax.set_ylabel("VAL 1-NN acc (%)"); ax.tick_params(axis="x", labelsize=7)
        ax.set_ylim(0, 100 * d.val_accuracy_1nn.max() * 1.3)
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    fig.suptitle("Stage 2 descriptor parameter search (dark = selected)", fontweight="bold")
    out = [_save(fig, "stage2_descriptor_tuning.png")]
    b = pd.read_csv(config.TABLES_DIR / "stage4_bovw_vocabulary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].bar(b.vocabulary_size.astype(str), 100 * b.val_accuracy_1nn, color=[BLUE if s else "#9cc3ee" for s in b.selected])
    ax[0].set_xlabel("vocabulary size V"); ax[0].set_ylabel("VAL 1-NN acc (%)"); ax[0].set_title("BoVW: VAL accuracy")
    ax[1].bar(b.vocabulary_size.astype(str), b.kmeans_fit_s, color=ORANGE); ax[1].set_xlabel("V"); ax[1].set_ylabel("seconds")
    ax[1].set_title("k-means fit time (TRAIN sample)")
    out.append(_save(fig, "stage4_bovw_vocabulary.png"))
    return out


def fig_cost():
    c = pd.read_csv(config.TABLES_DIR / "table_1_5_cost.csv")
    m = c[c.category == "feature extraction"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(m.item, m.time_per_image_ms, color=BLUE)
    for k, v in enumerate(m.time_per_image_ms):
        ax.text(v, k, f" {v:.1f} ms", va="center", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("extraction time per image (ms, log scale)"); ax.set_title("Feature extraction cost per image")
    ax.invert_yaxis()
    out = [_save(fig, "cost_extraction_time.png")]
    t = pd.read_csv(config.TABLES_DIR / "table_1_2_feature_sets.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(t.feature_count, 100 * t.knn_val_acc, s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for _, r in t.iterrows():
        ax.annotate(SET_LABEL[r.feature_set], (r.feature_count, 100 * r.knn_val_acc), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("feature count (log)"); ax.set_ylabel("tuned K-NN VAL accuracy (%)")
    ax.set_title("Accuracy vs dimensionality per feature set")
    out.append(_save(fig, "accuracy_vs_dimension.png"))
    return out


def fig_transformer_diagram():
    meta = json.load(open(config.COST_DIR / "transformer_meta.json"))
    boxes = [("Input image", "224x224x3"), ("ImageNet\nnormalisation", "224x224x3")] + \
        [(n.split(" (")[0].replace("patch_embed", "Patch embed\n4x4").replace("stage", "Stage").replace("final LayerNorm", "LayerNorm")
          .replace("global average pool", "Global avg pool"), "x".join(str(v) for v in s[1:])) for n, s in meta["shapes"]]
    fig, ax = plt.subplots(figsize=(14, 2.6)); ax.axis("off")
    w = 1.0 / len(boxes)
    for k, (t, s) in enumerate(boxes):
        x = k * w
        frozen = 1 < k < len(boxes) - 1
        ax.add_patch(plt.Rectangle((x + 0.01, 0.3), w - 0.03, 0.5, transform=ax.transAxes,
                                   facecolor="#dbe9fa" if frozen else "#f2f2f2", edgecolor=BLUE if frozen else "#999999"))
        ax.text(x + w / 2 - 0.005, 0.6, t, ha="center", va="center", transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax.text(x + w / 2 - 0.005, 0.4, s, ha="center", va="center", transform=ax.transAxes, fontsize=7, color=GREY_TXT)
        if k < len(boxes) - 1:
            ax.annotate("", xy=(x + w + 0.008, 0.55), xytext=(x + w - 0.02, 0.55), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="#555555"))
    ax.text(0.5, 0.05, f"Swin-Tiny, {meta['n_parameters']/1e6:.1f} M parameters, all frozen (blue). Output: one 768-D vector per image. Classification head removed.",
            ha="center", transform=ax.transAxes, fontsize=9)
    return _save(fig, "transformer_architecture.png")


def run_all():
    out = [fig_dataset()]
    out += fig_preprocessing_examples(); out.append(fig_preprocessing_accuracy())
    out += fig_handcrafted(); out.append(fig_knn()); out.append(fig_mrmr()); out += fig_confusions()
    out += fig_descriptors(); out += fig_tuning(); out += fig_cost(); out.append(fig_transformer_diagram())
    return out


if __name__ == "__main__":
    print(run_all())
