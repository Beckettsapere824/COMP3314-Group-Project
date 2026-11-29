"""Figures and numbers for the v2 slide deck.

Everything here is recomputed with our own NJW implementation (src/njw_spectral)
or read from results/tables that those scripts wrote. No sklearn.SpectralClustering.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.datasets import make_circles, make_moons
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from njw_spectral import (
    KMeansConfig,
    gaussian_affinity,
    njw_spectral_clustering,
    normalize_rows,
    normalized_affinity,
    sigma_knn_median,
    top_eigenvectors,
)
from njw_spectral.datasets import make_three_circles, make_moons_with_bridge
from njw_spectral.plotting import save_figure

ASSET = ROOT / "slides" / "assets" / "gen"
ASSET.mkdir(parents=True, exist_ok=True)

# palette matching the deck
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
NAVY = "#152C43"
SLATE = "#5A6B7D"
GREY = "#9AA5B1"
WARM = "#F4EDE4"
CARD = "#FFFFFF"
RING = [TEAL, ORANGE, "#457B9D", "#E9C46A"]


def fmt2(x: float) -> str:
    return f"{x:.2f}"


def math_png(tex: str, stem: str, size: int = 18, color: str = "#152C43") -> tuple[Path, float, float]:
    """Render a single math expression to a transparent PNG. Returns path, width_in, height_in."""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    t = ax.text(0.5, 0.5, tex, fontsize=size, color=color, ha="center", va="center")
    fig.canvas.draw()
    bbox = t.get_window_extent(renderer=fig.canvas.get_renderer())
    # pad a little
    w_px = bbox.width + 8
    h_px = bbox.height + 8
    fig.set_size_inches(w_px / 100, h_px / 100)
    ax.clear()
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.5, tex, fontsize=size, color=color, ha="center", va="center")
    path = ASSET / f"{stem}.png"
    fig.savefig(path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    # approximate inches at 96 dpi for PowerPoint
    from PIL import Image
    im = Image.open(path)
    w_in, h_in = im.size[0] / 96, im.size[1] / 96
    return path, w_in, h_in


def _scatter(ax, P, labels=None, colors=None, s=12, edge=True):
    if labels is None:
        ax.scatter(P[:, 0], P[:, 1], c=SLATE, s=s, linewidths=0.3 if edge else 0,
                   edgecolors="white" if edge else "none")
    else:
        for c in np.unique(labels):
            m = labels == c
            col = (colors or RING)[int(c) % len(RING)]
            ax.scatter(P[m, 0], P[m, 1], c=col, s=s, linewidths=0.3 if edge else 0,
                       edgecolors="white" if edge else "none")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def motivation_png() -> Path:
    """Two moons: truth vs K-means."""
    P, y = make_moons(n_samples=400, noise=0.05, random_state=0)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(P)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, lab, title in zip(axes, [y, km], ["Expected groups", "K-means (k = 2)"]):
        _scatter(ax, P, lab)
        ax.set_title(title, fontsize=11, color=NAVY, pad=6)
    # centroid crosses on the K-means panel
    cents = KMeans(n_clusters=2, n_init=10, random_state=0).fit(P).cluster_centers_
    axes[1].scatter(cents[:, 0], cents[:, 1], marker="x", s=80, c=NAVY, linewidths=2, zorder=5)
    # dashed decision line (perpendicular bisector of the two centres)
    c0, c1 = cents
    mid = (c0 + c1) / 2
    d = c1 - c0
    n = np.array([-d[1], d[0]])
    n = n / (np.linalg.norm(n) + 1e-12)
    t = np.linspace(-2.5, 2.5, 50)
    line = mid + t[:, None] * n
    axes[1].plot(line[:, 0], line[:, 1], "--", color=GREY, lw=1.2)
    fig.tight_layout()
    path = ASSET / "motivation.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def stage1_grid_png() -> Path:
    """Truth / K-means / NJW on circles, moons, blobs."""
    from sklearn.datasets import make_blobs
    configs = [
        ("circles", *make_circles(n_samples=400, noise=0.05, factor=0.5, random_state=0)),
        ("moons", *make_moons(n_samples=400, noise=0.05, random_state=0)),
        ("blobs", *make_blobs(n_samples=400, centers=3, random_state=0)),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(8.5, 8.0))
    for row, (name, P, y) in enumerate(configs):
        k = len(np.unique(y))
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(P)
        sigma = sigma_knn_median(P, n_neighbors=7)
        res = njw_spectral_clustering(P, k=k, sigma=sigma, kmeans=KMeansConfig(random_state=0))
        for col, (lab, title) in enumerate([
            (y, "Truth"),
            (km, f"K-means  ARI={fmt2(adjusted_rand_score(y, km))}"),
            (res.labels, f"NJW  ARI={fmt2(adjusted_rand_score(y, res.labels))}"),
        ]):
            _scatter(axes[row, col], P, lab, s=8)
            if row == 0:
                axes[row, col].set_title(title.split("  ")[0], fontsize=11, color=NAVY)
            if col == 0:
                axes[row, col].set_ylabel(name, fontsize=11, color=NAVY)
            if col > 0:
                axes[row, col].text(0.5, -0.08, title.split("  ", 1)[-1], transform=axes[row, col].transAxes,
                                    ha="center", fontsize=9, color=SLATE)
    fig.tight_layout()
    path = ASSET / "stage1_grid.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def toy_d_png() -> dict:
    """Six-point toy example used in the algorithm walkthrough.

    Returns a dict of paths and numeric values for the deck.
    """
    # two groups of three points, with one weak cross edge
    P = np.array([
        [0.0, 0.0],
        [0.5, 0.3],
        [0.2, 0.6],
        [2.0, 0.1],
        [2.4, 0.4],
        [2.1, 0.7],
    ], dtype=float)
    sigma = 0.7
    A = gaussian_affinity(P, sigma)
    # force the weak link between 2 and 4 to be visible and controlled
    A[1, 3] = A[3, 1] = 0.07
    d = A.sum(axis=1)
    _, L = normalized_affinity(A)
    vals, X, next_val = top_eigenvectors(L, k=2)
    Y, lengths = normalize_rows(X)
    labels = KMeansConfig(random_state=0).build(2, Y).fit_predict(Y)

    out = {
        "P": P,
        "A": A,
        "d": d,
        "L": L,
        "vals": vals,
        "next_val": next_val,
        "X": X,
        "Y": Y,
        "lengths": lengths,
        "labels": labels,
        "sigma": sigma,
    }

    # panel: points coloured by group
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    _scatter(ax, P, labels, s=60)
    for i, (x, y) in enumerate(P):
        ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9, color=NAVY)
    path = ASSET / "toy_d.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out["img_points"] = path
    return out


def build_v2() -> dict:
    """Assemble everything the v2 deck needs."""
    D = {}
    D["img_motivation"] = motivation_png()
    D["img_stage1"] = stage1_grid_png()
    D["toy"] = toy_d_png()
    # moons ARI for the close slide
    P, y = make_moons(n_samples=400, noise=0.05, random_state=0)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(P)
    sigma = sigma_knn_median(P, n_neighbors=7)
    res = njw_spectral_clustering(P, k=2, sigma=sigma, kmeans=KMeansConfig(random_state=0))
    D["moons_final"] = {"km": adjusted_rand_score(y, km), "njw": adjusted_rand_score(y, res.labels)}
    return D


def build_v3() -> dict:
    """v3 needs the toy walkthrough plus a sigma sweep and k-page numbers."""
    D = build_v2()
    # sigma sweep on moons
    P, y = make_moons(n_samples=400, noise=0.05, random_state=0)
    sigma0 = sigma_knn_median(P, n_neighbors=7)
    rs = [0.25, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0]
    frames = []
    for r in rs:
        res = njw_spectral_clustering(P, k=2, sigma=r * sigma0, kmeans=KMeansConfig(random_state=0))
        frames.append({"r": r, "ari": adjusted_rand_score(y, res.labels), "labels": res.labels})
    # circles curve for the dashed overlay
    Pc, yc = make_circles(n_samples=400, noise=0.05, factor=0.5, random_state=0)
    sc0 = sigma_knn_median(Pc, n_neighbors=7)
    curve = {"moons": [], "circles": []}
    for r in rs:
        rm = njw_spectral_clustering(P, k=2, sigma=r * sigma0, kmeans=KMeansConfig(random_state=0))
        rc = njw_spectral_clustering(Pc, k=2, sigma=r * sc0, kmeans=KMeansConfig(random_state=0))
        curve["moons"].append((r, adjusted_rand_score(y, rm.labels)))
        curve["circles"].append((r, adjusted_rand_score(yc, rc.labels)))
    keep = list(range(0, len(P), 3))  # subsample for scatter on slides
    D["moons_sweep"] = {"P": P, "y": y, "sigma0": sigma0, "frames": frames, "curve": curve, "keep": keep}

    # three-circles wrong-k
    Pt, yt = make_three_circles(n_samples=450, noise=0.03, random_state=0)
    st = sigma_knn_median(Pt, n_neighbors=7)
    wrong_k = {}
    for k in (2, 3):
        for r in (0.7, 1.0):
            res = njw_spectral_clustering(Pt, k=k, sigma=r * st, kmeans=KMeansConfig(random_state=0))
            wrong_k[(k, r)] = adjusted_rand_score(yt, res.labels)
    # merge score for k=2: treat middle+outer as one
    res2 = njw_spectral_clustering(Pt, k=2, sigma=st, kmeans=KMeansConfig(random_state=0))
    merge = yt.copy()
    merge[yt != 0] = 1  # inner vs rest
    wrong_k["k2_vs_merge"] = adjusted_rand_score(merge, res2.labels)
    D["wrong_k"] = wrong_k
    D["three_rings"] = {"P": Pt, "y": yt}

    # bridge example numbers
    Pb, yb = make_moons_with_bridge(n_samples=400, noise=0.05, bridge_points=12, random_state=0)
    sb = sigma_knn_median(Pb, n_neighbors=7)
    resb = njw_spectral_clustering(Pb, k=2, sigma=sb, kmeans=KMeansConfig(random_state=0))
    D["bridge"] = {"ari": adjusted_rand_score(yb, resb.labels)}
    return D


def k_page_png() -> tuple[Path, dict]:
    """Three panels: truth, k=2, k=3 on three rings."""
    Pt, yt = make_three_circles(n_samples=450, noise=0.03, random_state=0)
    st = sigma_knn_median(Pt, n_neighbors=7)
    res2 = njw_spectral_clustering(Pt, k=2, sigma=st, kmeans=KMeansConfig(random_state=0))
    res3 = njw_spectral_clustering(Pt, k=3, sigma=st, kmeans=KMeansConfig(random_state=0))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, lab, title in zip(axes, [yt, res2.labels, res3.labels],
                              ["Three rings (truth)", "NJW, k = 2", "NJW, k = 3"]):
        _scatter(ax, Pt, lab, s=10)
        ax.set_title(title, fontsize=11, color=NAVY, pad=6)
    fig.tight_layout()
    path = ASSET / "k_page.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # numbers already in build_v3; recompute a compact dict
    merge = yt.copy()
    merge[yt != 0] = 1
    nums = {
        (2, 1.0): adjusted_rand_score(yt, res2.labels),
        (3, 1.0): adjusted_rand_score(yt, res3.labels),
        "k2_vs_merge": adjusted_rand_score(merge, res2.labels),
    }
    res3b = njw_spectral_clustering(Pt, k=3, sigma=0.7 * st, kmeans=KMeansConfig(random_state=0))
    nums[(3, 0.7)] = adjusted_rand_score(yt, res3b.labels)
    return path, nums


if __name__ == "__main__":
    D = build_v3()
    print("moons_final", D["moons_final"])
    print("sweep ARIs", [round(f["ari"], 3) for f in D["moons_sweep"]["frames"]])
    print("wrong_k", D["wrong_k"])
    print("bridge", D["bridge"])
