"""
Optional figures. matplotlib is not a plugin dependency, so every function returns
False (and draws nothing) when it cannot be imported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import ValidationMetrics


def matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def scatter_plot(
    path: Path | str,
    product: np.ndarray,
    reference: np.ndarray,
    metrics: ValidationMetrics,
    *,
    unit: str = "m",
    product_label: str = "BIOMASS",
    reference_label: str = "Reference",
) -> bool:
    """Draw a product-vs-reference scatter (density-shaded when large) with the 1:1 line and
    the ±tolerance envelope. Returns False if matplotlib is unavailable."""
    if not matplotlib_available():
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = np.asarray(product, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    hi = float(np.nanmax([p.max(), r.max()])) * 1.05
    lo = min(0.0, float(np.nanmin([p.min(), r.min()])))

    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=150)
    if p.size > 2000:
        hb = ax.hexbin(r, p, gridsize=60, mincnt=1, bins="log", cmap="viridis", extent=(lo, hi, lo, hi))
        fig.colorbar(hb, ax=ax, label="cells (log)")
    else:
        ax.scatter(r, p, s=6, alpha=0.5, color="#1f6f8b", edgecolors="none")
    line = np.array([lo, hi])
    ax.plot(line, line, color="black", lw=1, label="1:1")
    t = metrics.tolerance
    ax.plot(line, line * (1 + t), color="grey", lw=0.8, ls="--", label=f"±{t:.0%}")
    ax.plot(line, line * (1 - t), color="grey", lw=0.8, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{reference_label} [{unit}]")
    ax.set_ylabel(f"{product_label} [{unit}]")
    text = (
        f"n = {metrics.n}\n"
        f"bias = {metrics.bias:.2f} {unit}\n"
        f"RMSE = {metrics.rmse:.2f} {unit} ({metrics.rrmse:.0%})\n"
        f"R² = {metrics.r2:.2f}, slope = {metrics.slope:.2f}\n"
        f"baseline RMSE = {metrics.baseline_rmse:.2f} {unit}\n"
        f"within ±{t:.0%}: {metrics.frac_within_tolerance:.0%}"
    )
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8})
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(str(path))
    plt.close(fig)
    return True
