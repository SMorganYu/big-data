"""Common reproducible synthetic data and plotting helpers."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results")
def save(name, values=None):
    OUT.mkdir(exist_ok=True)
    fig = plt.gcf()
    # Colorbar and some custom axes do not participate in tight_layout.
    if all(getattr(ax, "get_subplotspec", lambda: None)() is not None for ax in fig.axes):
        fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    if values is not None:
        (OUT / (name + ".json")).write_text(json.dumps(values, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

def series(n=1000, seed=2026):
    """Five dependent, nonstationary synthetic sensor series (not actual measurements)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 5))
    mixing = np.array([[1,.4,0,.2,0],[.3,1,.2,0,.2],[0,.3,1,.4,0],[.2,0,.4,1,.3],[0,.2,0,.3,1.]])
    t = np.arange(n)
    return np.cumsum(a @ mixing, axis=0) + np.column_stack([4*np.sin(t/(13+3*j)) for j in range(5)])
