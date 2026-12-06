# -*- coding: utf-8 -*-
"""Regenerate Figure 3 with load defined as false alarms as a share of the good
(negative) parts, matching the report's definition.  Earlier version divided by
all test images, which made the axis and the caption disagree (6% line = 475 instead
of 239)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/tmp/ind/"
NAVY = "#1F4E79"; RED = "#C00000"; GREEN = "#3B7A3B"; GRAY = "#7F7F7F"

z = np.load(OUT + "probs.npz")
pt, yt = z["pt"], z["yte"]
nneg = int((yt == 0).sum()); npos = int((yt == 1).sum())

ts = np.unique(np.concatenate([[1e-6], np.logspace(-4, 0.0, 401)]))
xs, ys = [], []
for t in ts:
    pred = pt >= t
    fp = int(((pred) & (yt == 0)).sum())
    xs.append(fp / nneg * 100)
    ys.append((pred & (yt == 1)).sum() / npos)

sel = {0.4266: "F1-optimal", 0.0891: "Recall 0.95"}
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(xs, ys, lw=1.8, color=NAVY)
for t, c, mk in [(0.4266, RED, "o"), (0.0891, GREEN, "s")]:
    pred = pt >= t
    fp = int(((pred) & (yt == 0)).sum())
    rec = (pred & (yt == 1)).sum() / npos
    ax.scatter(fp / nneg * 100, rec, s=36, color=c, marker=mk, zorder=5,
               label=sel[t] + f": {fp} alarms, R={rec:.3f}")
ax.axvline(5, color=GRAY, ls="--", lw=1)
ax.text(5.8, 0.40, "5% budget\n(199 allowed)", fontsize=6.5, color=GRAY)
ax.set_xlabel("Review load (false alarms, % of good parts)", fontsize=8)
ax.set_ylabel("Recall (test)", fontsize=8)
ax.tick_params(labelsize=7.5); ax.set_xlim(-3, 103); ax.set_ylim(-0.02, 1.03)
ax.legend(fontsize=6.5, loc="lower right")
ax.set_title("Recall against false-alarm load (held-out test)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT + "fig4_capacity_v2.png", dpi=300); plt.close(fig)
print("ok", len(xs))
