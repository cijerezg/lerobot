"""Training time distributions of MolmoAct2 and FLUX 3, on one axis: noise level (0 = clean, 1 = noise).

MolmoAct2 has noise at t = 0, FLUX 3 at t = 1, so MolmoAct2 is drawn against 1 - t.

uv run --no-project --python .venv/bin/python lerobot/adhocs/time_distributions/plot.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

from lerobot.policies.flux3.configuration_flux3 import Flux3Config
from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config

flux = Flux3Config()
molmo = MolmoAct2Config()
a, b = molmo.flow_matching_beta_alpha, molmo.flow_matching_beta_beta
width, shift = flux.train_timestep_width, flux.train_timestep_shift
mean, std = flux.video_logit_mean, flux.video_logit_std

x = np.linspace(1e-4, 1 - 1e-4, 20001)

# CDF of the noise level for each distribution
from scipy.stats import beta as beta_dist

cdf_molmo = 1 - beta_dist.cdf(1 - x, a, b)
unshifted = x / (shift - (shift - 1) * x)  # inverse of the rational shift
cdf_action = expit(logit(unshifted) / width)
cdf_video = norm.cdf((logit(x) - mean) / std)

series = [
    (f"MolmoAct2 actions: Beta({a:g}, {b:g})", cdf_molmo, "#2a78d6"),
    (f"FLUX 3 actions: logistic width {width:g}, shift {shift:g}", cdf_action, "#eb6834"),
    (f"FLUX 3 video: logit-normal({mean:g}, {std:g})", cdf_video, "#1baf7a"),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#fcfcfb")
for ax in axes:
    ax.set_facecolor("#fcfcfb")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("noise level (0 = clean, 1 = pure noise)")

for label, cdf, color in series:
    axes[0].plot(x, np.gradient(cdf, x), color=color, linewidth=2, label=label)
    axes[1].plot(x, cdf, color=color, linewidth=2, label=label)
    median = x[np.searchsorted(cdf, 0.5)]
    axes[1].plot(median, 0.5, "o", color=color, markersize=8, markeredgecolor="#fcfcfb", markeredgewidth=2)
    axes[1].annotate(f"{median:.2f}", (median, 0.5), textcoords="offset points", xytext=(-8, 8),
                     ha="right", color="#0b0b0b", fontsize=9)

axes[0].set_yscale("log")
axes[0].set_ylim(1e-2, 1e2)
axes[0].set_ylabel("density (log scale)")
axes[0].set_title("Density", loc="left")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
axes[1].set_ylabel("share of draws below this noise level")
axes[1].set_title("Cumulative share (dots = medians)", loc="left")

fig.suptitle("Training time distributions", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
out = Path(__file__).with_name("time_distributions.png")
fig.savefig(out, dpi=150)
print(out)
for label, cdf, _ in series:
    q = [x[np.searchsorted(cdf, p)] for p in (0.1, 0.5, 0.9)]
    print(f"{label}: 10% {q[0]:.3f}  median {q[1]:.3f}  90% {q[2]:.3f}")
