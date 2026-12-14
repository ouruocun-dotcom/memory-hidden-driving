from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results/exact_scan.json").read_text())["scan"]
for row in d:
    row["ATP"]=float(row["ATP"])
    row["fixed"]=next(x for x in row["all"] if x["states"]==[1,2])
cert = json.loads((ROOT / "results/spectrum_exact.json").read_text())

fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
titles = ["(a) Fixed readout {1,2}", "(b) Best of 31 readouts (model selected)"]
specs = [
    ("zero", "Correlation zeros", "-", "#ff7f0e", 3, 1.8, None),
    ("tv",   "Grid total variation", "-", "#2ca02c", 4, 1.8, None),
    ("pole", "Correlation poles", "--", "#1f77b4", 5, 1.9, (4, 2.5)),
]
handle_map = {}

for j, title in enumerate(titles):
    atps = [r["ATP"] for r in d]
    for key, label, style, color, zord, lw, dashes in specs:
        vals = [r["fixed"][key] if j == 0 else max(x[key] for x in r["all"]) for r in d]
        kw = dict(color=color, linewidth=lw, zorder=zord, label=label)
        if dashes is not None:
            kw["dashes"] = dashes
        h, = axs[j].semilogx(atps, vals, style, **kw)
        if j == 0:
            handle_map[key] = h
    real = [float(r["ATP_decimal"]) for r in cert if r["all_nonstationary_real"]]
    h_real = axs[j].scatter(
        real, [2.16] * len(real), s=16, color=".6", marker="s", zorder=6,
        label="Real micro-spectrum: certified points",
    )
    if j == 0:
        handle_map["real"] = h_real
    axs[j].set(
        xlabel=r"ATP ($\mu$M)",
        ylabel=r"Model-based bound ($k_B T$)",
        title=title,
        ylim=(-0.03, 2.25),
    )
    axs[j].grid(alpha=0.15)

handles = [handle_map["pole"], handle_map["zero"], handle_map["tv"], handle_map["real"]]
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
(ROOT/'figures').mkdir(exist_ok=True)
fig.savefig(ROOT / "figures/comparison_certified_points.png", dpi=180)
fig.savefig(ROOT / "figures/comparison_certified_points.pdf")
plt.close(fig)

rows = []
for target in [31.6227766, 316.227766, 1000.0, 3162.27766]:
    r = min(d, key=lambda r: abs(r["ATP"] - target))
    for k in ["pole", "zero", "tv"]:
        a = np.array([v[k] for v in r["all"]])
        rows.append(dict(
            ATP_uM=r["ATP"], channel=k,
            min=float(a.min()), q25=float(np.quantile(a, 0.25)),
            median=float(np.median(a)), q75=float(np.quantile(a, 0.75)),
            max=float(a.max()), positive_count_above_1e_8=int((a > 1e-8).sum()),
            readouts=31, fixed_12=r["fixed"][k],
        ))
with (ROOT / "results/readout_spread.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
