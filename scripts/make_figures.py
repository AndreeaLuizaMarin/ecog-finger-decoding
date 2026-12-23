"""Draw the figures in results/figures/ from the JSON files in results/. Run after posthoc.py and summarise.py.

python scripts/make_figures.py                   # every figure that needs no recordings
python scripts/make_figures.py --data-dir data   # and onsets_sub3.png, drawn from training data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ecogdecode.approaches import APPROACHES
from ecogdecode.data import FINGERS, SCORED_FINGERS, load_subject
from ecogdecode.pipeline import prepare

RESULTS, FIGURES = Path("results"), Path("results/figures")
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, YELLOW, GREY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#a8a69e", "#e34948"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", [BLUE, "#f0efec", RED])
FAMILIES = {
    "competition": ("Competition entries, made causal", GREY),
    "classical": ("Classical", GREEN),
    "deep": ("Deep sequence models", BLUE),
    "new": ("Designed in this project", ORANGE),
}
SERIES = {  # name and colour of a decoder, the same in every line plot
    "lstm_selected": ("5b LSTM, selected electrodes", BLUE),
    "lstm": ("5 LSTM, all electrodes", ORANGE),
    "wiener": ("3 Wiener filter", GREEN),
    "lstm_others": ("LSTM pretrained on the other two patients", YELLOW),
    "lstm_selected_dropout": ("5b trained with electrode dropout", YELLOW),
    "liang_offline": ("2008 winner, offline", YELLOW),
}
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "figure.titlesize": 11,
        "figure.titleweight": "bold",
        "savefig.dpi": 200,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def new_figure(width: float, height: float, title: str, *shape: int, **options) -> tuple:
    fig = Figure(figsize=(width, height), layout="constrained")
    fig.suptitle(title, x=0.01, ha="left")
    return fig, fig.subplots(*shape, **options)


def approaches() -> None:
    rows = sorted(load("metrics.json").items(), key=lambda kv: kv[1]["score"])
    fig, ax = new_figure(8.6, 7.4, "Live decoding of the test segment")
    for i, (_, m) in enumerate(rows):
        ax.barh(i, m["score"], height=0.64, color=FAMILIES[m["family"]][1])
        ax.errorbar(m["score"], i, xerr=m["sd"] or None, color=INK, lw=1.2, capsize=2.5)
        ax.scatter(m["per_subject"].values(), [i] * 3, s=16, color=INK, edgecolor=SURFACE, zorder=3)
        text = f"{m['score']:.2f}" + (f" ± {m['sd']:.2f}" if m["sd"] else "")
        ax.text(1.02, i, text, transform=ax.get_yaxis_transform(), va="center")
    ax.axvline(0.46, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(0.455, -0.9, "2008 winner as submitted, offline (0.46)", fontsize=8, color=MUTED, ha="right", va="center")
    ax.set_yticks(range(len(rows)), [APPROACHES[key].name for key, _ in rows])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 0.7), ylim=(-1.3, len(rows) - 0.5), xlabel="Test r (mean of four fingers and three patients)")
    ax.grid(axis="x")
    handles = [Line2D([], [], color=color, lw=7, label=name) for name, color in FAMILIES.values()]
    handles += [
        Line2D([], [], color=INK, marker="o", lw=0, markersize=4.5, label="Each patient"),
        Line2D([], [], color=INK, marker="|", lw=1.2, markersize=8, label="SD over three training seeds"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    fig.savefig(FIGURES / "approaches.png")


def uncertainty() -> None:
    groups: dict[str, list[dict]] = {}
    for row in load("posthoc.json")["paired_differences"]:
        groups.setdefault(row["a"], []).append(row)
    title = "Differences in test r with 95 % intervals (seed 0, resampled 4 s blocks)"
    heights = [len(rows) for rows in groups.values()]
    fig, axes = new_figure(7.6, 4.6, title, len(groups), 1, sharex=True, height_ratios=heights)
    for ax, (a, rows) in zip(axes, groups.items()):
        for i, row in enumerate(rows):
            low, high = row["ci95"]
            clear = low > 0 or high < 0
            ax.plot([low, high], [i, i], color=INK if clear else MUTED, solid_capstyle="round")
            ax.scatter(row["difference"], i, s=40, color=BLUE if clear else SURFACE, edgecolor=BLUE, lw=1.6, zorder=3)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(len(rows)), [APPROACHES[row["b"]].name for row in rows])
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        ax.set_title(f"{APPROACHES[a].name}, minus:")
    axes[-1].set_xlabel("Difference in test r (open circles: the interval includes zero)")
    fig.savefig(FIGURES / "uncertainty.png")


def lag() -> None:
    profiles = load("posthoc.json")["lag_profiles"]
    lags = np.array(profiles.pop("lags_ms"))
    fig, ax = new_figure(7.6, 3.6, "Test r when the decoded trace is shifted in time")
    for key, profile in profiles.items():
        name, color = SERIES[key]
        best = int(np.argmax(profile))
        ax.plot(lags, profile, color=color, label=name)
        ax.scatter(lags[best], profile[best], s=36, color=color, edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.text(lags[best], profile[best] + 0.01, f"{lags[best]:+d} ms")
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set(
        xlabel="Shift (ms); positive: the decoder is late", ylabel="Test r (mean of three patients)", ylim=(0.25, 0.61)
    )
    ax.grid(axis="y")
    fig.legend(loc="outside lower center", ncols=3)
    fig.savefig(FIGURES / "lag.png")


def fingers(subject: str = "3") -> None:
    post = load("posthoc.json")["subjects"][subject]
    fig, axes = new_figure(8.0, 4.0, f"Correlation between fingers, patient {subject}, test segment", 1, 2)
    for ax, title, r in (
        (axes[0], "Recorded with recorded", post["recorded_cross_finger_r"]),
        (axes[1], "Decoded (5b) with recorded", post["approaches"]["lstm_selected"]["cross_finger_r"]),
    ):
        ax.imshow(r, cmap=DIVERGING, vmin=-1, vmax=1)
        for i, j in np.ndindex(5, 5):
            ax.text(j, i, f"{r[i][j]:.2f}", ha="center", va="center", color=SURFACE if abs(r[i][j]) > 0.75 else INK)
        ax.set_xticks(range(5), FINGERS)
        ax.set_yticks(range(5), FINGERS)
        ax.set(xlabel="recorded finger", ylabel=title.split()[0].lower() + " finger", title=title)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(FIGURES / f"fingers_sub{subject}.png")


def calibration() -> None:
    minutes = {"1.0": 1, "2.0": 2, "4.0": 4, "all": 6.5}
    fig, ax = new_figure(7.6, 4.2, "Test r against minutes of training data from the patient")
    summary = load("calibration.json")["summary"]
    for key in ("lstm_selected", "lstm", "lstm_others", "wiener"):
        name, color = SERIES[key]
        rows = [summary[key][m] for m in minutes]
        ax.errorbar(
            list(minutes.values()),
            [r["score"] for r in rows],
            yerr=[r["sd"] for r in rows],
            color=color,
            marker="o",
            markersize=5,
            capsize=2.5,
            label=name,
        )
    ax.set_xticks(list(minutes.values()), ["1", "2", "4", "6.5 (all)"])
    ax.set(
        xlabel="Minutes, counted back from the end of the training segment", ylabel="Test r (mean of three patients)"
    )
    ax.grid(axis="y")
    ax.legend(loc="lower right")
    fig.savefig(FIGURES / "calibration.png")


def electrode_loss() -> None:
    subjects = load("electrode_loss.json")["subjects"].values()
    fig, axes = new_figure(
        9.0, 3.8, "Test r as electrodes are lost (seed 0, mean of three patients)", 1, 2, sharey=True
    )
    for key in ("lstm_selected", "lstm", "lstm_selected_dropout"):
        name, color = SERIES[key]
        best = np.mean([s[key]["best_first"] for s in subjects], axis=0)
        random = np.mean([list(s[key]["random_mean"].values()) for s in subjects], axis=0)
        n_random = [int(k) for k in next(iter(subjects))[key]["random_mean"]]
        axes[0].plot(best, color=color, marker="o", markersize=4, label=name)
        axes[1].plot(n_random, random, color=color, marker="o", markersize=4)
    axes[0].set(xlabel="Electrodes lost, most informative first", ylabel="Test r")
    axes[1].set(xlabel="Electrodes lost at random (mean of 20 draws)", xticks=n_random)
    for ax in axes:
        ax.grid(axis="y")
    fig.legend(loc="outside lower center", ncols=3)
    fig.savefig(FIGURES / "electrode_loss.png")


def movement_onsets(flex: np.ndarray, rows: slice, before: int, after: int) -> np.ndarray:
    """Steps where flexion crosses 30 % of its range after at least ``before`` steps below that level."""
    low, high = np.percentile(flex[rows], [20, 99])
    above = flex > low + 0.3 * (high - low)
    steps = range(rows.start + before, rows.stop - after)
    return np.array([t for t in steps if above[t] and not above[t - before : t].any()])


def onsets(data_dir: str, subject: int = 3, before: int = 25, after: int = 50) -> None:
    """High gamma (75-115 Hz) around every movement of the training segment, on the electrode closest to each finger."""
    prep = prepare(load_subject(data_dir, subject, require_test_labels=False))
    rows = prep.train_rows
    gamma = prep.x[:, prep.cfg.names.index("75-115Hz") :: prep.cfg.n_per_channel]
    gamma = (gamma - gamma[rows].mean(axis=0)) / gamma[rows].std(axis=0)
    panels = []  # finger, electrode, high gamma of every movement, mean flexion
    for f in SCORED_FINGERS:
        flex = prep.y[:, f]
        electrode = int(np.argmax([abs(np.corrcoef(g, flex[rows])[0, 1]) for g in gamma[rows].T]))
        around = movement_onsets(flex, rows, before, after)[:, None] + np.arange(-before, after)
        panels.append((f, electrode, gamma[around, electrode], flex[around].mean(axis=0)))

    ms = np.arange(-before, after) * 40
    limit = np.percentile(np.abs(np.concatenate([power for _, _, power, _ in panels])), 98)
    title = f"High gamma around movement onset, patient {subject}, training segment"
    fig, axes = new_figure(10.4, 5.4, title, 2, 4, sharex=True, height_ratios=(1, 1.6))
    for (top, bottom), (f, electrode, power, movement) in zip(axes.T, panels):
        mean = power.mean(axis=0)
        scaled = np.interp(movement, (movement.min(), movement.max()), (mean.min(), mean.max()))
        top.plot(ms, mean, color=BLUE, label="Mean high gamma (z)")
        top.plot(ms, scaled, color=MUTED, lw=1.5, label="Mean flexion, scaled to the same range")
        top.set_title(f"{FINGERS[f].capitalize()}, electrode {electrode}")
        top.grid(axis="y")
        extent = (ms[0] - 20, ms[-1] + 20, len(power), 0)
        image = bottom.imshow(power, aspect="auto", cmap=DIVERGING, vmin=-limit, vmax=limit, extent=extent)
        bottom.yaxis.set_major_locator(MaxNLocator(integer=True))
        bottom.set_xlabel("Time from movement onset (ms)")
        bottom.spines[:].set_visible(False)
        for ax in (top, bottom):
            ax.axvline(0, color=INK, lw=1)
    axes[1, 0].set_ylabel("Movements, in order of recording")
    bar = fig.colorbar(image, ax=axes, shrink=0.55, anchor=(0, 0), aspect=24, label="High gamma (z)")
    bar.outline.set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.savefig(FIGURES / f"onsets_sub{subject}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help="also draw onsets_sub3.png, which needs the recordings")
    args = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for draw in (approaches, uncertainty, lag, fingers, calibration, electrode_loss):
        draw()
    if args.data_dir:
        onsets(args.data_dir)


if __name__ == "__main__":
    main()
