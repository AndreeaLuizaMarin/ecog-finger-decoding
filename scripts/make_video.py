"""Video of approach 5b on the whole test segment, in real time (needs ffmpeg), and a GIF excerpt of it.

    python scripts/make_video.py --data-dir data                    # brain activity, recorded and decoded movement
    python scripts/make_video.py --offline liang_offline            # recorded, live, and the 2008 winner offline
    python scripts/make_video.py --offline lstm_selected_offline    # recorded, live, and approach 5b offline
    python scripts/make_video.py --data-dir data --still 70         # one frame as PNG

Hands and traces show the raw output every 40 ms. Each trace is drawn relative to its own resting level and scaled by
the recorded range (``handviz.display_flexion``); the r values belong to the raw outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ecogdecode.data import load_subject
from ecogdecode.features import Standardiser
from ecogdecode.handviz import (
    BG,
    HAND_YLIM,
    LIVE,
    MUTED,
    OFFLINE,
    PANEL,
    RECORDED,
    STEP_S,
    HandArtist,
    Look,
    display_flexion,
    fade_bottom,
    hand_axes,
    progress_bar,
    set_traces,
    trace_panel,
)
from ecogdecode.pipeline import prepare
from ecogdecode.provenance import record_test_look
from ecogdecode.render import gif_excerpt, render_mp4

RESULTS = Path("results")
RASTER_STEPS = 100
OFFLINE_DECODERS = {  # name of the video, and what the decoder is
    "liang_offline": ("live_vs_offline", "2008 competition winner, as published"),
    "lstm_selected_offline": ("lstm_live_vs_offline", "the same LSTM, given every offline liberty"),
}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def offline_score(key: str, s: int) -> float:
    if key == "lstm_selected_offline":
        return load("offline/lstm_offline.json")["subjects"][str(s)]["runs"][0]["score"]
    return load("offline/replicas.json")[str(s)][key]["score"]


def high_gamma(data_dir: str, s: int, n_show: int = 24) -> tuple[np.ndarray, int, int]:
    """High gamma of the electrodes that follow movement best in the training segment, for display.

    Returns the activity (steps, electrodes), the first test step and the number of electrodes of the patient.
    """
    prep = prepare(load_subject(data_dir, s))
    x = Standardiser().fit(prep.x[prep.train_rows]).transform(prep.x)
    gamma = x.reshape(len(x), -1, prep.cfg.n_per_channel)[..., 3:].mean(axis=-1)  # mean of the three bands
    y = prep.y[prep.train_rows]
    speed = np.abs(np.diff(y, axis=0, prepend=y[:1])).sum(axis=1)
    r = [np.corrcoef(g, speed)[0, 1] for g in gamma[prep.train_rows].T]
    return gamma[:, np.argsort(r)[::-1][:n_show]], prep.test_rows.start, gamma.shape[1]


def add_raster(fig: Figure, n_show: int, n_electrodes: int):
    ax = fig.add_axes([0.045, 0.43, 0.25, 0.36], facecolor=PANEL)
    image = ax.imshow(
        np.zeros((n_show, RASTER_STEPS)),
        aspect="auto",
        cmap="magma",
        vmin=-0.8,
        vmax=2.2,
        extent=(-RASTER_STEPS * STEP_S, 0, n_show, 0),
        interpolation="nearest",
    )
    fig.text(0.045, 0.832, "Brain activity in", fontsize=12.5, fontweight="bold")
    fig.text(0.045, 0.806, "high-gamma power, standardised", fontsize=9, color=MUTED)
    ax.set_xlabel("seconds before now", fontsize=9)
    ax.set_ylabel(f"{n_show} most movement-related\nof {n_electrodes} electrodes", fontsize=9)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(labelsize=8.5, length=0)
    return image


def add_hand(fig: Figure, left: float, title: str, subtitle: str, look: Look) -> HandArtist:
    fig.text(left + 0.155, 0.832, title, ha="center", fontsize=12.5, fontweight="bold")
    fig.text(left + 0.155, 0.806, subtitle, ha="center", fontsize=9, color=MUTED)
    ax = hand_axes(fig, [left, 0.385, 0.31, 0.41])
    hand = HandArtist(ax, look, ghost=look is not RECORDED)
    fade_bottom(ax, HAND_YLIM[0], -0.95)
    return hand


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--subject", type=int, default=3)
    ap.add_argument("--offline", choices=OFFLINE_DECODERS, help="show this offline decoder instead of brain activity")
    ap.add_argument("--still", type=float, help="write only the frame at this time (s), as PNG")
    ap.add_argument("--gif", type=float, nargs=2, default=(60, 16), metavar=("START", "SECONDS"))
    ap.add_argument("--jobs", type=int, default=2, help="processes that draw frames (Linux and macOS)")
    args = ap.parse_args()
    record_test_look("video (make_video.py)", {"offline": args.offline})

    s, preds = args.subject, RESULTS / "preds"
    recorded = np.load(preds / f"truth_sub{s}.npy")
    live = np.load(preds / f"lstm_selected_sub{s}.npy")[1:]  # the file starts at the last training step
    r_live = load("runs/lstm_selected.json")["subjects"][str(s)]["runs"][0]["score"]
    facts = ["Electrocorticography (ECoG)", f"patient {s}", "whole blind test segment"]
    legend = [("recorded", RECORDED.trace, 2)]
    if args.offline:
        name, description = OFFLINE_DECODERS[args.offline]
        title = "The same finger movements, decoded live and offline"
        facts += ["live = past signal only", "offline = may use signal after each moment"]
        offline = np.load(RESULTS / "offline" / "preds" / f"{args.offline}_sub{s}.npy")
        n = min(len(recorded), len(live), len(offline))
        traces = display_flexion(recorded[:n], (live[:n], offline[:n]))
        r_offline = offline_score(args.offline, s)
        hands = [
            (0.02, "Recorded movement", "data glove", RECORDED),
            (0.345, "Live decoder", f"one LSTM, approach 5b  ·  r = {r_live:.2f}", LIVE),
            (0.67, "Offline decoder", f"{description}  ·  r = {r_offline:.2f}", OFFLINE),
        ]
        legend += [("live", LIVE.trace, 2), ("offline", OFFLINE.trace, 2)]
        legend += [("white outline on a decoded hand = recorded pose", "white", 1.2)]
        lines_drawn = [(0, 1.5), (2, 1.3), (1, 1.4)]  # trace and line width, from back to front
    else:
        name = "hand_live"
        title = "Decoding finger movements from the human brain, live"
        facts += ["one LSTM model (approach 5b)", "a new output every 40 ms from past signal only"]
        gamma, test_start, n_electrodes = high_gamma(args.data_dir, s)
        n = min(len(recorded), len(live))
        traces = display_flexion(recorded[:n], (live[:n],))
        hands = [
            (0.325, "Recorded movement", "data glove", RECORDED),
            (0.655, "Decoded from the brain", f"one LSTM model (approach 5b)  ·  r = {r_live:.2f}", LIVE),
        ]
        legend += [("decoded", LIVE.trace, 2), ("white outline on the decoded hand = recorded pose", "white", 1.2)]
        lines_drawn = [(0, 1.5), (1, 1.4)]
    legend += [("raw output every 40 ms, no smoothing", "none", 1)]
    looks = [look for *_, look in hands]

    def build():
        fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
        fig.text(0.035, 0.952, title, fontsize=19, fontweight="bold")
        fig.text(0.035, 0.914, "  ·  ".join(facts), fontsize=10.5, color=MUTED)
        clock = fig.text(0.965, 0.952, "", ha="right", fontsize=15)
        bar = progress_bar(fig, n * STEP_S)
        raster = None if args.offline else add_raster(fig, gamma.shape[1], n_electrodes)
        artists = [add_hand(fig, *hand) for hand in hands]
        handles = [Line2D([], [], color=color, lw=lw, label=label) for label, color, lw in legend]
        styles = [(looks[i].trace, lw) for i, lw in lines_drawn]
        times, lines = trace_panel(fig, [0.085, 0.075, 0.88, 0.265], styles, handles, win_steps=200)

        def update(t: int) -> None:
            if raster is not None:
                now = test_start + t + 1
                raster.set_data(gamma[now - RASTER_STEPS : now].T)
            for hand, flexion in zip(artists, traces):
                hand.update(flexion[t], ghost_flex=traces[0][t])
            set_traces(lines, times, [traces[i] for i, _ in lines_drawn], t)
            clock.set_text(f"{(t + 1) * STEP_S:5.1f} s of {n * STEP_S:.0f} s")
            bar.set_width((t + 1) * STEP_S)

        return fig, update

    out = RESULTS / "figures"
    if args.still is not None:
        fig, update = build()
        update(round(args.still / STEP_S))
        fig.savefig(out / f"{name}_sub{s}_still.png")
        return
    mp4 = render_mp4(build, n, out / f"{name}_sub{s}.mp4", jobs=args.jobs)
    gif_excerpt(mp4, out / f"{name}_sub{s}.gif", *args.gif)


if __name__ == "__main__":
    main()
