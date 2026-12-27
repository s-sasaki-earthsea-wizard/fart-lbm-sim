"""Draw the map of sounds of the self-oscillating valve and judge the predictions.

Usage, after all parts of scripts/map_sounds.py:

  docker compose run --rm sim python3 scripts/plot_valve.py outputs/m3a_map outputs/m3a_figures
"""

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import BoundaryNorm, ListedColormap

from map_sounds import AXES, DT, KINDS, WATCH_S, classify
from ti_runtime import init_taichi_cpu
from valve_model import ValveBatch, ValveConfig
from visualizer import INK, MUTED, STYLE

COLORS = {"closed": "#efefef", "leak": "#bfbfbf", "open": "#257de0", "closing": "#f47230"}
NAMES = {
    "closed": "closed",
    "leak": "flows, no vibration",
    "open": "vibrates, never shuts",
    "closing": "vibrates and shuts",
}
LABELS = {
    "pressure_pa": ("Pressure of the abdomen (kPa)", 1e-3, False),
    "closing_pressure_pa": ("Closing pressure (kPa)", 1e-3, False),
    "frequency_hz": ("Natural frequency of an edge (Hz)", 1.0, False),
    "pocket_ml": ("Gas in the pocket (mL)", 1.0, True),
    "damping_ratio": ("Damping ratio", 1.0, True),
    "coupling": ("Spring between the edges", 1.0, True),
}
TITLES = {
    "stiffness": "Stiffer tissue",
    "pocket": "Size of the pocket",
    "tissue": "Assumed values, at 2.8 kPa",
    "tissue_6kpa": "Assumed values, at 6 kPa",
}
MARKED = ("leak", "open", "closing")  # variants of configs/m3a_sounds.yaml
PLACES = {"closed": (1.5, 2.6), "leak": (6.6, 2.1), "open": (2.02, -0.42), "closing": (5.6, -0.6)}
LBM_LIMIT_KPA = 2.8  # ADR-0005


def edges(values: np.ndarray, log: bool) -> np.ndarray:
    """Return the borders of the cells around the values of an axis."""
    v = np.log(values) if log else np.asarray(values)
    inner = 0.5 * (v[:-1] + v[1:])
    borders = np.concatenate([[1.5 * v[0] - 0.5 * v[1]], inner, [1.5 * v[-1] - 0.5 * v[-2]]])
    return np.exp(borders) if log else borders


def draw_map(ax, part: dict) -> None:
    (x_name, x), (y_name, y) = ((k, np.array(v)) for k, v in part["axes"].items())
    kinds = np.array([KINDS.index(r["kind"]) for r in part["rows"]]).reshape(len(x), len(y))
    (x_label, x_scale, x_log), (y_label, y_scale, y_log) = LABELS[x_name], LABELS[y_name]
    cmap = ListedColormap([COLORS[k] for k in KINDS])
    norm = BoundaryNorm(np.arange(len(KINDS) + 1) - 0.5, len(KINDS))
    borders = edges(x * x_scale, x_log), edges(y * y_scale, y_log)
    ax.pcolormesh(*borders, kinds.T, cmap=cmap, norm=norm, rasterized=False)
    for axis, log in ((ax.xaxis, x_log), (ax.yaxis, y_log)):
        if log:
            (ax.set_xscale if axis is ax.xaxis else ax.set_yscale)("log")
            axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            low, high = axis.get_view_interval()
            ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200)]
            axis.set_major_locator(
                matplotlib.ticker.FixedLocator([t for t in ticks if low <= t <= high])
            )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.tick_params(length=3)


def legend(fig, **where) -> None:
    patches = [matplotlib.patches.Patch(color=COLORS[k], label=NAMES[k]) for k in KINDS]
    fig.legend(handles=patches, ncols=4, frameon=False, **where)


def save(fig, path: Path) -> None:
    """Write the figure as SVG, the same bytes in every run, and as PNG to look at."""
    fig.savefig(path, metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=110)
    plt.close(fig)


def main_figure(parts: dict, sounds: dict, path: Path, caption: str) -> None:
    configs = [
        ValveConfig(**{**sounds["base"], **sounds["variants"][name], "hold_volume": 1.0})
        for name in MARKED
    ]
    batch = ValveBatch(configs, DT, 64)
    batch.run(0.4)
    batch.every = 4
    signals = batch.run(WATCH_S)
    fig = plt.figure(figsize=(10, 5.4))
    grid = fig.add_gridspec(3, 2, width_ratios=(1.35, 1), hspace=0.5, wspace=0.22)
    grid.update(left=0.07, right=0.98, top=0.83, bottom=0.14)
    ax = fig.add_subplot(grid[:, 0])
    draw_map(ax, parts["tone"])
    ax.axvline(LBM_LIMIT_KPA, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(LBM_LIMIT_KPA + 0.1, 3.85, "highest pressure\nof the LBM so far", va="top", fontsize=8)
    for k, config in enumerate(configs, start=1):
        point = config.pressure_pa * 1e-3, config.closing_pressure_pa * 1e-3
        ax.plot(*point, "o", ms=15, mfc="white", mec=INK, mew=1)
        ax.text(*point, str(k), ha="center", va="center", fontsize=9)
    for kind, (x, y) in PLACES.items():
        text = NAMES[kind].replace(", ", ",\n") if kind == "open" else NAMES[kind]
        ax.text(x, y, text, ha="center", va="center", fontsize=9)
    ax.set_title("What the valve does, by push and squeeze")
    span = round(0.03 / signals["dt"])
    t = np.arange(span) * signals["dt"] * 1e3
    top = signals["flow"].max() * 1e3 * 1.08
    for k, (name, flow) in enumerate(zip(MARKED, signals["flow"])):
        kind = classify(flow)[0]
        if kind != name:
            raise RuntimeError(f"the variant {name} is of the kind {kind}")
        side = fig.add_subplot(grid[k, 1])
        color = MUTED if kind == "leak" else COLORS[kind]
        side.plot(t, flow[:span] * 1e3, color=color, lw=2)
        side.set_ylim(0.0, top)
        side.set_xlim(0.0, 30.0)
        side.set_title(f"{k + 1}  {NAMES[kind]}: {configs[k].pressure_pa * 1e-3:g} kPa")
        side.set_ylabel("Flow (L/s)")
        side.spines[["top", "right"]].set_visible(False)
        side.grid(axis="y", color="#e5e5e5", lw=0.6)
        if k == len(MARKED) - 1:
            side.set_xlabel("Time (ms)")
        else:
            side.tick_params(labelbottom=False)
    legend(fig, loc="upper left", bbox_to_anchor=(0.06, 0.965))
    fig.text(0.07, 0.02, caption, fontsize=7.5, color=MUTED)
    save(fig, path)


def side_figure(parts: dict, path: Path, caption: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.11, hspace=0.38, wspace=0.2)
    for ax, (name, title) in zip(axes.flat, TITLES.items()):
        draw_map(ax, parts[name])
        ax.set_title(title)
    legend(fig, loc="upper left", bbox_to_anchor=(0.06, 0.975))
    fig.text(0.07, 0.02, caption, fontsize=7.5, color=MUTED)
    save(fig, path)


def summarise(parts: dict) -> dict:
    """Count what the predictions of issue #10 speak of; NaN counts as a miss."""
    result = {}
    for name in AXES:
        rows = parts[name]["rows"]
        moving = [r for r in rows if r["kind"] in ("open", "closing")]
        shut = [r for r in moving if r["kind"] == "closing"]
        rate = np.array([r["f0_hz"] for r in moving])
        jitter = np.array([r["jitter"] for r in shut])
        width = len(parts[name]["axes"][list(parts[name]["axes"])[1]])
        letters = "".join(r["kind"][0] if r["kind"] != "closing" else "#" for r in rows)
        result[name] = {
            "axes": parts[name]["axes"],
            "count": {kind: sum(r["kind"] == kind for r in rows) for kind in KINDS},
            "vibrating": len(moving),
            "shutting": len(shut),
            "rate_hz_least_median_most": [float(f(rate)) for f in (np.min, np.median, np.max)],
            "rate_80_to_370_hz": int(((rate >= 80.0) & (rate <= 370.0)).sum()),
            "shutting_with_jitter_below_1_percent": int((jitter < 0.01).sum()),
            "kinds": [letters[k : k + width] for k in range(0, len(letters), width)],
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sounds", type=Path, default=Path("configs/m3a_sounds.yaml"))
    args = parser.parse_args()
    init_taichi_cpu()
    args.output.mkdir(parents=True, exist_ok=True)
    names = (*AXES, "hysteresis", "one_mass")
    parts = {name: json.loads((args.input / f"{name}.json").read_text()) for name in names}
    commits = sorted({part["commit"] for part in parts.values()})
    matplotlib.rcParams.update(STYLE)
    matplotlib.rcParams["svg.hashsalt"] = "fart-lbm-sim"
    caption = (
        f"Two-mass valve on a pocket of gas, commit {', '.join(commits)}. Nothing is random."
        " Mass, damping and breadth are assumed, not measured."
    )
    sounds = yaml.safe_load(args.sounds.read_text())
    main_figure(parts, sounds, args.output / "map.svg", caption)
    side_figure(parts, args.output / "sensitivity.svg", caption)
    summary = {
        "commits": commits,
        "default": dataclasses.asdict(ValveConfig(hold_volume=1.0)),
        "key_of_kinds": {"c": "closed", "l": "leak", "o": "open", "#": "closing"},
        "maps": summarise(parts),
        "hysteresis": parts["hysteresis"]["rows"],
        "one_mass": parts["one_mass"]["rows"],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for name, row in summary["maps"].items():
        print(name, {k: v for k, v in row.items() if k not in ("axes", "kinds")})
    print(f"-> {args.output}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
