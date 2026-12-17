"""Compare the features of real fart recordings with those of our sounds.

Usage: python3 scripts/compare_features.py [--output outputs/likeness/features]

Reads the fart clips of the FSD50K evaluation set (data/fsd50k, see
scripts/fetch_fsd50k.sh), the hand-made list that says which of them the
uploader describes as real (docs/likeness/fsd50k_eval_fart_clips.csv), the
reviewed sounds in sounds/listening/ and the sound of milestone 2 in docs/m2/.
Writes a table of all sound events, a summary and a figure.

How the numbers are read was fixed before they were computed (issue #4): a
value is "inside" if it lies between the 10 % and 90 % points of the real
recordings, and "typical" between the 25 % and 75 % points.
"""

import argparse
import csv
import json
import os
import zipfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import likeness
from audio_metrics import measure, spectral_centroid
from cycle_metrics import measure_cycles

FSD50K = Path("data/fsd50k")
CLIP_LIST = Path("docs/likeness/fsd50k_eval_fart_clips.csv")
LISTENING = Path("sounds/listening")
M2_SOUND = Path("docs/m2/dqdt.wav")
MAX_EVENTS_PER_CLIP = 5  # as in scripts/score_likeness.py
MIN_EVENTS = 30  # with fewer measurable events the reading is called tentative
FEATURES = [
    "duration_s", "f0_hz", "glide_st", "jitter", "shimmer", "pulse_modulation", "crest_factor",
    "periodicity", "pitch_hz", "centroid_hz",
]  # fmt: skip
CYCLE_FEATURES = ("f0_hz", "glide_st", "jitter", "shimmer")
# Settings of the wall motion behind our sounds: (period_jitter, opening_jitter).
# From configs/aperture_trial.yaml, aperture_trial2.yaml, m2_reference.yaml, m2_*.yaml;
# every sound not listed has the defaults of ApertureConfig, (0.03, 0.03).
MOTION = {
    **dict.fromkeys(
        ["irregular", "both", "both_hiss", "both_strong_hiss", "both_hiss_falling",
         "everything_short", "both_hiss_lbm", "lbm_short", "simple_short", "lbm_long",
         "simple_long", "lbm_short_cut4k", "lbm_long_cut4k", "lbm_long_asis", "lbm_long_hiss",
         "lbm_long_hiss2x", "lbm_long_cut5k", "lbm_long_notch", "m2_short"],
        (0.2, 0.3),
    ),
    "rasp": (0.2, 0.4), "falling": (0.08, 0.2), "period_only": (0.2, 0.03),
    "opening_only": (0.03, 0.3), "mild": (0.1, 0.15), "m1_dqdt": None, "m1_mic": None,
}  # fmt: skip
DEFAULT_MOTION = (0.03, 0.03)

# Sets of events: (key, label of the figure, selector, colour). Colours are Okabe-Ito.
SETS = [
    ("real", "FSD50K: real, as the uploader says", lambda e: e["set"] == "real", "#000000"),
    (
        "real_or_unstated",
        "FSD50K: real or not stated",
        lambda e: e["set"] in ("real", "unstated"),
        "#666666",
    ),
    ("not_real", "FSD50K: mouth, toy, processed", lambda e: e["set"] == "not_real", "#56B4E9"),
    ("ours_level2", "ours: fart-like (2)", lambda e: e.get("level") == "2", "#D55E00"),
    ("ours_level1", "ours: in between (1)", lambda e: e.get("level") == "1", "#E69F00"),
    ("ours_level0", "ours: buzzer, noise (0)", lambda e: e.get("level") == "0", "#0072B2"),
    ("ours_m2", "ours: milestone 2, not reviewed", lambda e: e["set"] == "m2", "#CC79A7"),
]


def collect_events() -> list[dict]:
    """Return every sound event with its samples: FSD50K farts and ours."""
    events = []
    with open(CLIP_LIST, newline="") as file:
        clips = list(csv.DictReader(file))
    with zipfile.ZipFile(FSD50K / "eval_audio_joined.zip") as archive:
        for clip in clips:
            x, rate = likeness.read_audio(archive.read(f"FSD50K.eval_audio/{clip['clip']}.wav"))
            # Clips with other labels (voice, laughter) are kept out of every set.
            group = "other_labels" if clip["other_labels"] else clip["category"]
            for a, b in likeness.split_events(x, rate)[:MAX_EVENTS_PER_CLIP]:
                events.append({
                    "set": group, "clip": clip["clip"], "name": "", "category": clip["category"],
                    "license": clip["license"], "start_s": a / rate, "x": x[a:b], "rate": rate,
                })  # fmt: skip

    with open(LISTENING / "labels.csv", newline="") as file:
        labels = list(csv.DictReader(file))
    for name in sorted({row["file"] for row in labels}):
        x, rate = likeness.read_audio(LISTENING / name)
        rows = [row for row in labels if row["file"] == name]
        parts = likeness.split_silence(x, rate)
        if len(parts) != len(rows):
            raise SystemExit(f"{name}: found {len(parts)} sounds, labels.csv lists {len(rows)}")
        for row, (a, b) in zip(rows, parts):
            events.append({
                "set": "ours", "clip": f"{name}#{row['index']}", "name": row["name"],
                "level": row["level"], "start_s": a / rate, "x": x[a:b], "rate": rate,
            })  # fmt: skip

    x, rate = likeness.read_audio(M2_SOUND)
    meta = json.loads((M2_SOUND.parent / "meta.json").read_text())
    events.append({
        "set": "m2", "clip": str(M2_SOUND), "name": meta["name"], "level": "", "start_s": 0.0,
        "x": x, "rate": rate,
    })  # fmt: skip
    for event in events:
        if event["set"] in ("ours", "m2"):
            motion = MOTION.get(event["name"], DEFAULT_MOTION)
            event["period_jitter"], event["opening_jitter"] = motion or ("", "")
    return events


def quantiles(values: list[float]) -> dict | None:
    """Return the number of values and their 10, 25, 50, 75 and 90 % points."""
    values = [v for v in values if not np.isnan(v)]
    if not values:
        return None
    points = np.percentile(values, [10, 25, 50, 75, 90])
    return {"n": len(values), **{f"p{p}": float(v) for p, v in zip([10, 25, 50, 75, 90], points)}}


def reading(value: float, reference: dict | None) -> str:
    """Say where a value lies in the distribution of the real recordings."""
    if reference is None or np.isnan(value):
        return "not measured"
    if reference["p25"] <= value <= reference["p75"]:
        return "typical"
    if reference["p10"] <= value <= reference["p90"]:
        return "inside"
    return "below" if value < reference["p10"] else "above"


def summarise(events: list[dict]) -> dict:
    """Return the distributions of every set and the reading of each of our sounds."""
    sets = {}
    for key, _, select, _ in SETS:
        chosen = [e for e in events if select(e)]
        sets[key] = {
            "events": len(chosen),
            "clips": len({e["clip"] for e in chosen}),
            "pulsed": int(sum(e["pulsed"] for e in chosen)),
            "features": {f: quantiles([e[f] for e in chosen]) for f in FEATURES},
        }
    ours = {}
    for event in events:
        if event["set"] not in ("ours", "m2"):
            continue
        ours[event["clip"]] = {
            "name": event["name"],
            "level": event["level"],
            "period_jitter": event["period_jitter"],
            "opening_jitter": event["opening_jitter"],
            "pulsed": event["pulsed"],
            **{
                f: {
                    "value": None if np.isnan(event[f]) else event[f],
                    "against_real": reading(event[f], sets["real"]["features"][f]),
                    "against_real_or_unstated": reading(
                        event[f], sets["real_or_unstated"]["features"][f]
                    ),
                }
                for f in FEATURES
            },
        }
    measurable = sets["real"]["pulsed"]
    return {
        "tentative": measurable < MIN_EVENTS,
        "note": f"{measurable} real events have cycles that can be measured; "
        f"below {MIN_EVENTS} the readings are tentative",
        "sets": sets,
        "ours": ours,
    }


def plot(events: list[dict], summary: dict, path: Path, title: str) -> None:
    """Draw six features of every event, by set, over the range of the real recordings."""
    matplotlib.rcParams["svg.hashsalt"] = "fart-lbm-sim"
    rng = np.random.default_rng(1)  # vertical jitter only
    panels = [  # (feature, label, ticks of a logarithmic axis or None for a linear one)
        ("duration_s", "duration (s)", [0.05, 0.1, 0.2, 0.5, 1, 2, 5]),
        ("f0_hz", "cycle rate (Hz)", [30, 50, 100, 200, 500]),
        ("glide_st", "glide over the event (semitones)", None),
        ("jitter", "jitter: change of the period, cycle to cycle", [0.001, 0.01, 0.03, 0.1, 0.3]),
        ("shimmer", "shimmer: change of the size, cycle to cycle", [0.02, 0.05, 0.1, 0.2, 0.5]),
        ("centroid_hz", "spectral centroid (Hz)", [10, 100, 1000, 10000]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharey=True)
    for ax, (key, label, ticks) in zip(axes.flat, panels):
        reference = summary["sets"]["real"]["features"][key]
        if reference:
            ax.axvspan(reference["p10"], reference["p90"], color="#000000", alpha=0.08, lw=0)
            ax.axvspan(reference["p25"], reference["p75"], color="#000000", alpha=0.10, lw=0)
        for k, (_, _, select, colour) in enumerate(SETS):
            values = np.array([e[key] for e in events if select(e)], float)
            values = values[~np.isnan(values)]
            y = -k + rng.uniform(-0.25, 0.25, len(values))
            ax.scatter(values, y, s=12, color=colour, alpha=0.6, linewidths=0)
            if len(values):
                ax.plot([np.median(values)] * 2, [-k - 0.35, -k + 0.35], color=colour, lw=2)
        if ticks:
            ax.set_xscale("log")
            ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.minorticks_off()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.3)
    labels = [
        f"{label}\n{summary['sets'][key]['pulsed']} of {summary['sets'][key]['events']} events with cycles"
        for key, label, _, _ in SETS
    ]
    for row in axes:
        row[0].set_yticks([-k for k in range(len(SETS))], labels, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.text(
        0.01, 0.01,
        "Real recordings: FSD50K eval (Fonseca et al. 2022, CC BY 4.0; clips under their own licences), "
        "sorted by the uploader's words, not by ear.\n"
        "Grey bands: 10-90 % and 25-75 % of the real recordings. Bars: medians. Rate, glide, jitter "
        "and shimmer exist only for events whose cycles could be located.",
        fontsize=7,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/likeness/features"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    events = collect_events()
    for event in events:
        x, rate = event.pop("x"), event.pop("rate")
        event.update({
            "duration_s": len(x) / rate, "centroid_hz": spectral_centroid(x, rate),
            **measure(x, rate), **measure_cycles(x, rate),
        })  # fmt: skip

    columns = [
        "set", "clip", "name", "level", "period_jitter", "opening_jitter", "start_s", *FEATURES,
        "pulsed", "cycles", "cycle_match", "category", "license",
    ]  # fmt: skip
    with open(args.output / "events.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)

    commit = os.environ.get("GIT_COMMIT") or "unknown"
    summary = {"commit": commit, "clip_list": str(CLIP_LIST), **summarise(events)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(
        events, summary, args.output / "features.svg",
        f"Features of real fart recordings and of our sounds, commit {commit}",
    )  # fmt: skip

    print(summary["note"])
    for key in CYCLE_FEATURES:
        q = summary["sets"]["real"]["features"][key]
        if q:
            print(
                f"real {key}: n {q['n']}, 10-90 % {q['p10']:.3g} to {q['p90']:.3g}, median {q['p50']:.3g}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
