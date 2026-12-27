"""Compare the features of real fart recordings with those of our sounds.

Usage: python3 scripts/compare_features.py [--splits eval dev]
           [--output outputs/likeness/features]

Reads the fart clips of FSD50K (data/fsd50k, see scripts/fetch_fsd50k.sh; the
development set needs "./scripts/fetch_fsd50k.sh dev"), the hand-made lists
that say which of them the uploader describes as real
(docs/likeness/fsd50k_eval_fart_clips.csv and fsd50k_dev_fart_clips.csv), the
reviewed sounds in sounds/listening/ and the sound of milestone 2 in docs/m2/.
Writes a table of all sound events, a summary and a figure.

How the numbers are read was fixed before they were computed (issue #4): a
value is "inside" if it lies between the 10 % and 90 % points of the real
recordings, and "typical" between the 25 % and 75 % points. A few uploaders
have many clips, so in these points every uploader weighs the same; the plain
points over all events are kept next to them.
"""

import argparse
import csv
import json
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import likeness
from audio_metrics import measure, spectral_centroid
from cycle_metrics import measure_cycles

FSD50K = Path("data/fsd50k")
CLIP_LISTS = {
    "eval": Path("docs/likeness/fsd50k_eval_fart_clips.csv"),
    "dev": Path("docs/likeness/fsd50k_dev_fart_clips.csv"),
}
LISTENING = Path("sounds/listening")
M2_SOUND = Path("docs/m2/dqdt.wav")
MAX_EVENTS_PER_CLIP = 5  # as in scripts/score_likeness.py
# With fewer measurable events, or fewer uploaders behind them, the reading is tentative.
MIN_EVENTS = 30
MIN_UPLOADERS = 20
POINTS = (10, 25, 50, 75, 90)
BOOTSTRAP = 2000  # resamples of the uploaders for the range of the 10 % and 90 % points
FEATURES = [
    "duration_s", "f0_hz", "glide_st", "rate_range", "jitter", "jitter_median", "jump_share",
    "shimmer", "pulse_modulation", "crest_factor", "periodicity", "pitch_hz", "centroid_hz",
]  # fmt: skip
CYCLE_FEATURES = (
    "f0_hz", "glide_st", "rate_range", "jitter", "jitter_median", "jump_share", "shimmer",
)  # fmt: skip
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
IRREGULAR_MOTION = (0.2, 0.3)

# Sets of our events: (key, label of the figure, selector, colour). Colours are Okabe-Ito.
OUR_SETS = [
    ("ours_level2", "ours: fart-like (2)", lambda e: e.get("level") == "2", "#D55E00"),
    ("ours_level1", "ours: in between (1)", lambda e: e.get("level") == "1", "#E69F00"),
    ("ours_level0", "ours: buzzer, noise (0)", lambda e: e.get("level") == "0", "#0072B2"),
    ("ours_m2", "ours: milestone 2, not reviewed", lambda e: e["set"] == "m2", "#CC79A7"),
]


def event_sets(splits: list[str]) -> list[tuple]:
    """Return the sets of events: those of FSD50K, whole and by part, then ours."""

    def chosen(categories, split=None):
        return lambda e: e["set"] in categories and split in (None, e.get("split"))

    sets = []
    for key, label, categories, colour in (
        ("real", "FSD50K: real, as the uploader says", ("real",), "#000000"),
        ("real_or_unstated", "FSD50K: real or not stated", ("real", "unstated"), "#666666"),
        ("not_real", "FSD50K: mouth, toy, processed", ("not_real",), "#56B4E9"),
    ):
        sets.append((key, label, chosen(categories), colour))
        if len(splits) > 1 and key != "not_real":
            sets += [
                (f"{key}_{split}", f"{label} ({split})", chosen(categories, split), colour)
                for split in splits
            ]
    return sets + OUR_SETS


def collect_events(splits: list[str]) -> Iterator[dict]:
    """Yield every sound event with its samples: FSD50K farts and ours."""
    for split in splits:
        with open(CLIP_LISTS[split], newline="") as file:
            clips = list(csv.DictReader(file))
        path = FSD50K / f"{split}_audio_joined.zip"
        if not path.exists():
            raise SystemExit(
                f"{path} is missing; fetch it with scripts/fetch_fsd50k.sh"
                f"{' dev' if split == 'dev' else ''} or leave {split} out of --splits"
            )
        with zipfile.ZipFile(path) as archive:
            for clip in clips:
                data = archive.read(f"FSD50K.{split}_audio/{clip['clip']}.wav")
                x, rate = likeness.read_audio(data)
                # Clips with other labels, or whose text names another sound (voice,
                # laughter, toilet), are kept out of every set.
                group = "other_labels" if clip["other_labels"] else clip["category"]
                for a, b in likeness.split_events(x, rate)[:MAX_EVENTS_PER_CLIP]:
                    yield {
                        "set": group, "split": split, "clip": clip["clip"], "name": "",
                        "category": clip["category"], "license": clip["license"],
                        "uploader": clip["uploader"], "start_s": a / rate, "x": x[a:b],
                        "rate": rate,
                    }  # fmt: skip

    def motion(name: str) -> dict:
        period, opening = MOTION.get(name, DEFAULT_MOTION) or ("", "")
        return {"period_jitter": period, "opening_jitter": opening}

    with open(LISTENING / "labels.csv", newline="") as file:
        labels = list(csv.DictReader(file))
    for name in sorted({row["file"] for row in labels}):
        x, rate = likeness.read_audio(LISTENING / name)
        rows = [row for row in labels if row["file"] == name]
        parts = likeness.split_silence(x, rate)
        if len(parts) != len(rows):
            raise SystemExit(f"{name}: found {len(parts)} sounds, labels.csv lists {len(rows)}")
        for row, (a, b) in zip(rows, parts):
            yield {
                "set": "ours", "clip": f"{name}#{row['index']}", "name": row["name"],
                "level": row["level"], "start_s": a / rate, "x": x[a:b], "rate": rate,
                **motion(row["name"]),
            }  # fmt: skip

    x, rate = likeness.read_audio(M2_SOUND)
    meta = json.loads((M2_SOUND.parent / "meta.json").read_text())
    yield {
        "set": "m2", "clip": str(M2_SOUND), "name": meta["name"], "level": "", "start_s": 0.0,
        "x": x, "rate": rate, **motion(meta["name"]),
    }  # fmt: skip


def weighted_points(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the 10, 25, 50, 75 and 90 % points of weighted values.

    Each of the sorted values sits at the middle of its own share of the total
    weight, and the points are read off by linear interpolation, the lowest and
    the highest value standing for everything beyond them. So an uploader with
    a hundred events takes up as much room as one with a single event. With
    equal weights this is np.percentile(..., method="hazen").
    """
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    position = (np.cumsum(weights) - weights / 2) / weights.sum()
    return np.interp(np.array(POINTS) / 100, position, values)


def resampled_ranges(groups: list[np.ndarray]) -> dict:
    """Return the 5-95 % range of the 10 % and 90 % points when the uploaders are redrawn.

    Args:
        groups: The values of each uploader.

    Returns:
        "p10_range" and "p90_range", each a [low, high] pair.
    """
    rng = np.random.default_rng(0)
    weights = [np.full(len(group), 1 / len(group)) for group in groups]
    points = np.empty((BOOTSTRAP, len(POINTS)))
    for k, draw in enumerate(rng.integers(len(groups), size=(BOOTSTRAP, len(groups)))):
        points[k] = weighted_points(
            np.concatenate([groups[i] for i in draw]), np.concatenate([weights[i] for i in draw])
        )
    return {
        f"p{p}_range": [float(v) for v in np.percentile(points[:, POINTS.index(p)], [5, 95])]
        for p in (10, 90)
    }


def quantiles(values: list[float], uploaders: list[str] | None = None) -> dict | None:
    """Return the number of values and their 10, 25, 50, 75 and 90 % points.

    Args:
        values: One value per event; events without a value (NaN) are left out.
        uploaders: Who uploaded each event. If given, every uploader weighs the
            same in the points, however many events they have; the plain points
            go to "unweighted" and the ranges of the 10 % and 90 % points under
            redrawing the uploaders to "p10_range" and "p90_range".

    Returns:
        The points, or None if no event has a value.
    """
    values = np.asarray(values, float)
    keep = ~np.isnan(values)
    values = values[keep]
    if not len(values):
        return None
    plain = {f"p{p}": float(v) for p, v in zip(POINTS, np.percentile(values, POINTS))}
    if uploaders is None:
        return {"n": len(values), **plain}
    names, index, counts = np.unique(
        np.asarray(uploaders)[keep], return_inverse=True, return_counts=True
    )
    points = weighted_points(values, 1 / counts[index])
    return {
        "n": len(values),
        "uploaders": len(names),
        **{f"p{p}": float(v) for p, v in zip(POINTS, points)},
        **resampled_ranges([values[index == k] for k in range(len(names))]),
        "unweighted": plain,
    }


def reading(value: float, reference: dict | None) -> str:
    """Say where a value lies in the distribution of the real recordings."""
    if reference is None or np.isnan(value):
        return "not measured"
    if reference["p25"] <= value <= reference["p75"]:
        return "typical"
    if reference["p10"] <= value <= reference["p90"]:
        return "inside"
    return "below" if value < reference["p10"] else "above"


def check_predictions(events: list[dict], sets: dict) -> dict:
    """Count how our sounds fall against each set of real recordings.

    The three predictions were written down before the development set was
    measured: the jitter of our irregular sounds (period +-20 %, opening +-30 %)
    lies between the 10 % and 90 % points, the shimmer of most of them above the
    90 % point, and most of our regular sounds (+-3 %) below the 10 % points of
    both jitter and shimmer.
    """
    ours = [e for e in events if e["set"] in ("ours", "m2")]
    irregular = [e for e in ours if (e["period_jitter"], e["opening_jitter"]) == IRREGULAR_MOTION]
    regular = [e for e in ours if (e["period_jitter"], e["opening_jitter"]) == DEFAULT_MOTION]
    out = {}
    for key in ("real_dev", "real_eval", "real"):
        features = sets.get(key, {}).get("features", {})
        if not features.get("jitter"):
            continue
        for weighting in ("by_uploader", "unweighted"):
            jitter, shimmer = features["jitter"], features["shimmer"]
            if weighting == "unweighted":
                jitter, shimmer = jitter["unweighted"], shimmer["unweighted"]
            measured = sum(e["pulsed"] for e in irregular)
            inside = sum(jitter["p10"] <= e["jitter"] <= jitter["p90"] for e in irregular)
            above = sum(e["shimmer"] > shimmer["p90"] for e in irregular)
            below = sum(
                e["jitter"] < jitter["p10"] and e["shimmer"] < shimmer["p10"] for e in regular
            )
            out[f"{key}_{weighting}"] = {
                "1_jitter_inside": {
                    "count": inside, "measured": measured, "of": len(irregular),
                    "holds": bool(measured and inside == measured),
                },
                "2_shimmer_above": {
                    "count": above, "of": len(irregular), "holds": above > len(irregular) / 2,
                },
                "3_regular_below_both": {
                    "count": below, "of": len(regular), "holds": below > len(regular) / 2,
                },
            }  # fmt: skip
    return out


def screen(events: list[dict], reference: dict) -> dict:
    """Sort our sounds by the rule that drops buzzers.

    A sound is dropped if both its jitter and its shimmer lie below the 10 %
    points of the real recordings. A sound with only one of them below is kept,
    and so is one whose cycles cannot be measured; they are listed apart. The
    10 % points are rough, so the sounds that would be dropped at the low and
    at the high end of their ranges are listed too.
    """
    jitter, shimmer = reference["jitter"], reference["shimmer"]
    ours = [e for e in events if e["set"] in ("ours", "m2")]

    def entry(event: dict) -> dict:
        return {"clip": event["clip"], "name": event["name"], "level": event["level"]}

    def below(event: dict, jitter_limit: float, shimmer_limit: float) -> int:
        return int(event["jitter"] < jitter_limit) + int(event["shimmer"] < shimmer_limit)

    groups = {"dropped": [], "one_below": [], "kept": [], "not_measured": []}
    for event in ours:
        low = below(event, jitter["p10"], shimmer["p10"])
        group = ("kept", "one_below", "dropped")[low] if event["pulsed"] else "not_measured"
        groups[group].append(entry(event))
    ends = {
        f"dropped_at_{name}_end": [
            entry(e)
            for e in ours
            if e["pulsed"] and below(e, jitter["p10_range"][k], shimmer["p10_range"][k]) == 2
        ]
        for k, name in enumerate(("low", "high"))
    }
    return {
        "jitter_below": jitter["p10"], "jitter_below_range": jitter["p10_range"],
        "shimmer_below": shimmer["p10"], "shimmer_below_range": shimmer["p10_range"],
        **groups, **ends,
    }  # fmt: skip


def summarise(events: list[dict], event_sets: list[tuple]) -> dict:
    """Return the distributions of every set and the reading of each of our sounds."""
    sets = {}
    for key, _, select, _ in event_sets:
        chosen = [e for e in events if select(e)]
        ours = key.startswith("ours")
        uploaders = None if ours else [e["uploader"] for e in chosen]
        sets[key] = {
            "events": len(chosen),
            "clips": len({e["clip"] for e in chosen}),
            "pulsed": int(sum(e["pulsed"] for e in chosen)),
        }
        if not ours:
            sets[key]["uploaders"] = len(set(uploaders))
            sets[key]["pulsed_uploaders"] = len({e["uploader"] for e in chosen if e["pulsed"]})
        sets[key]["features"] = {f: quantiles([e[f] for e in chosen], uploaders) for f in FEATURES}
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
    measurable, uploaders = sets["real"]["pulsed"], sets["real"]["pulsed_uploaders"]
    return {
        "tentative": measurable < MIN_EVENTS or uploaders < MIN_UPLOADERS,
        "note": f"{measurable} real events of {uploaders} uploaders have cycles that can be "
        f"measured; below {MIN_EVENTS} events or {MIN_UPLOADERS} uploaders the readings are "
        "tentative",
        "predictions": check_predictions(events, sets),
        "screen": screen(events, sets["real"]["features"]),
        "sets": sets,
        "ours": ours,
    }


def plot(events: list[dict], rows: list[tuple], summary: dict, path: Path, title: str) -> None:
    """Draw nine features of every event, by set, over the range of the real recordings.

    Args:
        events: The measured events.
        rows: The sets to draw, from the top: (key, label, selector, colour).
        summary: The result of summarise().
        path: Where the figure goes.
        title: The line above the panels.
    """
    matplotlib.rcParams["svg.hashsalt"] = "fart-lbm-sim"
    rng = np.random.default_rng(1)  # vertical jitter only
    panels = [  # (feature, label, ticks of a logarithmic axis or None for a linear one)
        ("duration_s", "duration (s)", [0.05, 0.1, 0.2, 0.5, 1, 2, 5]),
        ("f0_hz", "cycle rate (Hz)", [30, 50, 100, 200, 500, 1000]),
        ("centroid_hz", "spectral centroid (Hz)", [10, 100, 1000, 10000]),
        ("jitter", "jitter: mean change of the period", [0.001, 0.01, 0.03, 0.1, 0.3]),
        ("jitter_median", "median change of the period", [0.001, 0.01, 0.03, 0.1, 0.3]),
        ("jump_share", "share of jumps by more than half a cycle", None),
        ("shimmer", "shimmer: mean change of the size", [0.02, 0.05, 0.1, 0.2, 0.5]),
        ("glide_st", "glide over the event (semitones)", None),
        ("rate_range", "range of the rate (highest / lowest)", [1, 1.5, 2, 3, 5]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(14, 3.0 + 1.1 * len(rows)), sharey=True)
    for ax, (key, label, ticks) in zip(axes.flat, panels):
        reference = summary["sets"]["real"]["features"][key]
        if reference:
            ax.axvspan(reference["p10"], reference["p90"], color="#000000", alpha=0.08, lw=0)
            ax.axvspan(reference["p25"], reference["p75"], color="#000000", alpha=0.10, lw=0)
        for k, (name, _, select, colour) in enumerate(rows):
            values = np.array([e[key] for e in events if select(e)], float)
            values = values[~np.isnan(values)]
            y = -k + rng.uniform(-0.25, 0.25, len(values))
            ax.scatter(values, y, s=12, color=colour, alpha=0.6, linewidths=0)
            if len(values):
                median = summary["sets"][name]["features"][key]["p50"]
                ax.plot([median] * 2, [-k - 0.35, -k + 0.35], color=colour, lw=2)
        if ticks:
            ax.set_xscale("log")
            ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.minorticks_off()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.3)
    labels = []
    for key, label, _, _ in rows:
        counts = summary["sets"][key]
        labels.append(f"{label}\ncycles in {counts['pulsed']} of {counts['events']} events")
        if "uploaders" in counts:
            labels[-1] += f", {counts['pulsed_uploaders']} of {counts['uploaders']} uploaders"
    for row in axes:
        row[0].set_yticks([-k for k in range(len(rows))], labels, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.text(
        0.01, 0.01,
        "Real recordings: FSD50K (Fonseca et al. 2022, CC BY 4.0; clips under their own licences), "
        "sorted by the uploader's words, not by ear.\n"
        "Grey bands: 10-90 % and 25-75 % of all real recordings, every uploader weighing the same. "
        "Bars: medians, with the same weights.\n"
        "Rate, glide, jumps and changes from cycle to cycle exist only for events whose cycles "
        "could be located, the range of the rate only for those with 18 cycles or more.",
        fontsize=7,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/likeness/features"))
    parser.add_argument(
        "--splits", nargs="+", choices=list(CLIP_LISTS), default=list(CLIP_LISTS),
        help="parts of FSD50K to read (default: both)",
    )  # fmt: skip
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = [split for split in CLIP_LISTS if split in args.splits]

    events = []
    for event in collect_events(splits):  # one at a time: the samples are not kept
        x, rate = event.pop("x"), event.pop("rate")
        event.update({
            "duration_s": len(x) / rate, "centroid_hz": spectral_centroid(x, rate),
            **measure(x, rate), **measure_cycles(x, rate),
        })  # fmt: skip
        events.append(event)

    columns = [
        "set", "split", "clip", "name", "level", "period_jitter", "opening_jitter", "start_s",
        *FEATURES, "pulsed", "cycles", "cycle_match", "category", "license", "uploader",
    ]  # fmt: skip
    with open(args.output / "events.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)

    commit = os.environ.get("GIT_COMMIT") or "unknown"
    sets = event_sets(splits)
    summary = {
        "commit": commit,
        "clip_lists": [str(CLIP_LISTS[split]) for split in splits],
        **summarise(events, sets),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # In the figure the real recordings are drawn by part, the other sets whole.
    hidden = set()
    if len(splits) > 1:
        hidden = {"real", *(f"real_or_unstated_{split}" for split in splits)}
    plot(
        events, [row for row in sets if row[0] not in hidden], summary,
        args.output / "features.svg",
        f"Features of real fart recordings and of our sounds, commit {commit}",
    )  # fmt: skip

    print(summary["note"])
    for name in ("real", *(f"real_{split}" for split in splits if len(splits) > 1)):
        for key in CYCLE_FEATURES:
            q = summary["sets"][name]["features"][key]
            if q:
                plain = q["unweighted"]
                print(
                    f"{name} {key}: n {q['n']} of {q['uploaders']} uploaders, 10-90 % "
                    f"{q['p10']:.3g} to {q['p90']:.3g}, median {q['p50']:.3g} "
                    f"(unweighted {plain['p10']:.3g} to {plain['p90']:.3g}, {plain['p50']:.3g})"
                )
    for name, counts in summary["predictions"].items():
        print(name, {key: (c["count"], c["of"], c["holds"]) for key, c in counts.items()})
    rule = summary["screen"]
    print(
        f"screen: jitter below {rule['jitter_below']:.3g} and shimmer below "
        f"{rule['shimmer_below']:.3g}: dropped {len(rule['dropped'])}, one below "
        f"{len(rule['one_below'])}, kept {len(rule['kept'])}, not measured "
        f"{len(rule['not_measured'])}; dropped at the ends of the ranges "
        f"{len(rule['dropped_at_low_end'])} to {len(rule['dropped_at_high_end'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
