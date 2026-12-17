"""Score the listening-test sounds and public recordings with an AudioSet classifier.

Usage: python3 scripts/score_likeness.py [--window 2.0] [--pad noise]

Reads the reviewed sounds in sounds/listening/ and clips of the FSD50K
evaluation set (data/fsd50k, see scripts/fetch_fsd50k.sh), and writes a table of
all sound events, a summary and a figure to outputs/likeness/<window>s_<pad>/.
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
from audio_metrics import measure

FSD50K = Path("data/fsd50k")
LISTENING = Path("sounds/listening")
GROUPS = {  # FSD50K label -> name of the control group
    "Fart": "fart",
    "Burping_and_eructation": "burp",
    "Buzz": "buzz",
}
OTHER_CLIPS = 300  # random clips of any other class
MAX_EVENTS_PER_CLIP = 5
FEATURES = [
    "duration_s", "pulse_modulation", "periodicity", "pitch_hz", "crest_factor", "centroid_hz",
]  # fmt: skip
# Words in the uploader's text that suggest the sound is not a real fart.
IMITATION_WORDS = (
    "mouth", "hand", "armpit", "cushion", "whoopee", "whoopie", "balloon", "synth",
    "fake", "imitat", "raspberr", "lips", "toy", "putty", "slime", "simulat",
)  # fmt: skip


def spectral_centroid(x: np.ndarray, rate: int) -> float:
    """Return the power-weighted mean frequency in Hz."""
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return float((np.fft.rfftfreq(len(x), 1 / rate) * power).sum() / (power.sum() + 1e-30))


def fsd50k_clips(rng: np.random.Generator) -> list[dict]:
    """Choose the clips of the control groups from the evaluation set."""
    with open(FSD50K / "FSD50K.ground_truth/eval.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    info = json.loads((FSD50K / "FSD50K.metadata/eval_clips_info_FSD50K.json").read_text())
    ratings = json.loads((FSD50K / "FSD50K.metadata/pp_pnp_ratings_FSD50K.json").read_text())
    clips, rest = [], []
    for row in rows:
        labels = row["labels"].split(",")
        group = next((name for label, name in GROUPS.items() if label in labels), None)
        if group is None:
            rest.append(row)
            continue
        meta = info[row["fname"]]
        text = " ".join([meta["title"], meta["description"], *meta["tags"]]).lower()
        clips.append({
            "group": group,
            "clip": row["fname"],
            "labels": row["labels"],
            "license": meta["license"],
            # 1.0 = "present and predominant" for every rater of the Fart label
            "all_pp": int(all(v == 1.0 for v in ratings[row["fname"]].get(likeness.FART_MID, [0]))),
            "imitation_word": int(any(word in text for word in IMITATION_WORDS)),
        })  # fmt: skip
    for k in rng.choice(len(rest), OTHER_CLIPS, replace=False):
        meta = info[rest[k]["fname"]]
        clips.append({
            "group": "other", "clip": rest[k]["fname"], "labels": rest[k]["labels"],
            "license": meta["license"], "all_pp": 0, "imitation_word": 0,
        })  # fmt: skip
    return clips


def collect_events(rng: np.random.Generator) -> list[dict]:
    """Return every sound event with its samples: ours, FSD50K and synthetic noise."""
    events = []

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
                "group": "ours", "clip": f"{name}#{row['index']}", "name": row["name"],
                "level": row["level"], "ambiguous": row["ambiguous"], "start_s": a / rate,
                "x": x[a:b], "rate": rate,
            })  # fmt: skip

    with zipfile.ZipFile(FSD50K / "eval_audio_joined.zip") as archive:
        for clip in fsd50k_clips(rng):
            x, rate = likeness.read_audio(archive.read(f"FSD50K.eval_audio/{clip['clip']}.wav"))
            for a, b in likeness.split_events(x, rate)[:MAX_EVENTS_PER_CLIP]:
                events.append({**clip, "name": "", "start_s": a / rate, "x": x[a:b], "rate": rate})

    # Noise bursts as long as our sounds: what does the classifier make of plain noise?
    rate = 48000
    for k in range(20):
        n = int(rng.uniform(0.35, 0.8) * rate)
        white = rng.standard_normal(n)
        spectrum = np.fft.rfft(white) / np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / rate), 20.0))
        x = white if k % 2 == 0 else np.fft.irfft(spectrum, n)
        fade = np.minimum(1.0, np.arange(n) / (0.005 * rate))
        events.append({
            "group": "noise", "clip": f"noise{k}", "name": "white" if k % 2 == 0 else "pink",
            "start_s": 0.0, "x": x * fade * fade[::-1], "rate": rate,
        })  # fmt: skip
    return events


def summarise(events: list[dict], key: str) -> dict:
    """Return the quantiles per group and the separations that matter."""

    def values(select):  # NaN (e.g. no pitch found) is left out
        return [e[key] for e in events if select(e) and not np.isnan(e[key])]

    def quantiles(v):
        if not v:
            return None
        q = np.percentile(v, [10, 25, 50, 75, 90])
        return {"n": len(v), **{f"p{p}": float(x) for p, x in zip([10, 25, 50, 75, 90], q)}}

    groups = {
        g: quantiles(values(lambda e, g=g: e["group"] == g))
        for g in ["fart", "burp", "buzz", "other", "noise"]
    }
    for level in ["0", "1", "2", ""]:
        groups[f"ours_level{level or '_none'}"] = quantiles(
            values(lambda e, level=level: e["group"] == "ours" and e.get("level") == level)
        )
    fart = values(lambda e: e["group"] == "fart")
    return {
        "groups": groups,
        "auc": {
            # Does the measure work on real recordings at all?
            "fart_vs_other": likeness.auc(fart, values(lambda e: e["group"] == "other")),
            "fart_vs_burp": likeness.auc(fart, values(lambda e: e["group"] == "burp")),
            "fart_vs_buzz": likeness.auc(fart, values(lambda e: e["group"] == "buzz")),
            "fart_vs_noise": likeness.auc(fart, values(lambda e: e["group"] == "noise")),
            # Does it agree with the listening reviews? (criterion: >= 0.8)
            "ours_level2_vs_level0": likeness.auc(
                values(lambda e: e.get("level") == "2"), values(lambda e: e.get("level") == "0")
            ),
            "ours_level2_vs_level0_unambiguous": likeness.auc(
                values(lambda e: e.get("level") == "2" and e.get("ambiguous") == "0"),
                values(lambda e: e.get("level") == "0" and e.get("ambiguous") == "0"),
            ),
            # Are our sounds told apart from real recordings?
            "fart_vs_ours_level2": likeness.auc(fart, values(lambda e: e.get("level") == "2")),
        },
    }


# Rows of the figure: (label, selector). Colours are Okabe-Ito, safe for colour blindness.
ROWS = [
    ("FSD50K: fart", lambda e: e["group"] == "fart", "#000000"),
    (
        "FSD50K: fart, no imitation words",
        lambda e: e["group"] == "fart" and e["imitation_word"] == 0,
        "#000000",
    ),
    ("FSD50K: burp", lambda e: e["group"] == "burp", "#56B4E9"),
    ("FSD50K: buzz", lambda e: e["group"] == "buzz", "#56B4E9"),
    ("FSD50K: other classes", lambda e: e["group"] == "other", "#56B4E9"),
    ("white and pink noise", lambda e: e["group"] == "noise", "#56B4E9"),
    ("ours: fart-like (2)", lambda e: e.get("level") == "2", "#D55E00"),
    ("ours: in between (1)", lambda e: e.get("level") == "1", "#E69F00"),
    ("ours: buzzer, noise (0)", lambda e: e.get("level") == "0", "#0072B2"),
    ("ours: no review", lambda e: e["group"] == "ours" and e.get("level") == "", "#999999"),
]


SCORE_FLOOR = 1e-5


def plot(events: list[dict], path: Path, title: str) -> None:
    """Draw the fart score and the neighbour share of every event, by group."""
    matplotlib.rcParams["svg.hashsalt"] = "fart-lbm-sim"
    rng = np.random.default_rng(1)  # vertical jitter only
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for k, (label, select, colour) in enumerate(ROWS):
        chosen = [e for e in events if select(e)]
        y = -k + rng.uniform(-0.25, 0.25, len(chosen))
        for ax, key in zip(axes, ["fart_score", "fart_neighbours"]):
            v = np.array([e[key] for e in chosen])
            if key == "fart_score":
                v = np.maximum(v, SCORE_FLOOR)  # drawn at the left edge
            ax.scatter(v, y, s=10, color=colour, alpha=0.6, linewidths=0)
            if len(v):
                ax.plot([np.median(v)] * 2, [-k - 0.35, -k + 0.35], color=colour, lw=2)
    axes[0].set_xscale("log")
    axes[0].set_xlim(SCORE_FLOOR * 0.8, 1)
    axes[0].set_xlabel('classifier output of "Fart" (log)')
    axes[1].set_xlim(-0.03, 1.03)
    axes[1].set_xlabel("farts among the 10 nearest real recordings")
    axes[0].set_yticks([-k for k in range(len(ROWS))], [row[0] for row in ROWS])
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(title, fontsize=10)
    fig.text(
        0.01, 0.01,
        "Real recordings: FSD50K eval (Fonseca et al. 2022, CC BY 4.0; clips under their own licences). "
        f"Classifier: PANNs CNN14 (Kong et al. 2020). Outputs below {SCORE_FLOOR:g} are drawn at {SCORE_FLOOR:g}. "
        "Bars: medians.",
        fontsize=7,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--window", type=float, default=2.0, help="seconds; shorter events are padded"
    )
    parser.add_argument("--pad", choices=["zeros", "noise"], default="noise")
    parser.add_argument("--output", type=Path, help="default: outputs/likeness/<window>s_<pad>")
    args = parser.parse_args()
    out = args.output or Path("outputs/likeness") / f"{args.window:g}s_{args.pad}"
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    events = collect_events(rng)
    classifier = likeness.Classifier(Path("data/panns"))
    embeddings = []
    for event in events:
        x, rate = event.pop("x"), event.pop("rate")
        outputs, embedding = classifier(likeness.frame(x, rate, args.window, args.pad, rng))
        order = np.argsort(-outputs)
        embeddings.append(embedding)
        event.update({
            "duration_s": len(x) / rate,
            "fart_score": float(outputs[classifier.fart]),
            "fart_rank": int(np.flatnonzero(order == classifier.fart)[0]) + 1,
            "top3": "; ".join(f"{classifier.names[k]} {outputs[k]:.2f}" for k in order[:3]),
            "centroid_hz": spectral_centroid(x, rate),
            **measure(x, rate),
        })  # fmt: skip
    embeddings = np.array(embeddings)

    # Share of real farts among the 10 nearest real recordings.
    real = np.array([e["group"] in ("fart", "burp", "buzz", "other") for e in events])
    is_fart = np.array([e["group"] == "fart" for e in events])
    shares = likeness.neighbour_share(
        embeddings, [e["clip"] for e in events], embeddings[real],
        [e["clip"] for e, r in zip(events, real) if r], is_fart[real],
    )  # fmt: skip
    for event, share in zip(events, shares):
        event["fart_neighbours"] = float(share)

    columns = [
        "group", "clip", "name", "level", "ambiguous", "start_s", "duration_s", "fart_score",
        "fart_rank", "fart_neighbours", "top3", "pulse_modulation", "periodicity", "pitch_hz",
        "crest_factor", "centroid_hz", "labels", "license", "all_pp", "imitation_word",
    ]  # fmt: skip
    with open(out / "events.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)
    np.save(out / "embeddings.npy", embeddings.astype(np.float32))

    summary = {
        "commit": os.environ.get("GIT_COMMIT") or "unknown",
        "window_s": args.window,
        "pad": args.pad,
        "classifier": "PANNs CNN14 (Cnn14_mAP=0.431.pth), class Fart",
        "reference_events": {"fart": int(is_fart.sum()), "all_real": int(real.sum())},
        "fart_score": summarise(events, "fart_score"),
        "fart_neighbours": summarise(events, "fart_neighbours"),
        # Simple features; an AUC below 0.5 means the feature runs the other way.
        "features": {key: summarise(events, key) for key in FEATURES},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(
        events, out / "likeness.svg",
        f"Listening-test sounds and FSD50K, window {args.window:g} s, pad {args.pad}, "
        f"commit {summary['commit']}",
    )  # fmt: skip
    print(json.dumps({k: summary[k]["auc"] for k in ("fart_score", "fart_neighbours")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
