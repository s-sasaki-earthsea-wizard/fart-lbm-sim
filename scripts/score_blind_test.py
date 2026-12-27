"""Score a blind listening test and say whether the rule held.

Usage: python3 scripts/score_blind_test.py scores_<name>.csv outputs/blind/<name>_key
           [--output outputs/blind/<name>_result]

Reads the scores saved by listen.html and the key of prepare_blind_test.py.

The rule drops sounds whose cycles are too regular (issue #4). How the test is
read was fixed before anyone listened. Compared are the sounds we made; the
recordings are only listed. A sound that was played twice counts once, with the
mean of its two scores. The rule held if both are true:

(a) no dropped sound has a score of 4 or more (fart-like);
(b) the median score of the dropped sounds is below that of the others.

The test decides nothing if fewer than 5 sounds were dropped, if none of the
others reached 4 (then (a) says nothing), or if two or more repeats, and at
least half of them, differ by 2 points or more.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

FART_LIKE = 4.0
MIN_DROPPED = 5
UNSTEADY = 2.0  # difference between the two scores of a repeated sound
RECORDING = "FSD50K"


def read_scores(path: Path, numbers: list[int]) -> tuple[dict, dict]:
    """Return the rows by number and the remarks on the whole test."""
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = {row["number"]: row for row in csv.DictReader(file)}
    remarks = {key: rows.pop(key)["comment"] for key in ("overall", "device") if key in rows}
    if sorted(map(int, rows)) != sorted(numbers):
        raise SystemExit("the numbers in the scores are not those of the key")
    wrong = [number for number, row in rows.items() if row["score"] not in set("12345")]
    if wrong:
        raise SystemExit(f"no score from 1 to 5 for number {', '.join(wrong)}")
    return {int(number): row for number, row in rows.items()}, remarks


def merge(key: list[dict], scores: dict) -> list[dict]:
    """Return one entry per sound, with all its scores in the order they were given."""
    sounds = {}
    for row in sorted(key, key=lambda row: int(row["number"])):
        entry = sounds.setdefault(row["name"], {
            "name": row["name"], "group": row["group"], "verdict": row["verdict"],
            "recording": row["source"].startswith(RECORDING), "numbers": [], "scores": [],
            "comments": [], "jitter": row["jitter"], "shimmer": row["shimmer"],
        })  # fmt: skip
        entry["numbers"].append(int(row["number"]))
        entry["scores"].append(int(scores[int(row["number"])]["score"]))
        entry["comments"].append(scores[int(row["number"])]["comment"])
    for entry in sounds.values():
        entry["score"] = float(np.mean(entry["scores"]))
    return list(sounds.values())


def judge(sounds: list[dict]) -> dict:
    """Apply the reading fixed before the test; see the top of this file."""
    ours = [sound for sound in sounds if not sound["recording"]]
    dropped = np.array([s["score"] for s in ours if s["verdict"] == "dropped"])
    others = np.array([s["score"] for s in ours if s["verdict"] != "dropped"])
    gaps = [abs(s["scores"][0] - s["scores"][1]) for s in sounds if len(s["scores"]) == 2]
    unsteady = sum(gap >= UNSTEADY for gap in gaps)
    undecided = []
    if len(dropped) < MIN_DROPPED:
        undecided.append(f"only {len(dropped)} sounds were dropped")
    if not (others >= FART_LIKE).any():
        undecided.append("none of the other sounds is fart-like")
    if unsteady >= 2 and 2 * unsteady >= len(gaps):
        undecided.append(f"{unsteady} of {len(gaps)} repeats differ by {UNSTEADY:g} or more")
    out = {"undecided": undecided, "dropped": len(dropped), "others": len(others),
           "repeat_differences": gaps}  # fmt: skip
    if len(dropped) and len(others):
        higher = (others[:, None] > dropped).mean() + 0.5 * (others[:, None] == dropped).mean()
        out |= {
            "dropped_fart_like": int((dropped >= FART_LIKE).sum()),
            "dropped_median": float(np.median(dropped)),
            "others_median": float(np.median(others)),
            "others_not_fart_like": int((others <= 2.0).sum()),
            "auc": float(higher),
        }
        out["a_none_dropped_is_fart_like"] = out["dropped_fart_like"] == 0
        out["b_dropped_score_lower"] = out["dropped_median"] < out["others_median"]
        held = out["a_none_dropped_is_fart_like"] and out["b_dropped_score_lower"]
        out["result"] = "undecided" if undecided else "held" if held else "failed"
    else:
        out["result"] = "undecided"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores", type=Path)
    parser.add_argument("key", type=Path, help="folder with key.csv and meta.json")
    parser.add_argument("--output", type=Path, help="default: next to the key, <name>_result")
    args = parser.parse_args()

    meta = json.loads((args.key / "meta.json").read_text())
    with open(args.key / "key.csv", newline="") as file:
        key = list(csv.DictReader(file))
    scores, remarks = read_scores(args.scores, [int(row["number"]) for row in key])
    sounds = merge(key, scores)
    result = judge(sounds)
    groups = {}
    for sound in sounds:
        groups.setdefault(sound["group"], []).append(sound["score"])

    print(f"{'sound':<24}{'group':<12}{'rule':<14}{'score':>6}  scores  comments")
    for sound in sorted(sounds, key=lambda s: (s["group"], -s["score"])):
        given = "+".join(map(str, sound["scores"]))
        said = " / ".join(filter(None, sound["comments"]))
        print(f"{sound['name']:<24}{sound['group']:<12}{sound['verdict']:<14}"
              f"{sound['score']:6.1f}  {given:<6}  {said}")  # fmt: skip
    print()
    for group, values in sorted(groups.items()):
        print(f"{group:<12} n={len(values):<3} median {np.median(values):.1f}  {sorted(values)}")
    print()
    for name, value in result.items():
        print(f"{name}: {value}")

    out = args.output or args.key.with_name(f"{meta['name']}_result")
    out.mkdir(parents=True, exist_ok=True)
    summary = {"meta": meta, "result": result, "remarks": remarks, "sounds": sounds}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"-> {out}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
