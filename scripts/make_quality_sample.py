"""Task 7(a): build the response-quality rating sheet from the UNEDITED log.

Samples N assistant replies (``turn_result`` events) with a fixed seed, stratified across experiment tags so
FAQ, lookups, multi-step, memory and V18 turns are all represented, and writes a CSV two raters fill in
independently. ``scripts/analyze_logs.py`` then reports mean per criterion and inter-rater agreement from
``reports/quality_ratings_filled.csv``.

Criteria (1 = poor, 5 = excellent):
  correctness  — facts/IDs/amounts match the tool observations and DB
  grounding    — no claim of an action or value that no tool returned (never "booked" when nothing was booked)
  completeness — every ask in the message is addressed (multi-ask) or the right clarification is requested
  tone         — polite, concise, states policy reasons on refusals

Usage:
  python scripts/make_quality_sample.py --n 30 --seed 125
  # fill reports/quality_rating_sample.csv -> save as reports/quality_ratings_filled.csv -> run analyze_logs.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROJECT_ROOT, get_settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=None)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "quality_rating_sample.csv"))
    args = parser.parse_args()

    log_path = Path(args.log) if args.log else get_settings().log_path
    turns = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("event_type") != "turn_result":
            continue
        d = rec["data"]
        turns.append({
            "tag": rec.get("experiment_tag"),
            "test_case_id": rec.get("test_case_id"),
            "session_id": rec.get("session_id"),
            "turn": d.get("turn"),
            "pattern": d.get("pattern"),
            "user_message": d.get("user_message"),
            "reply": d.get("reply"),
            "timestamp": rec.get("timestamp"),
        })
    if not turns:
        raise SystemExit(f"No turn_result events in {log_path}; run the experiments first.")

    # Stratified sample: round-robin across tags so no single experiment dominates the sheet.
    rng = random.Random(args.seed)
    by_tag = defaultdict(list)
    for t in turns:
        by_tag[t["tag"]].append(t)
    for v in by_tag.values():
        rng.shuffle(v)
    tags = sorted(by_tag)
    sample = []
    while len(sample) < min(args.n, len(turns)):
        for tag in tags:
            if by_tag[tag] and len(sample) < args.n:
                sample.append(by_tag[tag].pop())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    criteria = ["correctness", "grounding", "completeness", "tone"]
    fields = ["sample_id", "timestamp", "experiment_tag", "test_case_id", "session_id", "turn", "pattern", "user_message", "reply"]
    fields += [f"rater1_{c}" for c in criteria] + ["rater1_notes"] + [f"rater2_{c}" for c in criteria] + ["rater2_notes"]
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, t in enumerate(sample, 1):
            w.writerow({"sample_id": f"Q{i:02d}", "timestamp": t["timestamp"], "experiment_tag": t["tag"], "test_case_id": t["test_case_id"],
                        "session_id": t["session_id"], "turn": t["turn"], "pattern": t["pattern"],
                        "user_message": t["user_message"], "reply": t["reply"]})
    print(f"[OK] Wrote {len(sample)} sampled replies (seed={args.seed}, from {len(turns)} turn_result events across {len(tags)} tags) to {out}")
    print("Next: two members rate independently (1-5 per criterion), save as reports/quality_ratings_filled.csv, re-run scripts/analyze_logs.py")


if __name__ == "__main__":
    main()
