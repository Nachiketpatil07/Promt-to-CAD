"""Benchmark: run every prompt through each pipeline mode and score the
generated model against the gold model built from the hand-written spec.

A generation counts as correct when, compared with the gold model:
  * volume is within 0.5 %
  * bounding-box size is within 0.1 mm on each axis
  * number of B-rep faces is equal       (catches missing / extra features)
  * centre-of-mass offset is within 0.5 mm (catches misplaced features)

usage:
  python -m benchmark.run --modes direct,direct_fb,spec,full
  python -m benchmark.run --modes full --ids 7,20 --tag debug
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from prompt2cad.backends import CadQueryBackend
from prompt2cad.llm import LLM
from prompt2cad.pipeline import MODES, Pipeline
from prompt2cad.validate import parse_spec

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def load_items(ids=None):
    items = [json.loads(l) for l in (HERE / "prompts.jsonl").read_text().splitlines() if l.strip()]
    return [i for i in items if not ids or i["id"] in ids]


def gold_measurements(items) -> dict[int, dict]:
    cache_file = RESULTS / "gold_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    be = CadQueryBackend()
    for it in items:
        key = json.dumps(it["gold"], sort_keys=True)
        if cache.get(str(it["id"]), {}).get("key") != key:
            res = be.run(be.codegen(parse_spec(it["gold"])))
            assert res.ok, f"gold {it['id']} failed: {res.error}"
            cache[str(it["id"])] = {"key": key, "m": res.measurements}
    RESULTS.mkdir(exist_ok=True)
    cache_file.write_text(json.dumps(cache))
    return {int(k): v["m"] for k, v in cache.items()}


def compare(m: dict, gold: dict) -> list[str]:
    """Empty list = the generated model matches the gold model."""
    if not m:
        return ["no model"]
    errs = []
    rel = abs(m["volume"] - gold["volume"]) / gold["volume"]
    if rel > 0.005:
        errs.append(f"volume {m['volume']:.0f} vs {gold['volume']:.0f} ({rel*100:.1f}%)")
    size = lambda b: [b[1] - b[0], b[3] - b[2], b[5] - b[4]]
    s, gs = size(m["bbox"]), size(gold["bbox"])
    if any(abs(a - b) > 0.1 for a, b in zip(s, gs)):
        errs.append("bbox {:.1f}x{:.1f}x{:.1f} vs {:.1f}x{:.1f}x{:.1f}".format(*s, *gs))
    if m.get("faces") != gold.get("faces"):
        errs.append(f"faces {m.get('faces')} vs {gold.get('faces')}")
    off = lambda mm: [mm["com"][i] - (mm["bbox"][2 * i] + mm["bbox"][2 * i + 1]) / 2 for i in range(3)]
    if any(abs(a - b) > 0.5 for a, b in zip(off(m), off(gold))):
        errs.append("centre of mass offset differs (feature misplaced)")
    if m.get("solids", 1) != 1:
        errs.append(f"{m['solids']} solids")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--ids", default="")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    ids = {int(x) for x in a.ids.split(",") if x}
    items = load_items(ids)
    gold = gold_measurements(items)
    llm = LLM()
    pipe = Pipeline(llm, "cadquery", a.attempts)
    modes = a.modes.split(",")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = f"{stamp}{'-' + a.tag if a.tag else ''}"
    out = RESULTS / f"run-{tag}.jsonl"
    RESULTS.mkdir(exist_ok=True)
    print(f"LLM: {llm.label}  |  {len(items)} prompts x {modes}  ->  {out}")

    rows = []
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            for mode in modes:
                g = pipe.run(it["prompt"], mode)
                errs = compare(g.measurements, gold[it["id"]]) if g.measurements else [g.error or "failed"]
                if not g.ok and not errs:
                    errs = [f"pipeline rejected it: {g.error}"]
                correct = g.ok and not errs
                row = {
                    "id": it["id"], "difficulty": it["difficulty"], "mode": mode,
                    "correct": correct,
                    "correct_first_try": correct and g.llm_calls == 1,
                    "llm_calls": g.llm_calls, "pipeline_ok": g.ok,
                    "flagged_by_checks": (not g.ok) and bool(g.measurements),
                    "mismatch": errs, "error": g.error, "seconds": g.seconds,
                    "spec": g.spec, "code": g.code, "trace": g.trace,
                    "model": llm.config.model,
                }
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"[{it['id']:>2} {it['difficulty']:<6} {mode:<9}] "
                      f"{'OK ' if correct else 'BAD'} calls={g.llm_calls} {g.seconds:>5.1f}s  {'; '.join(errs)[:90]}")

    summary = summarize(rows, llm.config.model)
    (RESULTS / f"summary-{tag}.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)


def summarize(rows, model: str) -> str:
    by = defaultdict(list)
    for r in rows:
        by[r["mode"]].append(r)
    n = len({r["id"] for r in rows})
    lines = [
        f"## Benchmark: {n} prompts, model `{model}`, CadQuery backend\n",
        "| mode | correct on 1st attempt | correct (any attempt) | avg LLM calls | easy | medium | hard |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        rs = by.get(mode)
        if not rs:
            continue
        pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"
        diff = {d: [r["correct"] for r in rs if r["difficulty"] == d] for d in ("easy", "medium", "hard")}
        lines.append(
            f"| {mode} | {pct([r['correct_first_try'] for r in rs])} | {pct([r['correct'] for r in rs])} | "
            f"{sum(r['llm_calls'] for r in rs) / len(rs):.2f} | {pct(diff['easy'])} | {pct(diff['medium'])} | {pct(diff['hard'])} |"
        )
    full = by.get("full")
    if full:
        wrong_built = [r for r in full if not r["correct"]]
        caught = [r for r in wrong_built if not r["pipeline_ok"]]
        lines.append(
            f"\nIn `full` mode, {len(caught)} of {len(wrong_built)} incorrect results were flagged by the pipeline "
            f"itself (validation or geometry checks) instead of being returned as if correct."
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
