"""Tools for the CATIA V5 machine (college lab).

  python -m prompt2cad.catia_lab smoke
      Build one small part per feature type in CATIA and compare what CATIA
      measures with the analytic expectation. Run this first: it tells you
      which pyCATIA template (pad, pocket, hole, fillet, chamfer, boss) works.

  python -m prompt2cad.catia_lab export --source gold --out lab_pack
  python -m prompt2cad.catia_lab export --source benchmark/results/run-XXXX.jsonl --mode full --out lab_pack
      (on any machine) write one pyCATIA script + expected.json per prompt.

  python -m prompt2cad.catia_lab run lab_pack
      (on the CATIA machine) execute every script, read volume / bounding box /
      centre of mass / feature count back through the CATIA API, check them
      against expected.json and write lab_pack/report.md + report.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .backends import CatiaBackend
from .backends.catia_codegen import generate
from .checks import Check, run_checks
from .expected import Expected, expected_for
from .validate import parse_spec

ROOT = Path(__file__).resolve().parents[1]

SMOKE = {
    "01_pad_box": {"base": {"type": "box", "length": 100, "width": 60, "height": 20}},
    "02_pad_cylinder": {"base": {"type": "cylinder", "diameter": 50, "height": 30}},
    "03_pocket_rect": {"base": {"type": "box", "length": 100, "width": 60, "height": 20},
                       "features": [{"type": "pocket", "shape": "rect", "length": 40, "width": 20, "depth": 8, "x": 10, "y": 0}]},
    "04_pocket_circle": {"base": {"type": "box", "length": 100, "width": 60, "height": 20},
                         "features": [{"type": "pocket", "shape": "circle", "diameter": 20, "depth": 5, "x": -20, "y": 10}]},
    "05_hole_through": {"base": {"type": "box", "length": 80, "width": 80, "height": 10},
                        "features": [{"type": "hole", "diameter": 20, "depth": None, "positions": [[0, 0]]}]},
    "06_hole_blind": {"base": {"type": "box", "length": 80, "width": 80, "height": 30},
                      "features": [{"type": "hole", "diameter": 12, "depth": 15, "positions": [[20, -10]]}]},
    "07_boss_circle": {"base": {"type": "box", "length": 100, "width": 100, "height": 10},
                       "features": [{"type": "boss", "shape": "circle", "diameter": 40, "height": 25, "x": 0, "y": 0}]},
    "08_fillet_vertical": {"base": {"type": "box", "length": 50, "width": 50, "height": 50},
                           "features": [{"type": "fillet", "radius": 5, "edges": "vertical"}]},
    "09_fillet_top": {"base": {"type": "box", "length": 90, "width": 60, "height": 30},
                      "features": [{"type": "fillet", "radius": 3, "edges": "top"}]},
    "10_fillet_cyl_top": {"base": {"type": "cylinder", "diameter": 40, "height": 60},
                          "features": [{"type": "fillet", "radius": 2, "edges": "top"}]},
    "11_chamfer_vertical": {"base": {"type": "box", "length": 100, "width": 50, "height": 6},
                            "features": [{"type": "chamfer", "distance": 5, "edges": "vertical"}]},
    "12_chamfer_top": {"base": {"type": "box", "length": 80, "width": 60, "height": 30},
                       "features": [{"type": "chamfer", "distance": 3, "edges": "top"}]},
    "13_fillet_all": {"base": {"type": "box", "length": 100, "width": 100, "height": 50},
                      "features": [{"type": "fillet", "radius": 4, "edges": "all"}]},
    "14_hole_pattern": {"base": {"type": "box", "length": 150, "width": 100, "height": 10},
                        "features": [{"type": "hole", "diameter": 10, "depth": None, "pattern": {"kind": "corners", "edge_offset": 15}}]},
}


def _write_case(folder: Path, name: str, spec, prompt: str = "", source: str = "") -> None:
    case = folder / name
    case.mkdir(parents=True, exist_ok=True)
    (case / "model_catia.py").write_text(generate(spec), encoding="utf-8")
    (case / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    (case / "expected.json").write_text(
        json.dumps({"prompt": prompt, "source": source, **expected_for(spec).as_dict()}, indent=2), encoding="utf-8"
    )


def export(source: str, out: Path, mode: str = "full") -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    if source == "smoke":
        for name, spec in SMOKE.items():
            _write_case(out, name, parse_spec(spec), source="smoke")
            n += 1
    elif source == "gold":
        for line in (ROOT / "benchmark" / "prompts.jsonl").read_text().splitlines():
            if line.strip():
                it = json.loads(line)
                _write_case(out, f"p{it['id']:02d}", parse_spec(it["gold"]), it["prompt"], "gold spec")
                n += 1
    else:  # a benchmark run: the LLM-generated specs
        for line in Path(source).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["mode"] != mode or not r.get("spec"):
                continue
            try:
                spec = parse_spec(r["spec"])
            except Exception:
                continue
            _write_case(out, f"p{r['id']:02d}", spec, source=f"LLM spec ({r['model']}, mode {mode})")
            n += 1
    print(f"wrote {n} case(s) to {out}")
    return n


def run(folder: Path, timeout: float = 300) -> None:
    be = CatiaBackend()
    report = []
    cases = sorted(p for p in folder.iterdir() if (p / "model_catia.py").exists())
    print(f"running {len(cases)} case(s) in CATIA ...")
    for case in cases:
        exp_d = json.loads((case / "expected.json").read_text(encoding="utf-8"))
        exp = Expected(
            volume=exp_d["volume"], bbox=tuple(exp_d["bbox"]), com_xy=tuple(exp_d["com_xy"]),
            feature_count=exp_d["feature_count"], volume_rel_tol=exp_d["volume_rel_tol"],
        )
        t0 = time.time()
        res = be.run((case / "model_catia.py").read_text(encoding="utf-8"), out_dir=case / "out", timeout=timeout)
        row = {"case": case.name, "ok": res.ok, "seconds": round(time.time() - t0, 1)}
        if res.ok:
            checks = run_checks(res.measurements, exp)
            failed = [l for l in res.measurements.get("log", []) if "FAILED" in l]
            checks.append(Check("all features built", not failed,
                                "; ".join(failed) if failed else "every feature built as requested"))
            row["checks"] = [c.as_dict() for c in checks]
            row["passed"] = all(c.passed for c in checks)
            row["measurements"] = res.measurements
        else:
            row["passed"] = False
            row["error"] = res.error
            row["traceback"] = res.traceback
        report.append(row)
        status = "PASS" if row["passed"] else "FAIL"
        detail = res.error if not res.ok else "; ".join(c["detail"] for c in row["checks"] if not c["passed"])
        print(f"{status}  {case.name:<22} {row['seconds']:>5}s  {detail[:120]}")

    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    passed = sum(r["passed"] for r in report)
    lines = [f"# CATIA V5 run: {passed}/{len(report)} cases passed all geometry checks\n",
             "| case | result | volume | bbox | placement | feature count | notes |", "|---|---|---|---|---|---|---|"]
    for r in report:
        if not r["ok"]:
            lines.append(f"| {r['case']} | ERROR | | | | | {r['error'][:80]} |")
            continue
        c = {x["name"]: ("ok" if x["passed"] else "**wrong**") for x in r["checks"]}
        log = [l for l in r["measurements"].get("log", []) if "FAILED" in l or "fallback" in l or "after" in l]
        lines.append(
            f"| {r['case']} | {'PASS' if r['passed'] else 'FAIL'} | {c.get('volume','')} | {c.get('bounding box','')} | "
            f"{c.get('feature placement (centre of mass)','')} | {c.get('feature count','')} | {'; '.join(log)[:120]} |"
        )
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{passed}/{len(report)} passed. Report: {folder / 'report.md'}")


def compare_runs(generated: Path, gold: Path, source: str | None = None) -> None:
    """Score a CATIA run of generated specs against the CATIA run of the gold
    specs, with the benchmark's criteria (benchmark.run.compare). CATIA gives no
    B-rep face count, so the model-tree feature count stands in for it."""
    from benchmark.run import compare

    gen = {r["case"]: r for r in json.loads((generated / "report.json").read_text(encoding="utf-8"))}
    ref = {r["case"]: r for r in json.loads((gold / "report.json").read_text(encoding="utf-8"))}
    pipeline_ok = {}
    if source:
        for line in Path(source).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["mode"] == "full":
                pipeline_ok[f"p{r['id']:02d}"] = r.get("pipeline_ok", True)
    rows, correct = [], 0
    for case in sorted(ref):
        g, m = ref[case], gen.get(case)
        if m is None or not m.get("ok"):
            errs = ["no model" if m is None else f"build error: {m.get('error', '')[:60]}"]
        else:
            errs = compare(m["measurements"], g["measurements"])
            if m["measurements"]["feature_count"] != g["measurements"]["feature_count"]:
                errs.append(f"features {m['measurements']['feature_count']} vs {g['measurements']['feature_count']}")
        flagged = pipeline_ok.get(case) is False
        correct += not errs
        rows.append((case, not errs, flagged, errs))
        print(f"{'OK ' if not errs else 'BAD'} {case}  {'(rejected by pipeline) ' if flagged else ''}{'; '.join(errs)[:100]}")
    print(f"\n{correct}/{len(ref)} generated parts match the gold part in CATIA.")
    lines = [f"# CATIA: generated specs vs gold specs: {correct}/{len(ref)} match\n",
             "| case | matches gold | rejected by pipeline | differences |", "|---|---|---|---|"]
    lines += [f"| {c} | {'yes' if ok else '**no**'} | {'yes' if fl else ''} | {'; '.join(e)} |" for c, ok, fl, e in rows]
    (generated / "vs_gold.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(prog="python -m prompt2cad.catia_lab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--out", default="lab_smoke")
    e = sub.add_parser("export")
    e.add_argument("--source", default="gold", help="'gold', 'smoke' or a benchmark run .jsonl")
    e.add_argument("--mode", default="full")
    e.add_argument("--out", default="lab_pack")
    r = sub.add_parser("run")
    r.add_argument("folder")
    c = sub.add_parser("compare", help="score a run of generated specs against the gold run")
    c.add_argument("generated")
    c.add_argument("--gold", default="lab_pack")
    c.add_argument("--source", help="the benchmark .jsonl, to mark specs the pipeline rejected")
    a = ap.parse_args()

    if a.cmd == "smoke":
        export("smoke", Path(a.out))
        run(Path(a.out))
    elif a.cmd == "export":
        export(a.source, Path(a.out), a.mode)
    elif a.cmd == "compare":
        compare_runs(Path(a.generated), Path(a.gold), a.source)
    else:
        run(Path(a.folder))


if __name__ == "__main__":
    main()
