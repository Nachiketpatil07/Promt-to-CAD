"""Command line: python -m prompt2cad "a 50 mm cube with a 10 mm hole" [--mode full] [--backend cadquery]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .llm import LLM
from .pipeline import MODES, Pipeline


def main():
    ap = argparse.ArgumentParser(prog="prompt2cad", description=__doc__)
    ap.add_argument("prompt")
    ap.add_argument("--mode", choices=MODES, default="full")
    ap.add_argument("--backend", choices=("cadquery", "catia"), default="cadquery")
    ap.add_argument("--out", default="out/latest", help="folder for STEP/STL (+CATPart) and the generated scripts")
    ap.add_argument("--attempts", type=int, default=3)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM()
    print(f"LLM: {llm.label}   backend: {a.backend}   mode: {a.mode}")
    g = Pipeline(llm, a.backend, a.attempts).run(a.prompt, a.mode, out_dir=out.resolve())

    if g.spec:
        print("\nSpec:\n" + json.dumps(g.spec, indent=2))
        (out / "spec.json").write_text(json.dumps(g.spec, indent=2))
    if g.code:
        (out / f"model_{a.backend}.py").write_text(g.code)
    if g.catia_code:
        (out / "model_catia.py").write_text(g.catia_code)
    for t in g.trace:
        if t["problems"]:
            print(f"\nattempt {t['attempt']} [{t['stage']}]:")
            for p in t["problems"]:
                print(f"  - {p}")
    for c in g.checks:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['name']}: {c['detail']}")
    status = "OK" if g.ok else f"FAILED ({g.error})"
    print(f"\n{status} in {g.seconds}s, {g.llm_calls} LLM call(s). Output: {out.resolve()}")


if __name__ == "__main__":
    main()
