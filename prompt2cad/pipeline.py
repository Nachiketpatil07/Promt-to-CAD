"""Prompt -> CAD model pipelines.

Modes (used as ablations in the benchmark):
  direct     LLM writes CAD code directly, one attempt                (baseline)
  direct_fb  direct + execution-error feedback, up to N attempts
  spec       LLM extracts a JSON spec, code templates build it, one attempt
  full       spec + parameter validation + NLP cross-check + templates
             + geometry checks read back from the model, with error
             feedback to the LLM, up to N attempts
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import prompts as P
from .backends import RunResult, get_backend
from .checks import failed_feedback, run_checks
from .expected import expected_for
from .llm import LLM
from .nlp import cross_check, extract
from .validate import SpecParseError, parse_spec, validate_spec

MODES = ("direct", "direct_fb", "spec", "full")


@dataclass
class Generation:
    prompt: str
    mode: str
    backend: str
    ok: bool = False
    spec: dict | None = None
    code: str = ""
    catia_code: str = ""
    measurements: dict = field(default_factory=dict)
    checks: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # shown to the user
    extraction: dict = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)  # one entry per attempt/stage
    llm_calls: int = 0
    error: str = ""
    seconds: float = 0.0

    def as_dict(self):
        return self.__dict__.copy()


def _code_block(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip() + "\n"


class Pipeline:
    def __init__(self, llm: LLM | None = None, backend: str = "cadquery", max_attempts: int = 3):
        self.llm = llm or LLM()
        self.backend_name = backend
        self.backend = get_backend(backend)
        self.max_attempts = max_attempts

    # ------------------------------------------------------------------
    def run(self, prompt: str, mode: str = "full", out_dir: str | Path | None = None) -> Generation:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        t0 = time.time()
        g = Generation(prompt=prompt, mode=mode, backend=self.backend_name)
        try:
            if mode in ("direct", "direct_fb"):
                self._direct(g, attempts=1 if mode == "direct" else self.max_attempts, out_dir=out_dir)
            else:
                self._spec(g, full=(mode == "full"), out_dir=out_dir)
        except Exception as e:  # LLM server down etc.
            g.ok = False
            g.error = f"{type(e).__name__}: {e}"
        g.seconds = round(time.time() - t0, 2)
        return g

    # ------------------------------------------------------------------
    def _direct(self, g: Generation, attempts: int, out_dir):
        msgs = P.direct_messages(g.prompt, self.backend_name)
        for i in range(attempts):
            reply = self.llm.chat(msgs)
            g.llm_calls += 1
            code = _code_block(reply)
            g.code = code
            res = self.backend.run(code, out_dir=out_dir)
            problems = self._sanity(res)
            g.trace.append({"attempt": i + 1, "stage": "execute", "problems": problems})
            if not problems:
                g.ok, g.measurements, g.error = True, res.measurements, ""
                return
            g.error = problems[0]
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": P.code_feedback("\n".join(problems), res.traceback)}]

    @staticmethod
    def _sanity(res: RunResult) -> list[str]:
        if not res.ok:
            return [res.error]
        m = res.measurements
        if m.get("solids", 1) != 1:
            return [f"the result has {m['solids']} separate solids; it must be one connected solid"]
        if m.get("valid") is False:
            return ["the resulting solid is not geometrically valid"]
        return []

    # ------------------------------------------------------------------
    def _spec(self, g: Generation, full: bool, out_dir):
        ext = extract(g.prompt)
        g.extraction = ext.as_dict()
        if ext.unsupported:
            g.warnings.append(
                f"Not supported, built without them: {', '.join(ext.unsupported)}. "
                "The rest of the part is modelled with plain geometry."
            )
        msgs = P.spec_messages(g.prompt, ext.unsupported)
        attempts = self.max_attempts if full else 1
        cross_checked = False

        for i in range(attempts):
            reply = self.llm.chat(msgs, json_mode=True)
            g.llm_calls += 1
            msgs.append({"role": "assistant", "content": reply})

            def retry(stage: str, problems: list[str]) -> None:
                g.trace.append({"attempt": i + 1, "stage": stage, "problems": problems})
                g.error = f"{stage}: {problems[0]}"
                msgs.append({"role": "user", "content": P.spec_feedback(problems)})

            # 1. parse + schema
            try:
                spec = parse_spec(reply)
            except SpecParseError as e:
                retry("parse", e.problems)
                continue
            g.spec = spec.model_dump()

            if full:
                # 2. parameter validation (hard)
                problems = validate_spec(spec)
                if problems:
                    retry("validate", problems)
                    continue
                # 3. NLP cross-check against the raw prompt (soft: one round only)
                problems = cross_check(ext, spec)
                if problems and not cross_checked and i < attempts - 1:
                    cross_checked = True
                    retry("nlp_cross_check", problems + [
                        "If the spec is already correct, return it unchanged."])
                    continue

            # 4. templates -> code -> build
            g.code = self.backend.codegen(spec, str(out_dir) if out_dir else None)
            if self.backend_name != "catia":
                from .backends.catia_codegen import generate as catia_generate
                g.catia_code = catia_generate(spec)
            res = self.backend.run(g.code, out_dir=out_dir)
            problems = self._sanity(res)
            if problems:
                retry("execute", problems)
                continue
            g.measurements = res.measurements

            # 5. geometry checks read back from the model
            checks = run_checks(res.measurements, expected_for(spec))
            g.checks = [c.as_dict() for c in checks]
            fails = failed_feedback(checks)
            if full and fails:
                retry("geometry_check", fails + [
                    "The CAD model does not match the specification; the spec probably has conflicting "
                    "or overlapping features. Correct the spec."])
                continue
            g.trace.append({"attempt": i + 1, "stage": "done", "problems": fails})
            g.ok = not fails or not full
            g.error = "" if g.ok else g.error
            return
