"""CAD backends. Each one turns code into a model and reads measurements back."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ..spec import PartSpec

ROOT = Path(__file__).resolve().parents[2]
MARK = "P2C_RESULT:"


@dataclass
class RunResult:
    ok: bool
    measurements: dict = field(default_factory=dict)
    error: str = ""
    traceback: str = ""

    def as_dict(self):
        return {"ok": self.ok, "measurements": self.measurements, "error": self.error}


def _run_script(cmd: list[str], timeout: float, extra_env: dict | None = None) -> RunResult:
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.update(extra_env or {})
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return RunResult(False, error=f"TimeoutError: model build took longer than {timeout:.0f} s")
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(MARK):
            d = json.loads(line[len(MARK):])
            return RunResult(d["ok"], d.get("measurements", {}), d.get("error", ""), d.get("traceback", ""))
    err = (p.stderr or p.stdout).strip().splitlines()
    return RunResult(False, error=err[-1] if err else f"process exited with code {p.returncode}", traceback="\n".join(err[-15:]))


class CadQueryBackend:
    name = "cadquery"

    def codegen(self, spec: PartSpec, out_dir: str | None = None) -> str:
        from .cadquery_codegen import generate

        return generate(spec)

    def run(self, code: str, out_dir: str | Path | None = None, timeout: float = 90) -> RunResult:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            path = f.name
        try:
            cmd = [sys.executable, "-m", "prompt2cad.backends.cadquery_runner", path]
            if out_dir:
                cmd.append(str(out_dir))
            return _run_script(cmd, timeout)
        finally:
            os.unlink(path)


class CatiaBackend:
    """Runs pyCATIA scripts against a local CATIA V5 session (Windows only)."""

    name = "catia"

    def codegen(self, spec: PartSpec, out_dir: str | None = None) -> str:
        from .catia_codegen import generate

        return generate(spec, out_dir)

    def run(self, code: str, out_dir: str | Path | None = None, timeout: float = 300) -> RunResult:
        if "cp.report(" not in code and "measure_active_part(" not in code:
            # raw LLM-written pyCATIA: append the read-back
            code += "\n\nfrom prompt2cad.backends.catia_helpers import measure_active_part\nmeasure_active_part()\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            path = f.name
        try:
            env = {"P2C_OUT_DIR": str(Path(out_dir).resolve())} if out_dir else None
            return _run_script([sys.executable, path], timeout, env)
        finally:
            os.unlink(path)


def get_backend(name: str):
    return {"cadquery": CadQueryBackend, "catia": CatiaBackend}[name]()
