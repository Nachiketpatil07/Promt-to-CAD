# Context for Claude Code (handoff from the laptop session, 10 Dec 2026)

This is the user's interview project (interview on 15 Dec 2026): **Prompt to CAD**, natural language →
parametric CATIA V5 models via an LLM-extracted JSON spec, code templates and geometry checks.
README.md explains the architecture; docs/INTERVIEW_NOTES.md has the pitch; benchmark/RESULTS.md the numbers.

## State of the work

- Built and tested on the laptop with the CadQuery backend + local Ollama (qwen2.5-coder:7b).
  93 tests pass. Benchmark (40 prompts): direct LLM code 60% correct on 1st attempt → full pipeline
  92% (98% with feedback).
- **CATIA V5 backend verified on the college PC (10 Dec 2026):** smoke 14/14, all 40 gold specs
  40/40 in real CATIA (see benchmark/RESULTS.md). Venv there: C:\venvs\prompt2cad (Python 3.12 via uv).
  LLM full-mode final specs in CATIA: 39/40 match gold (`catia_lab compare`), same as CadQuery.
  Not yet done: the live demo (step 6, needs an LLM endpoint on this PC).

## What to do on the CATIA machine

1. Python 3.10+ is needed. Create a venv **outside** OneDrive/synced folders and install:
   `pip install -r requirements-catia.txt` (pycatia, pydantic, openai). CadQuery is not needed here.
2. Start CATIA V5 first (pyCATIA talks to the running session over COM).
3. From the `prompt-to-cad` folder: `python -m prompt2cad.catia_lab smoke`
   It builds 14 small parts (one feature type each) and checks volume / bbox / centre of mass /
   feature count read back through the CATIA API. Output: `lab_smoke/report.md` + `report.json`
   (each case's `measurements.log` shows which fixes/fallbacks were used).
4. Fix whatever fails in `prompt2cad/backends/catia_helpers.py`. Most likely suspects, in order:
   - fillet/chamfer edge selection via B-rep names (`_vertical_edge_refs`, `_face_ref`) — the sketch
     element ids (lines created first, assumed 1..4) are a guess; if wrong, record a CATIA macro of a
     manual edge fillet on a padded rectangle and copy the exact `REdge:(...)` string format.
   - `Measurable.volume` unit (assumed m³, converted ×1e9) and `get_cog` unit (assumed mm).
   - `add_new_hole_from_point` with a plane as support; hole direction (`reverse()`), `bottom_type`.
   - pocket direction flip via `direction_orientation`.
   - `doc.spa_workbench()` accessor name in the installed pycatia version.
   After each fix, rerun smoke until all 14 pass.
5. Then: `python -m prompt2cad.catia_lab export --source gold --out lab_pack` and
   `python -m prompt2cad.catia_lab run lab_pack` (40 benchmark parts in CATIA). Put the pass rate
   into benchmark/RESULTS.md and docs/INTERVIEW_NOTES.md.
6. Optional: `python -m prompt2cad "<prompt>" --backend catia` for a live demo. Needs an LLM endpoint;
   Ollama is on the laptop only, so set P2C_BASE_URL / P2C_MODEL / P2C_API_KEY in `.env` to a free
   OpenAI-compatible endpoint (e.g. Groq) if Ollama can't be installed here.

## Notes

- Paths in `.claude/launch.json` point at the laptop venv (C:/Users/patil/venvs/prompt2cad); ignore here.
- Git: nothing committed yet; ask the user for git name/email before committing.
- Keep the user's CV claims matched to measured numbers; do not claim CATIA works until the lab run passes.
