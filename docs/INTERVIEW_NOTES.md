# Prompt to CAD: interview notes

## 60-second pitch

I built a pipeline that turns a plain-language part description into a
parametric CAD model with native features (pad, pocket, hole, fillet,
chamfer) in CATIA V5 through pyCATIA, with CadQuery as an open-source
backend for development. The key design choice: the LLM does not write CAD
code. It extracts *intent and parameters* into a validated JSON spec, and
deterministic code templates turn that into CAD calls. Around that sit three
safety nets: parameter validation, an NLP cross-check against the raw prompt,
and geometry checks that read volume, bounding box, centre of mass and
feature count back from the model through the CAD API. Every failure is
turned into a readable message and fed back to the LLM. On a 40-prompt
benchmark that moved first-attempt correctness from **60%** (LLM
writes code directly) to **92% (98% with feedback)** with a local 7B model.

## Design decisions worth explaining

1. **Spec, not code.** A 7B model writing CadQuery/pyCATIA hallucinates API
   calls and gets coordinates wrong. A JSON spec is a much smaller target,
   is checkable with a schema, and the same spec drives both backends.
2. **LLMs are bad at arithmetic, so don't make them do it.** "Four holes
   15 mm from each edge" is expressed as `{"kind": "corners", "edge_offset": 15}`;
   bolt circles, grids and "40 mm from the left end" likewise. Code computes
   the coordinates. This was the single biggest gain on hole-pattern prompts.
3. **Validation messages are written for the LLM.** Not "ValueError" but
   "hole D10 at (120, -30) breaks out of the box 150 x 100 (x in [-75, 75])".
4. **Independent ground truth for checks.** Expected volume / bbox / centre of
   mass come from closed-form formulas (including fillet and chamfer volume
   via Pappus for cylinders and the mitred-corner correction for boxes), not
   from the same CAD kernel. `pytest` checks that all 40 gold parts built by
   the templates match the formulas, so the two validate each other.
5. **Centre-of-mass check catches misplaced features.** Volume and bbox are
   identical if a hole is at x = +60 instead of -60; the COM offset is not.
6. **Self-correcting CATIA templates.** Each pyCATIA feature call measures the
   body volume before/after via SPAWorkbench. If a pocket added material, flip
   its direction; if a Hole removed nothing, reverse it or fall back to a
   circular Pocket. Fillet/chamfer edges are found by a topology search on
   the body and classified by geometry (vertical / top / bottom), not by
   hand-built B-rep names, which differ between CATIA releases. All logged.
   **In CATIA V5, all 40 benchmark gold specs build and pass every geometry
   check (40/40, max volume error 0.01%, ~3 s per part), and the LLM's
   final specs match the gold part in 39/40 (98%), same as CadQuery.**
7. **Model-agnostic.** Any OpenAI-compatible endpoint; runs fully local on a
   laptop GPU with Ollama.

## Likely questions

- **Why not fine-tune?** 40 examples is far too few; structured output +
  validation + templates gets most of the gain at zero training cost.
  Fine-tuning would be the next step with a few thousand (prompt, spec) pairs,
  which the templates could help generate synthetically.
- **How does it compare to Query2CAD?** Query2CAD (Badagabettu et al., 2024)
  has an LLM write FreeCAD macros and refines them with feedback from the
  rendered result. Mine moves the LLM up one level to a spec and checks
  geometry numerically rather than visually.
- **Limitations?** Features on the top face only; box/cylinder bases; no
  sketches with arbitrary profiles, no revolve/sweep; 40-prompt benchmark
  that I wrote and used during development (not held out).
- **What would you do next?** Revolve/shaft features, side-face features,
  a held-out prompt set written by someone else, larger models through the
  same endpoint, CATIA knowledgeware parameters so the generated part stays
  editable by name.
- **Does it actually run in CATIA?** Yes, measured two ways. (1) The 40 gold
  specs build natively in CATIA V5 and pass volume / bbox / COM / feature-count
  checks (40/40). (2) The LLM's final `full`-mode specs built in CATIA match
  the gold part in 39/40 (98%), the same as on CadQuery; the one miss (#39)
  was rejected by the pipeline's own validation. First-attempt numbers (60% →
  92%) were measured on CadQuery only. (Be precise about that distinction.)
- **What broke when you first ran it on real CATIA?** 5 of 14 smoke parts:
  two wrong enum values (chamfer mode was "two lengths", so 45° became 45 mm),
  guessed B-rep edge names (replaced with a topology search + geometric
  classification; the search also returns sketch wire edges, filtered out),
  a half-built failed feature that broke every later update, and COM
  start-up timing. Lesson: a fake object model catches Python mistakes but
  not API semantics; the volume-before/after checks made each problem obvious.
- **How do you read geometry back in CATIA?** `SPAWorkbench.GetMeasurable(body).Volume`
  (returns m³, converted), `GetCOG`, bounding box via minimum distance from
  six offset planes 10 m away, `PartBody.Shapes.Count` for features.
