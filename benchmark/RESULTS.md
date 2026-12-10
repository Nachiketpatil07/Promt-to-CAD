## Benchmark: 40 prompts, model `qwen2.5-coder:7b`, CadQuery backend

| mode | correct on 1st attempt | correct (any attempt) | avg LLM calls | easy | medium | hard |
|---|---|---|---|---|---|---|
| direct | 60% | 60% | 1.00 | 79% | 57% | 14% |
| direct_fb | 48% | 50% | 1.45 | 63% | 50% | 14% |
| spec | 88% | 88% | 1.00 | 95% | 86% | 71% |
| full | 92% | 98% | 1.10 | 100% | 100% | 86% |

In `full` mode, 1 of 1 incorrect results were flagged by the pipeline itself (validation or geometry checks) instead of being returned as if correct.

### Reading the numbers

- **Baseline → full pipeline, first attempt: 60% → 92%** (24 → 37 of 40). With feedback, 98% (39/40).
- The largest gain is on hard prompts (hole patterns, bosses with through holes): 14% → 86%.
- `spec` alone (structured output + code templates, no validation) gives most of the gain: 88%.
  Validation + NLP cross-check + geometry checks add the rest and, importantly, make failures *visible*:
  the one remaining wrong `full` result (#39) was rejected by the pipeline, not returned as correct.
- Example of the NLP cross-check: #15 ("4 inches by 2 inches by 1 inch") — in `spec` mode the LLM
  wrote 100 x 50 x 25; in `full` mode the unit-aware extractor flagged that 101.6 / 50.8 / 25.4 mm
  were missing and the LLM corrected it.
- `direct_fb` scored *below* `direct` here. Sampling temperature is 0.2, so single runs vary by a few
  prompts; the error-feedback loop only fixes code that crashes, not code that runs and builds the
  wrong part. That gap is exactly what the geometry checks close.

Caveats: one run per mode, 40 prompts written by the author and used during development (not a
held-out set), CadQuery backend. CATIA V5 results come from `python -m prompt2cad.catia_lab run`.

## CATIA V5: the 40 gold specs built natively (10 Dec 2026)

`python -m prompt2cad.catia_lab export --source gold --out lab_pack` then `run lab_pack`, on a
CATIA V5 student edition (pycatia 0.11.1, Python 3.12).

| what | result |
|---|---|
| gold specs built in CATIA and passing all geometry checks | **40 / 40** |
| largest volume deviation from the closed-form value | 0.01% (tolerance 0.3%) |
| features needing a runtime fix (direction flip, hole → pocket fallback) | 0 |
| total build + read-back time | 124 s (≈3 s per part) |

Checks per part: volume, bounding box (±0.1 mm), centre-of-mass placement (±0.5 mm), feature count
in the CATIA model tree, and that every requested feature was built (no `FAILED` in the build log).
Before this run, `catia_lab smoke` (14 single-feature parts) passed 14 / 14.

Scope: this shows the **templates** produce correct native CATIA parts for every benchmark spec.

### LLM → CATIA: the `full`-mode specs built in CATIA

The final spec of each `full`-mode generation from run `20261210-164521-full40`
(qwen2.5-coder:7b) was built in CATIA and scored against the CATIA build of the gold spec with
the benchmark's criteria (volume 0.5 %, bbox 0.1 mm, centre-of-mass offset 0.5 mm; CATIA has no
B-rep face count, so the model-tree feature count stands in for it):

```
python -m prompt2cad.catia_lab export --source benchmark/results/run-20261210-164521-full40.jsonl --mode full --out lab_llm
python -m prompt2cad.catia_lab run lab_llm
python -m prompt2cad.catia_lab compare lab_llm --gold lab_pack --source benchmark/results/run-20261210-164521-full40.jsonl
```

| | result |
|---|---|
| LLM-generated parts matching the gold part in CATIA | **39 / 40 (98%)**, same as CadQuery |
| the one miss | #39 (hard): holes on the rim of a cylinder; the pipeline itself rejected this spec at validation, so it is never returned as correct |

The CATIA result agrees case for case with the CadQuery result for the same run. This scores the
final spec after feedback (the "correct (any attempt)" column); first-attempt rates were measured on
CadQuery only. Same caveat as above: one run, 40 author-written prompts.

What had to be fixed on first contact with real CATIA (it had only been tested against a fake
object model): two wrong enum values (chamfer mode, fillet propagation), hand-built `REdge` B-rep
names (replaced by a topology search on the body + classifying edges by their end points; the
search also returns the base sketch's wire edges, which are filtered out), cleanup of a feature that
fails part-way, a retry while CATIA is starting, and SaveAs onto a file still open in the session.
