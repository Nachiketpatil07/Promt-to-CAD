"""Streamlit demo:  streamlit run app.py"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from prompt2cad.llm import LLM, LLMConfig
from prompt2cad.pipeline import MODES, Pipeline

st.set_page_config(page_title="Prompt to CAD", layout="wide")

EXAMPLES = [
    "Plate 150 x 100 x 10 mm with four 10 mm through holes, each 15 mm from the two nearest edges, and 6 mm rounded corners.",
    "Flange: a disc 120 mm in diameter and 15 mm thick with a 40 mm centre bore and six 10 mm holes equally spaced on a 90 mm PCD.",
    "Base plate 100 x 100 x 10 mm with a centred cylindrical boss 40 mm in diameter and 25 mm high, and a 20 mm hole going through both.",
    "Block 120 x 60 x 25 mm with a centred rectangular pocket 80 x 30 mm, 10 mm deep, four 6 mm through holes 10 mm from each edge at the corners, and 4 mm fillets on the vertical edges.",
    "A 200 x 50 x 25 mm bar with a 12 mm hole, 20 mm deep, located 40 mm from the left end on the centreline.",
]
MODE_HELP = {
    "direct": "LLM writes CadQuery code directly (baseline)",
    "direct_fb": "direct + error feedback",
    "spec": "LLM -> JSON spec -> code templates",
    "full": "spec + validation + NLP cross-check + geometry checks + feedback",
}


def read_stl(path: Path):
    """Binary or ASCII STL -> (N, 3, 3) triangle array."""
    import numpy as np

    data = path.read_bytes()
    n = int.from_bytes(data[80:84], "little") if len(data) > 84 else 0
    if len(data) == 84 + 50 * n:
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
        return rec["v"].astype(float)
    pts = [list(map(float, l.split()[1:4])) for l in data.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
    return np.array(pts).reshape(-1, 3, 3)


def mesh_figure(stl_file: Path):
    import numpy as np
    import plotly.graph_objects as go

    tri = read_stl(stl_file)
    verts, idx = np.unique(tri.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    fig = go.Figure(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                              color="#7a9cc6", flatshading=True,
                              # epsilon 0: long thin CAD triangles otherwise get zero normals and render black
                              lighting=dict(ambient=0.5, diffuse=0.8, specular=0.15, fresnel=0.1,
                                            facenormalsepsilon=0, vertexnormalsepsilon=0)))
    fig.update_layout(scene=dict(aspectmode="data", xaxis_title="X", yaxis_title="Y", zaxis_title="Z"),
                      margin=dict(l=0, r=0, t=0, b=0), height=520)
    return fig


with st.sidebar:
    st.header("LLM")
    cfg = LLMConfig()
    base_url = st.text_input("OpenAI-compatible base URL", cfg.base_url)
    model = st.text_input("Model", cfg.model)
    api_key = st.text_input("API key", cfg.api_key, type="password")
    st.header("Pipeline")
    mode = st.selectbox("Mode", MODES, index=MODES.index("full"), format_func=lambda m: f"{m}: {MODE_HELP[m]}")
    attempts = st.slider("Max attempts", 1, 5, 3)

st.title("Prompt to CAD")
st.caption("Natural language → parametric CAD (CadQuery preview, pyCATIA script for CATIA V5)")

ex = st.selectbox("Example prompts", ["(type your own)"] + EXAMPLES)
prompt = st.text_area("Describe the part", "" if ex.startswith("(") else ex, height=90)

if st.button("Generate", type="primary", disabled=not prompt.strip()):
    llm = LLM(LLMConfig(base_url=base_url, model=model, api_key=api_key))
    out = Path(tempfile.mkdtemp(prefix="p2c_"))
    with st.spinner(f"Generating with {model} ..."):
        g = Pipeline(llm, "cadquery", attempts).run(prompt, mode, out_dir=out)
    st.session_state["g"], st.session_state["out"] = g, out

g = st.session_state.get("g")
if g:
    out: Path = st.session_state["out"]
    (st.success if g.ok else st.error)(
        f"{'Model generated' if g.ok else 'Failed: ' + g.error} - {g.llm_calls} LLM call(s), {g.seconds}s"
    )
    for w in g.warnings:
        st.warning(w)
    left, right = st.columns([3, 2])
    with left:
        if (out / "model.stl").exists():
            st.plotly_chart(mesh_figure(out / "model.stl"), use_container_width=True)
        if (out / "model.step").exists():
            st.download_button("Download STEP", (out / "model.step").read_bytes(), "model.step")
    with right:
        if g.checks:
            st.subheader("Geometry checks (read back from the model)")
            for c in g.checks:
                st.write(("✅ " if c["passed"] else "❌ ") + f"**{c['name']}**: {c['detail']}")
        if any(t["problems"] for t in g.trace):
            st.subheader("Feedback loop")
            for t in g.trace:
                if t["problems"]:
                    st.write(f"Attempt {t['attempt']} - {t['stage']}")
                    for p in t["problems"]:
                        st.caption(f"• {p}")
        if g.extraction:
            with st.expander("NLP extraction from the prompt"):
                st.json(g.extraction)

    tabs = st.tabs(["Spec (JSON)", "CadQuery code", "pyCATIA code (CATIA V5)"])
    with tabs[0]:
        st.code(json.dumps(g.spec, indent=2) if g.spec else "(direct mode: no spec)", language="json")
    with tabs[1]:
        st.code(g.code or "", language="python")
    with tabs[2]:
        st.code(g.catia_code or "(available in spec / full mode)", language="python")
        if g.catia_code:
            st.download_button("Download pyCATIA script", g.catia_code, "model_catia.py")
