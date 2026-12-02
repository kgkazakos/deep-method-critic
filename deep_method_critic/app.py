"""Streamlit UI for deep-method-critic — CPR Phase II visual language.

Frame A accent: deep violet #4f3d8f. Design tokens live in :root so this file
doubles as the Frame A reference UI: swap --accent to reskin per frame.
Centered single-column layout so it stays constrained on any display.

Run: streamlit run deep_method_critic/app.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
from dataclasses import replace

import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    from deep_method_critic.engine import critique as run_critique
    from deep_method_critic.engine import verify_deliberation
    from deep_method_critic.io import parse_design
    from deep_method_critic.llm import EFFORTS, backend_available, deliberate, resolve_effort, resolve_model
    from deep_method_critic.models import AI_PARADIGM, CritiqueReport, Severity, StudyDesign
except Exception:  # pragma: no cover
    from engine import critique as run_critique  # type: ignore
    from engine import verify_deliberation  # type: ignore
    from io import parse_design  # type: ignore
    from llm import EFFORTS, backend_available, deliberate, resolve_effort, resolve_model  # type: ignore
    from models import AI_PARADIGM, CritiqueReport, Severity, StudyDesign  # type: ignore

# --- design tokens ---------------------------------------------------------
try:
    from deep_method_critic.ui_state import ACCENT
except Exception:  # pragma: no cover
    from ui_state import ACCENT  # type: ignore
ACCENT_HOVER = "#3d2f70"
ACCENT_SOFT = "#8a78c4"
SEV_COLOR = {
    Severity.CRITICAL: "#93302f",
    Severity.MAJOR: "#b8621f",
    Severity.MINOR: "#9a7d2b",
    Severity.INFO: "#6d6656",
}
VERIFY_COLOR = {"verified": "#3f7d5a", "extends": "#4f3d8f", "unverified": "#a3402f", "n/a": "#8a8375"}


def _logo_svg(ring: str, node: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
        f'<path d="M20,64 A44,44 0 0 1 108,64" fill="none" stroke="{ring}" stroke-width="7" stroke-linecap="round"/>'
        f'<path d="M20,64 A44,44 0 0 0 108,64" fill="none" stroke="{ring}" stroke-width="7" stroke-linecap="round" stroke-dasharray="1.5 9.5"/>'
        f'<circle cx="20" cy="64" r="8" fill="{node}"/><circle cx="108" cy="64" r="8" fill="{node}"/>'
        f'<path d="M56,20.5 L70,24 L58.5,32.5 Z" fill="{node}"/></svg>'
    )


def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


LOGO_LIGHT = _data_uri(_logo_svg("#d8d1c0", ACCENT_SOFT))
LOGO_INK = _data_uri(_logo_svg("#1a1917", ACCENT))

# centered layout keeps the content column constrained on any monitor width,
# without fighting Streamlit's container classes.
st.set_page_config(page_title="deep-method-critic · CPR Phase II", page_icon="🜛", layout="centered")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
    :root {{
      --cream:#fbfaf8; --paper:#ffffff; --ink:#1a1917; --ink2:#413b31; --ink3:#6b655a;
      --line:#e7e2d6; --beige:#f1ebde; --sidebar:#171614; --sidebar-ink:#e9e4d8; --sidebar-ink3:#9c968a;
      --accent:{ACCENT}; --accent-hover:{ACCENT_HOVER};
    }}
    html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; color:var(--ink2); }}
    code, pre, .mono {{ font-family:'DM Mono',monospace; }}
    .stApp {{ background:var(--cream); }}
    .block-container {{ padding-top:3rem !important; padding-bottom:4rem; }}

    section[data-testid="stSidebar"] {{ background:var(--sidebar); }}
    section[data-testid="stSidebar"] * {{ color:var(--sidebar-ink) !important; }}
    section[data-testid="stSidebar"] hr {{ margin:0.6rem 0; border-color:#2b2925; }}
    .brand {{ text-align:center; padding:2px 0 4px 0; }}
    .brand img {{ width:66px; height:66px; }}
    .brand-word {{ font-weight:700; font-size:1.55rem; letter-spacing:6px; margin-top:6px; color:#f3efe4 !important; }}
    .brand-phase {{ font-size:0.68rem; letter-spacing:4px; color:var(--accent) !important; font-weight:600; -webkit-text-fill-color:var(--accent); }}
    .brand-rule {{ height:2px; background:linear-gradient(90deg,transparent,var(--accent),transparent); margin:10px 6px 4px 6px; }}
    .side-frame {{ font-size:0.78rem; color:var(--sidebar-ink3) !important; text-align:center; }}
    .side-h {{ font-size:0.70rem; letter-spacing:2px; text-transform:uppercase; color:var(--sidebar-ink3) !important; margin:6px 0 0 0; font-weight:600; }}

    .hdr {{ display:flex; align-items:center; gap:14px; margin-bottom:2px; }}
    .hdr img {{ width:40px; height:40px; flex:0 0 auto; }}
    .dmc-title {{ font-weight:700; font-size:1.7rem; color:var(--ink); letter-spacing:-0.5px; line-height:1.15; }}
    .dmc-sub {{ color:var(--ink3); font-size:0.92rem; line-height:1.3; }}
    .frame-badge {{ margin-left:auto; align-self:center; background:var(--accent); color:#fff; font-weight:600; font-size:0.72rem; padding:4px 11px; border-radius:999px; white-space:nowrap; }}
    .accentbar {{ height:4px; background:linear-gradient(90deg,var(--accent),transparent); border-radius:3px; margin:12px 0 2px 0; }}

    .sec {{ display:flex; align-items:center; gap:9px; font-weight:700; font-size:1.05rem; color:var(--ink); margin:2px 0 8px 0; }}
    .sec::before {{ content:""; width:4px; height:16px; background:var(--accent); border-radius:2px; display:inline-block; }}

    .sevstrip {{ display:flex; gap:9px; margin:2px 0 4px 0; }}
    .sevcell {{ flex:1; background:var(--paper); border:1px solid var(--line); border-radius:11px; padding:10px 6px 9px 6px; text-align:center; }}
    .sevcell .n {{ font-size:1.5rem; font-weight:700; line-height:1; font-family:'DM Mono',monospace; }}
    .sevcell .l {{ font-size:0.66rem; letter-spacing:1px; text-transform:uppercase; color:var(--ink3); margin-top:5px; }}
    .sevcell .u {{ height:3px; width:22px; margin:7px auto 0 auto; border-radius:2px; }}

    .card {{ background:var(--paper); border:1px solid var(--line); border-left:5px solid var(--accent); border-radius:12px; padding:14px 16px; margin-bottom:11px; box-shadow:0 1px 2px rgba(26,25,23,0.03); }}
    .chip {{ display:inline-block; padding:3px 10px; border-radius:999px; color:#fff; font-family:'DM Mono',monospace; font-size:0.68rem; font-weight:500; letter-spacing:0.5px; }}
    .rid {{ font-family:'DM Mono',monospace; font-size:0.71rem; color:#9a9488; margin-left:8px; }}
    .ct-title {{ font-weight:700; font-size:1.0rem; color:var(--ink); margin:8px 0 4px 0; }}
    .ct-detail {{ color:var(--ink2); font-size:0.92rem; line-height:1.55; }}
    .ct-ev {{ color:#9a9488; font-size:0.78rem; font-family:'DM Mono',monospace; margin-top:7px; }}
    .ct-fix {{ color:var(--accent); font-size:0.88rem; margin-top:8px; font-weight:500; }}

    .step {{ background:#fdfcf9; border:1px solid var(--line); border-radius:12px; padding:12px 16px; margin-bottom:10px; }}
    .step-idx {{ font-family:'DM Mono',monospace; color:var(--accent); font-weight:600; }}
    .step-concern {{ color:var(--ink3); font-size:0.84rem; }}
    .vchip {{ display:inline-block; padding:2px 9px; border-radius:999px; color:#fff; font-family:'DM Mono',monospace; font-size:0.66rem; margin-left:8px; }}
    .legend {{ font-size:0.77rem; color:var(--ink3); margin:2px 0 10px 0; }}
    .legend .vchip {{ margin-left:0; margin-right:6px; }}

    .stTextInput input, .stTextArea textarea {{ background:var(--beige) !important; border-radius:8px !important; }}
    .stTextInput input:focus, .stTextArea textarea:focus {{ border-color:var(--accent) !important; box-shadow:0 0 0 1px var(--accent) !important; }}
    .stButton>button, .stDownloadButton>button, .stFormSubmitButton>button {{ background:var(--accent); color:#fff; border:none; border-radius:9px; font-weight:600; }}
    .stButton>button:hover, .stDownloadButton>button:hover, .stFormSubmitButton>button:hover {{ background:var(--accent-hover); color:#fff; }}
    .stButton>button[kind="secondary"] {{ background:var(--beige); color:var(--ink2); border:1px solid var(--line); }}
    .stButton>button[kind="secondary"]:hover {{ background:#e9e2d3; color:var(--ink); }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- form state ------------------------------------------------------------
FIELDS = ["f_title", "f_rqs", "f_method", "f_size", "f_sampling", "f_recruit",
          "f_data", "f_analysis", "f_claims", "f_instruments", "f_notes"]
for k in FIELDS:
    st.session_state.setdefault(k, "")
st.session_state.setdefault("f_json", "")

EXAMPLE = {
    "f_title": "Do users prefer the redesigned checkout?",
    "f_rqs": "Why do users abandon the checkout?\nHow do users feel about the new flow?",
    "f_method": "Unmoderated survey with a satisfaction rating",
    "f_size": "8",
    "f_sampling": "convenience sample from our mailing list",
    "f_recruit": "existing customers only",
    "f_data": "self-report survey",
    "f_analysis": "",
    "f_claims": "Most users prefer the new checkout.\nThe redesign improves conversion.",
    "f_instruments": "Don't you find the new checkout easier to use?",
    "f_notes": "Evaluating our own prototype.",
}


def _lines(s: str) -> list[str]:
    return [ln.strip() for ln in (s or "").splitlines() if ln.strip()]


def _parse_size(s: str):
    s = (s or "").strip()
    return int(s) if s.isdigit() else None


def _design_from_state() -> StudyDesign:
    return StudyDesign(
        title=st.session_state.f_title.strip() or "Untitled study",
        research_questions=_lines(st.session_state.f_rqs),
        method=st.session_state.f_method.strip(),
        sample_size=_parse_size(st.session_state.f_size),
        sampling_strategy=st.session_state.f_sampling.strip(),
        recruitment=st.session_state.f_recruit.strip(),
        data_collection=st.session_state.f_data.strip(),
        analysis_approach=st.session_state.f_analysis.strip(),
        claims=_lines(st.session_state.f_claims),
        instruments=_lines(st.session_state.f_instruments),
        notes=st.session_state.f_notes.strip(),
    )


def _fill_from_design(dd: StudyDesign) -> None:
    st.session_state.f_title = dd.title
    st.session_state.f_rqs = "\n".join(dd.research_questions)
    st.session_state.f_method = dd.method
    st.session_state.f_size = "" if dd.sample_size is None else str(dd.sample_size)
    st.session_state.f_sampling = dd.sampling_strategy
    st.session_state.f_recruit = dd.recruitment
    st.session_state.f_data = dd.data_collection
    st.session_state.f_analysis = dd.analysis_approach
    st.session_state.f_claims = "\n".join(dd.claims)
    st.session_state.f_instruments = "\n".join(dd.instruments)
    st.session_state.f_notes = dd.notes


def _fill_from_design_dict(d: dict) -> None:
    _fill_from_design(StudyDesign.from_dict(d))


# --- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""<div class="brand">
        <img src="{LOGO_LIGHT}" alt="CPR"/>
        <div class="brand-word">CPR</div>
        <div class="brand-phase">PHASE&nbsp;II</div>
        <div class="brand-rule"></div>
        <div class="side-frame">Frame A · Test-Time Deliberation</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.write("A methodological linter with an optional model layer. It surfaces concerns for you to weigh. It never issues a verdict.")
    st.divider()
    st.markdown('<div class="side-h">Model layer (optional)</div>', unsafe_allow_html=True)
    use_llm = st.toggle("Enable the model critique", value=False,
                        help="Runs a reasoning model to produce a step-by-step critique on top of the deterministic findings. Requires a litellm backend and an API key. Off by default; the findings work without it.")
    model = resolve_model(None)
    effort = resolve_effort(None)
    api_key = ""
    if use_llm:
        model = st.text_input("Model (litellm)", value=model, help="Any litellm-routable model. A reasoning model is recommended.")
        effort = st.selectbox("Reasoning effort", EFFORTS, index=EFFORTS.index(effort),
                              help="Sent only to reasoning-capable models; litellm maps it to each provider's setting.")
        api_key = st.text_input("OpenAI API key (optional)", value="", type="password", help="Sets OPENAI_API_KEY for this session. For other providers set their env var before launching.")
        if not backend_available():
            st.warning("litellm is not importable. Install it to use the model layer.")
    verify = st.toggle("Verification-chain mode", value=True, disabled=not use_llm,
                       help="The engine grades each critique step against the deterministic findings. Only meaningful when the model layer is on.")
    if not use_llm:
        st.caption("Inactive: turn the model layer on to grade its critique.")
    st.divider()
    st.caption(f"paradigm · {AI_PARADIGM}")
    st.caption("Produces no synthetic data — no Provenance Hash.")


# --- header ----------------------------------------------------------------
st.markdown(
    f"""<div class="hdr">
      <img src="{LOGO_INK}" alt="mark"/>
      <div>
        <div class="dmc-title">deep-method-critic</div>
        <div class="dmc-sub">Critique a study design before you run it.</div>
      </div>
      <span class="frame-badge">Frame A</span>
    </div>
    <div class="accentbar"></div>""",
    unsafe_allow_html=True,
)

with st.expander("How to read this", expanded=False):
    st.markdown(
        "- **Deterministic findings** come from a rule-based linter that runs with no model. Same design in, same findings out, every time.\n"
        "- **Model critique** (optional) is a reasoning model's written, step-by-step critique of the design. Each step is a justification the model writes as part of its answer, not a record of its internal reasoning. The critique is the product, not a score.\n"
        "- **Verification chips** are the engine's judgement, not the model's: each critique step is checked against the findings "
        "(<span class='vchip' style='background:#3f7d5a'>verified</span> anchored to a real finding · "
        "<span class='vchip' style='background:#4f3d8f'>extends</span> a concern the linter missed · "
        "<span class='vchip' style='background:#a3402f'>unverified</span> claims an anchor that did not fire).",
        unsafe_allow_html=True,
    )

# --- input panel -----------------------------------------------------------
with st.container(border=True):
    st.markdown('<div class="sec">Study design</div>', unsafe_allow_html=True)

    with st.expander("Start from a file or JSON", expanded=False):
        up = st.file_uploader("Load a design file (JSON or YAML)", type=["json", "yaml", "yml"],
                              help="Upload your own study-design file. It fills the form below. Parsing is local.")
        if up is not None:
            fid = (up.name, up.size)
            if st.session_state.get("_last_upload") != fid:
                try:
                    _fill_from_design(parse_design(up.getvalue().decode("utf-8"),
                                                   suffix=os.path.splitext(up.name)[1].lower()))
                    st.session_state["_last_upload"] = fid
                    st.success(f"Loaded {up.name}. Review the fields, then press Critique design.")
                except Exception as exc:
                    st.error(f"Could not read {up.name}: {exc}")
        st.markdown("<div style='color:#9a9488;font-size:0.8rem;margin:6px 0'>— or paste JSON —</div>", unsafe_allow_html=True)
        st.text_area("JSON", key="f_json", height=140, label_visibility="collapsed",
                     placeholder='{ "title": "...", "research_questions": ["..."] }')
        if st.button("Fill form from JSON", use_container_width=True):
            try:
                _fill_from_design_dict(json.loads(st.session_state.f_json))
                st.success("Form filled. Review the fields, then press Critique design.")
            except Exception as exc:
                st.error(f"Could not parse JSON: {exc}")

    if st.button("Load example", use_container_width=True):
        for k, v in EXAMPLE.items():
            st.session_state[k] = v

    with st.form("design_form"):
        st.text_input("Title", key="f_title", placeholder="A short name for the study")
        st.text_area("Research questions (one per line)", key="f_rqs", height=80,
                     placeholder="Why do users abandon the checkout?")
        c1, c2 = st.columns(2)
        c1.text_input("Method", key="f_method", placeholder="e.g. moderated usability test")
        c2.text_input("Sample size", key="f_size", placeholder="e.g. 8 (blank if unspecified)")
        c3, c4 = st.columns(2)
        c3.text_input("Sampling strategy", key="f_sampling", placeholder="e.g. purposive, convenience")
        c4.text_input("Recruitment", key="f_recruit", placeholder="who, and from where")
        c5, c6 = st.columns(2)
        c5.text_input("Data collection", key="f_data", placeholder="e.g. survey, observation")
        c6.text_input("Analysis approach", key="f_analysis", placeholder="e.g. thematic analysis")
        st.text_area("Claims you intend to make (one per line)", key="f_claims", height=80,
                     placeholder="Most users prefer the new checkout.")
        st.text_area("Instruments / guide items (one per line)", key="f_instruments", height=80,
                     placeholder="Walk me through how you would...")
        st.text_area("Notes", key="f_notes", height=68, placeholder="anything else about the design")
        submitted = st.form_submit_button("Critique design", type="primary", use_container_width=True)

if submitted:
    st.session_state["design"] = _design_from_state()
    st.session_state["has_run"] = True
    st.session_state.pop("delib_cache", None)

# --- results ---------------------------------------------------------------
if not st.session_state.get("has_run"):
    st.caption("Findings will appear here after you press Critique design.")
else:
    design = st.session_state["design"]
    items = run_critique(design)

    steps = []
    llm_used = False
    if use_llm:
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        sig = json.dumps(design.to_dict(), sort_keys=True) + "|" + model + "|" + effort
        cache = st.session_state.setdefault("delib_cache", {})
        if sig not in cache:
            with st.spinner("Deliberating…"):
                cache[sig] = deliberate(design, items, model=model, effort=effort)
        res = cache[sig]
        llm_used = bool(res.steps)
        steps = [replace(s) for s in res.steps]
        if verify:
            verify_deliberation(steps, items)
        if res.note:
            st.warning(f"{res.note}. The deterministic findings below are unaffected.")

    report = CritiqueReport(design=design, items=items, deliberation=steps,
                            llm_used=llm_used, verify_mode=verify and use_llm)
    if use_llm:
        report.model, report.effort, report.usage, report.model_note = res.model, res.effort, res.usage, res.note
    bs = report.summary()["by_severity"]

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    cells = "".join(
        f'<div class="sevcell"><div class="n" style="color:{SEV_COLOR[sev]}">{bs[sev.value]}</div>'
        f'<div class="l">{sev.value}</div><div class="u" style="background:{SEV_COLOR[sev]}"></div></div>'
        for sev in (Severity.CRITICAL, Severity.MAJOR, Severity.MINOR, Severity.INFO)
    )
    st.markdown(f'<div class="sevstrip">{cells}</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec">Deterministic findings</div>', unsafe_allow_html=True)
    if not items:
        st.success("No deterministic issues flagged. If the model layer is on, review its critique below.")
    for it in items:
        color = SEV_COLOR[it.severity]
        st.markdown(
            f"""<div class="card" style="border-left-color:{color}">
            <span class="chip" style="background:{color}">{it.severity.chip}</span>
            <span class="rid">{it.rule_id} · {it.dimension}</span>
            <div class="ct-title">{it.title}</div>
            <div class="ct-detail">{it.detail}</div>
            {f'<div class="ct-ev">evidence: {it.evidence}</div>' if it.evidence else ''}
            {f'<div class="ct-fix">→ {it.recommendation}</div>' if it.recommendation else ''}
            </div>""",
            unsafe_allow_html=True,
        )

    if steps:
        st.markdown('<div class="sec">Model critique</div>', unsafe_allow_html=True)
        if report.verify_mode:
            st.markdown(
                "<div class='legend'>Engine verification: "
                "<span class='vchip' style='background:#3f7d5a'>verified</span>"
                "<span class='vchip' style='background:#4f3d8f'>extends</span>"
                "<span class='vchip' style='background:#a3402f'>unverified</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("The model's written rationale, not a record of its internal reasoning. Turn on verification-chain mode to grade each step.")
        for step in steps:
            vtag = ""
            if report.verify_mode:
                vc = VERIFY_COLOR.get(step.verification, "#8a8375")
                label = step.verification + (f" · {step.anchored_to}" if step.anchored_to else "")
                vtag = f'<span class="vchip" style="background:{vc}">{label}</span>'
            concern = f'<span class="step-concern"> · {step.concern}</span>' if step.concern else ''
            st.markdown(
                f"""<div class="step"><span class="step-idx">{step.index}</span>{concern}{vtag}
                <div class="ct-detail" style="margin-top:6px">{step.thought}</div></div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    st.download_button("Export critique (cpr.dmc.export/1)",
                       data=json.dumps(report.to_export(), indent=2),
                       file_name="dmc_critique.json", mime="application/json", use_container_width=True)
    st.caption("These are surfaced concerns for the researcher to weigh, not a verdict. The human is the epistemic ground.")
