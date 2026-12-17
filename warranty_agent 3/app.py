"""Streamlit screen: analyse a warranty claim through all seven agents and see every step.

The LLM is always tried first. Only if the LLM service cannot be reached (network down,
timeout) the same claim is analysed again with the rule-based engine, and the screen says so.

Run:  streamlit run app.py
"""
import html
import json
import re
import os
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import config
import vectordb
import agent7_trend
from graph import NODE, STEPS, build_graph, read_claim_file

st.set_page_config(page_title="Warranty Intelligence", layout="wide")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
.stApp {
  --ink:#101828; --muted:#667085; --line:#E3E8EF; --blue:#1F4FD8;
  --type:"Inter","Segoe UI","Helvetica Neue",Arial,sans-serif;
  font:14px/1.5 var(--type); font-variant-numeric:tabular-nums;
}
.stApp :is(p, label, button, input, a, h1, h2, h3, table, small) {
  font-family:var(--type); font-variant-numeric:tabular-nums;
}
.stApp p, .stApp button, .stApp label, .stApp table {font-size:14px}
#MainMenu, footer, [data-testid="stDecoration"], .stAppDeployButton {display:none}
[data-testid="stHeader"] {background:transparent; height:2.75rem}
.stMainBlockContainer {max-width:1280px; padding:48px 32px 64px}
.stMainBlockContainer [data-testid="stVerticalBlock"]:has(> div h1):not([class*="st-key-"]) {gap:24px}
.stApp h1 {font-size:28px; font-weight:600; padding:0 0 4px; line-height:1.3}
.stApp :is(h2,h3) {font-size:18px; font-weight:600; padding:0; line-height:1.4}
.stApp .muted {
  font-size:12px; color:var(--muted); line-height:1.6; opacity:1;
}
[data-testid="stSidebar"] {background:#0B1F3A; color:#E6ECF5}
[data-testid="stSidebar"] :is(a,p,button,svg) {color:#E6ECF5}
[data-testid="stSidebarUserContent"] {padding:0 16px 20px}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]:has(.brand):has(.policy) {
  min-height:calc(100dvh - 124px); gap:6px;
}
.brand {font-size:18px; font-weight:600; margin:0 10px 22px}
.brand small, .policy {display:block; font-size:12px; color:#AEBED4; font-weight:400}
.brand small {margin-top:4px}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]:has(.brand) > :has(.policy) {margin-top:auto}
.policy {border-top:1px solid #314661; padding:16px 10px 0; margin-top:28px}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"], [data-testid="stSidebar"] .stPageLink a {
  border-left:3px solid transparent; border-radius:6px; padding:10px 12px;
}
[data-testid="stSidebar"] .stPageLink a:hover {background:rgba(255,255,255,0.05)}
[data-testid="stSidebar"] .st-key-current a {
  background:rgba(255,255,255,0.08); border-left-color:#4C8DFF;
}
.st-key-current p {font-weight:600}
.panel, .stApp [class*="st-key-panel_"] {
  background:#FFFFFF; border:1px solid var(--line); border-radius:10px;
  padding:22px; box-shadow:0 1px 2px rgba(16,24,40,0.05); overflow-wrap:anywhere;
}
.stApp .st-key-panel_menu {padding:8px}
.st-key-panel_menu [role="radiogroup"] {gap:3px}
.st-key-panel_menu label[data-baseweb="radio"] {
  width:100%; padding:10px; margin:0; border-left:3px solid transparent; border-radius:6px;
}
.st-key-panel_menu label[data-baseweb="radio"] > div:first-child {
  position:absolute; width:1px; height:1px; clip-path:inset(50%); overflow:hidden;
}
.st-key-panel_menu label[data-baseweb="radio"] > div:last-child {padding:0}
.st-key-panel_menu label:hover {background:#F4F6F9}
.st-key-panel_menu label:has(input:checked) {background:#EAF1FF; border-left-color:var(--blue)}
.st-key-panel_menu label:has(input:checked) p {color:var(--blue); font-weight:600}
.stApp button[kind^="secondary"], .stApp button[kind^="primary"] {
  min-height:40px; border-radius:8px; font-weight:500; background:white;
  border:1px solid var(--line); color:var(--ink);
}
.stApp button[kind^="primary"] {background:var(--blue); color:white; border-color:var(--blue)}
.stApp button[kind^="primary"]:enabled:hover {background:#1A44BC}
.stApp button[kind^="primary"]:disabled {background:#475467; border-color:#475467; opacity:1}
.stApp button[kind^="secondary"]:enabled:hover {border-color:var(--blue); color:var(--blue)}
.stApp :is(button,a,summary,input):focus-visible, .st-key-panel_menu label:has(input:focus-visible) {
  outline:3px solid #4C8DFF; outline-offset:2px;
}
.stApp [data-testid="stFileUploaderDropzone"] {background:#F8FAFC; border:1px dashed #B7C4D8; border-radius:8px}
.stApp [data-testid="stExpander"] details {border-color:var(--line); background:#FAFBFD}
.empty {text-align:center; padding:48px 20px}
.empty svg {color:#667085; margin-bottom:12px}
.empty .muted {margin-top:6px; font-size:14px}
.success {--fg:#1E7B4F; --bg:#E7F5EE}
.warning {--fg:#B54708; --bg:#FEF0C7}
.danger {--fg:#B42318; --bg:#FEE4E2}
.info {--fg:#175CD3; --bg:#EAF1FF}
.neutral {--fg:#475467; --bg:#F2F4F7}
.chip, .notice {background:var(--bg); color:var(--fg); overflow-wrap:anywhere}
.chip {display:inline-block; padding:3px 9px; border-radius:20px; font:600 12px/1.5 var(--type); vertical-align:middle}
.notice {border-left:4px solid var(--fg); border-radius:8px; padding:14px 18px; font-size:14px}
.notice pre {font-size:12px; color:var(--ink); background:#FFFFFF; white-space:pre-wrap; margin:8px 0; padding:12px}
.summary {display:flex; flex-wrap:wrap; justify-content:space-between; gap:14px}
.summary > div:first-child {flex:1 1 320px}
.verdict {display:flex; gap:12px; align-items:center; margin-top:10px; flex-wrap:wrap}
.verdict .chip {font-size:18px; padding:5px 14px}
.verdict span:last-child {flex:1 1 180px}
.kpi {min-height:116px; padding:18px}
.kpi strong {display:block; font-size:24px; line-height:1.25; font-weight:600; margin-top:6px}
.dot {display:inline-block; background:var(--fg); width:10px; height:10px; border-radius:50%; margin-right:8px}
.stHorizontalBlock:has(.kpi) > .stColumn {display:flex; align-items:stretch}
.stColumn:has(.kpi) :is(.stVerticalBlock,.stElementContainer,.stMarkdown,[data-testid="stMarkdownContainer"],.kpi) {height:100%}
.stApp .reasons {padding-left:20px; margin:0}
.stApp .reasons li {font-size:14px; padding:4px 0}
.grid {overflow:auto; max-height:460px}
.stApp .grid table {width:100%; border-collapse:collapse}
.stApp .grid :is(th,td) {text-align:left; border:0; border-bottom:1px solid var(--line); padding:12px; vertical-align:middle}
.grid td:first-child, .grid .chip {overflow-wrap:normal; white-space:nowrap}
.stApp .grid th {font-size:12px; background:#F8FAFC; color:#475467; position:sticky; top:0}
@media (max-width:1350px) {
  .stMainBlockContainer {padding-inline:20px}
  .stApp [class*="st-key-panel_"] {padding:16px}
  .stApp .st-key-panel_menu {padding:6px}
  .kpi {padding:14px; min-height:128px}
  .stApp .grid :is(th,td) {padding:10px 7px}
}
@media (min-width:641px) and (max-width:1150px) {
  .stHorizontalBlock > .stColumn:has(.st-key-panel_menu) {min-width:165px}
  .stHorizontalBlock > .stColumn:has(.st-key-panel_detail) {flex:1; min-width:0}
}
</style>
"""

st.markdown(STYLE, unsafe_allow_html=True)

STEP_KEYS = {
    "ingestion": "claim",
    "retrieval": "retrieval",
    "diagnosis": "diagnosis",
    "trend": "trend",
    "assessment": "assessment",
    "recommendation": "recommendation",
    "explanation": "explanation",
}
STEP_TITLES = {
    "ingestion": "1. Ingestion",
    "retrieval": "2. Retrieval",
    "diagnosis": "3. Diagnosis",
    "trend": "4. Trend",
    "assessment": "5. Confidence + risk",
    "recommendation": "6. Recommendation",
    "explanation": "7. Explainability",
}
STEP_JOBS = {
    "ingestion": "Reading claim document",
    "retrieval": "Finding similar claims and bulletins",
    "diagnosis": "Ranking likely root causes",
    "trend": "Checking claim volume trend",
    "assessment": "Scoring confidence and risk",
    "recommendation": "Making the recommendation",
    "explanation": "Writing the explanation",
}
NODE_TO_STEP = {node: step for step, node in NODE.items()}


# ---------------------------------------------------------------- helpers
def llm_ready():
    """Is the LLM chosen in .env usable? Only checks the settings, makes no call."""
    if config.LLM_PROVIDER == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY")), "ANTHROPIC_API_KEY"
    if config.LLM_PROVIDER == "openai":
        return bool(os.getenv("OPENAI_API_KEY") and config.LLM_MODEL), "OPENAI_API_KEY and LLM_MODEL"
    return False, "a supported LLM_PROVIDER"


@st.cache_resource(show_spinner=False)
def prepare_knowledge_base():
    """Load the embedding model and build (or reuse) the vector index once per server start."""
    config.MODES["embeddings"] = "minilm"
    claims, tsbs, parts = vectordb.load_data()
    claim_index, tsb_index = vectordb.index_all()
    return {"claims": len(claims), "tsbs": len(tsbs), "parts": len(parts),
            "indexed": claim_index.count() + tsb_index.count()}


def is_network_error(error):
    """True if the error (or what caused it) means the LLM service could not be reached."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        name = type(error).__name__
        if isinstance(error, (ConnectionError, TimeoutError)) or "Connect" in name or "Timeout" in name:
            return True
        error = error.__cause__ or error.__context__
    return False


def run_pipeline(raw_text, status_box=None):
    """Run the LangGraph pipeline one agent at a time so each step can be shown live.
    Returns (state, timings, error). error is (step, message, exception) if an agent failed."""
    state, timings = {"raw_text": raw_text}, {}
    finished = []
    start = last = time.perf_counter()
    try:
        for update in build_graph().stream({"raw_text": raw_text}, stream_mode="updates"):
            for node, values in update.items():
                step = NODE_TO_STEP.get(node, node)
                now = time.perf_counter()
                timings[step] = round(now - last, 2)
                last = now
                state.update(values or {})
                finished.append(step)
                if status_box is not None:
                    status_box.write(f"**{STEP_JOBS[step]}** - complete ({timings[step]:.2f} s)")
        error = None
    except Exception as exc:
        # The agents do not hide errors, so show which one stopped and why
        failed = next((name for name, _ in STEPS if name not in finished), "pipeline")
        error = (failed, f"{type(exc).__name__}: {exc}", exc)
        if status_box is not None:
            status_box.write(f"**{STEP_TITLES.get(failed, failed)}** failed")
    timings["total"] = round(time.perf_counter() - start, 2)
    return state, timings, error


def analyse_claim(raw_text, status_box=None):
    """LLM first. If the LLM service is unreachable, analyse again with the rule-based engine.
    Returns (state, timings, error, engine)."""
    config.MODES["embeddings"] = "minilm"
    config.MODES["use_llm"] = True
    state, timings, error = run_pipeline(raw_text, status_box)
    if error and is_network_error(error[2]):
        if status_box is not None:
            status_box.write("The LLM service could not be reached. Analysing again with the rule-based engine.")
        config.MODES["use_llm"] = False
        try:
            state, timings, error = run_pipeline(raw_text, status_box)
        finally:
            config.MODES["use_llm"] = True
        return state, timings, error, "rules"
    return state, timings, error, "llm"


KINDS = {
    "APPROVE": "success", "REJECT": "danger", "ESCALATE": "warning",
    "HIGH": "danger", "MEDIUM": "warning", "LOW": "success",
    "STRONG": "success", "MODERATE": "warning", "WEAK": "danger",
    "RISING": "warning", "EMERGING": "warning", "FALLING": "success",
    "IN": "success", "OUT": "danger",
}
COVERAGE = {"IN": "In warranty", "OUT": "Out of warranty"}
LABELS = {"claim_id": "Claim ID", "tsb_id": "TSB ID", "vin": "VIN", "dtc_codes": "DTC codes",
          "label": "Trend", "mileage_km": "Mileage (km)", "warranty_km": "Warranty (km)",
          "unit_cost_inr": "Unit cost (INR)", "claim_cost_inr": "Claim cost (INR)",
          "recent_claims": "Last 6 months", "previous_claims": "Previous 6 months"}


def esc(value):
    """Escape text and attribute values at the HTML boundary."""
    return html.escape(str(value), quote=True)


def render(markup):
    """Render trusted markup with escaped content."""
    st.markdown(markup, unsafe_allow_html=True)


def label(key):
    """Turn field names into readable labels while preserving acronyms."""
    return LABELS.get(key, key.replace("_", " ").capitalize())


def sentence(text):
    """Polish generated sentences without changing identifiers."""
    text = re.sub(r"\b(STRONG|WEAK|MODERATE|LOW|HIGH|MEDIUM|STABLE|RISING|EMERGING|UNKNOWN|INSUFFICIENT DATA)\b",
                  lambda match: match.group().lower(), str(text))
    return text[:1].upper() + text[1:]


def caption(text):
    """Use the same muted colour for all supporting text."""
    render(f'<div class="muted">{esc(text)}</div>')


def header(title, subtitle):
    """Keep page titles and descriptions together."""
    render(f'<h1>{esc(title)}</h1><div class="muted">{esc(subtitle)}</div>')


def card(key, title=None, count=None):
    """Group native widgets in a styled container with an optional count."""
    panel = st.container(key=f"panel_{key}")
    if title:
        badge = chip(count) if count is not None else ""
        panel.markdown(f"<h2>{esc(title)} {badge}</h2>", unsafe_allow_html=True)
    return panel


def chip(text, kind="neutral"):
    """Render a compact semantic badge."""
    return f'<span class="chip {esc(kind)}">{esc(text)}</span>'


def status(value):
    """Apply the same colour mapping across pages."""
    return chip(COVERAGE.get(value, value.capitalize()), KINDS.get(value, "neutral"))


def notice(kind, title, text="", hint=""):
    """Keep technical errors readable and separate from guidance."""
    message = f"<pre>{esc(text)}</pre>" if text else ""
    render(f'<div class="notice {esc(kind)}" role="alert"><strong>{esc(title)}</strong>'
           f'{message}<div>{esc(hint)}</div></div>')


def kpi_card(title, value, dot=None):
    """Render a wrapping value with an optional risk indicator."""
    marker = f'<span class="dot {esc(dot)}"></span>' if dot else ""
    render(f'<div class="panel kpi"><div class="muted">{esc(title)}</div>'
           f'<strong>{marker}{esc(value)}</strong></div>')


def kpis(*items):
    """Lay out equal-width summary cards."""
    for col, item in zip(st.columns(len(items)), items):
        with col:
            kpi_card(*item)


def show_table(rows, columns=None):
    """Use native, sortable dataframes with readable column headings."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        caption("No matching records.")
        return
    if columns:
        frame = frame[[c for c in columns if c in frame.columns]]
    settings = {key: st.column_config.Column(label(key), width="content") for key in frame}
    for key in ("score", "similarity"):
        if key in frame:
            # Retrieval bonuses can push the ranking score above one.
            high = max(1, frame[key].max())
            settings[key] = st.column_config.ProgressColumn(
                label(key), min_value=min(0, frame[key].min()), max_value=float(high),
                format="%.2f", width="small")
    st.dataframe(frame, column_config=settings, hide_index=True, width="stretch")


def status_table(rows, columns, badge):
    """Display a scrollable table with semantic chips in one column."""
    headings = "".join(f"<th scope='col'>{esc(label(c))}</th>" for c in columns)
    body = []
    for row in rows:
        cells = [status(row[c]) if c == badge else esc(row[c]) for c in columns]
        body.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    render(f'<div class="grid" tabindex="0"><table><thead><tr>{headings}</tr></thead>'
           f'<tbody>{"".join(body)}</tbody></table></div>')


def evidence(title, ids):
    """Separate supporting identifiers from narrative text."""
    render(f'<strong>{esc(title)}</strong> ' + (" ".join(chip(i) for i in ids) or "None"))


def show_ingestion(state):
    """List the fields extracted from the uploaded document."""
    rows = [{"field": label(name), "value": ", ".join(map(str, value)) if isinstance(value, list)
             else str(value) if value is not None else "", "status": "Found" if value else "Missing"}
            for name, value in state["claim"].items()]
    show_table(rows)
    if state.get("missing_fields"):
        notice("danger", "Required fields missing", ", ".join(map(label, state["missing_fields"])))
    for warning in state.get("ingestion_warnings", []):
        notice("warning", warning)


def show_retrieval(state):
    """Show ranked records and matching part details."""
    result = state["retrieval"]
    st.markdown("**Similar past claims**")
    show_table(result["claims"], ["claim_id", "score", "similarity", "model", "part_number", "complaint",
                                  "technician_finding", "dtc_codes", "root_cause", "claim_status"])
    st.markdown("**Technical service bulletins**")
    show_table(result["tsbs"], ["tsb_id", "score", "similarity", "title", "part_number", "root_cause", "action"])
    st.markdown("**Part details**")
    if result["part"]:
        show_table([result["part"]])
    else:
        notice("warning", "This part number is missing from the parts list.")
    caption("The score combines semantic similarity with bonuses for matching part, DTC and model.")


def show_diagnosis(state):
    """Pair each cause with its supporting evidence."""
    diagnosis = state["diagnosis"]
    if not diagnosis["causes"]:
        notice("warning", "The available evidence does not support a root cause.")
    for number, cause in enumerate(diagnosis["causes"], 1):
        render(f'<strong>{esc(number)}. {esc(cause["root_cause"])}</strong>')
        render(f'<p>{esc(cause["explanation"])}</p>')
        evidence("Evidence", cause["evidence_ids"])
        if cause.get("llm_confidence") is not None:
            caption(f"LLM confidence estimate: {cause['llm_confidence']}%")
    for warning in diagnosis["warnings"]:
        notice("warning", warning)


def show_trend(state):
    """Compare the two six-month periods."""
    trend = state["trend"]
    render(status(trend["label"]))
    ratio = trend["ratio"]
    kpis(("Last 6 months", trend["recent_claims"]), ("Previous 6 months", trend["previous_claims"]),
         ("Volume ratio", f"{ratio:.1f}x" if ratio is not None else "N/A"))
    render(f'<p>{esc(sentence(trend["summary"]))}</p>')
    if trend["suggested_actions"]:
        notice("info", "Suggested actions", hint=", ".join(trend["suggested_actions"]))
    caption("Claim volume, not failure rate")


def show_assessment(state):
    """Break down confidence and individual risk factors."""
    data = state["assessment"]
    render(f'Evidence {status(data["evidence_strength"])} &nbsp; Overall risk {status(data["overall_risk"])}')
    st.progress(data["confidence"] / 100, text=f"Confidence in the leading cause: {data['confidence']}%")
    st.markdown("**Confidence points**")
    show_table(data["confidence_factors"], ["factor", "matches", "points", "out_of"])
    st.markdown("**Risk factors**")
    rows = [dict(row, factor=label(row["factor"]), reason=sentence(row["reason"])) for row in data["risk_table"]]
    status_table(rows, ["factor", "level", "reason"], "level")
    caption(f"Linked root cause: {data['linked_root_cause'] or 'Unknown'}. "
               "Confidence measures matching evidence, not probability.")


def show_recommendation(state):
    """Present decision reasons and review requirements."""
    rec = state["recommendation"]
    render(status(rec["decision"]))
    reasons = "".join(f"<li>{esc(sentence(reason))}</li>" for reason in rec["reasons"])
    render(f'<ul class="reasons">{reasons}</ul>')
    review = chip("Needs human sign-off", "warning") if rec["needs_human_signoff"] else ""
    render(f'{status(rec["coverage"])} {review}')


def show_explanation(state):
    """Show the rationale, match counts and supporting IDs."""
    explanation = state["explanation"]
    facts = explanation["facts"]
    render(f'<p>{esc(sentence(explanation["why"]))}</p>')
    caption(f"Written by {explanation['written_by']}")
    counts = facts["counts"]
    kpis(("Same part", counts["same_part"]), ("Same symptom", counts["same_symptom"]),
         ("Same technician finding", counts["same_technician_finding"]), ("Same DTC", counts["same_dtc"]))
    evidence(f"Supporting claims ({facts['total_supporting_claims']})", facts["supporting_claim_ids"])
    evidence("Relevant bulletins", facts["tsb_ids"])
    for warning in explanation["warnings"]:
        notice("warning", warning)


SHOW = {"ingestion": show_ingestion, "retrieval": show_retrieval, "diagnosis": show_diagnosis,
        "trend": show_trend, "assessment": show_assessment, "recommendation": show_recommendation,
        "explanation": show_explanation}


def show_summary(state, engine, total):
    """Combine the claim identity, decision and processing details."""
    claim, rec, data = state["claim"], state["recommendation"], state["assessment"]
    reason = sentence(rec["reasons"][0]) if rec["reasons"] else ""
    source = "rule-based engine" if engine == "rules" else "LLM"
    render(f'<div class="panel summary"><div><div class="muted">Claim {esc(claim.get("claim_id") or "Unknown")}'
           f' &nbsp; / &nbsp; Part {esc(claim.get("part_number") or "Unknown")}</div>'
           f'<div class="verdict">{status(rec["decision"])}<span>{esc(reason)}</span></div></div>'
           f'<div class="muted">Analysed with {esc(source)} &middot; {esc(f"{total:.2f}")} s</div></div>')
    risk = data["overall_risk"]
    kpis(("Confidence", f"{data['confidence']}%"), ("Evidence strength", data["evidence_strength"].capitalize()),
         ("Overall risk", risk.capitalize(), KINDS.get(risk, "neutral")),
         ("Warranty coverage", COVERAGE.get(rec["coverage"], "Unknown")))


def show_result(state, error, engine, total):
    """Keep the summary visible while navigating result sections."""
    if engine == "rules":
        notice("info", "The LLM service was unreachable. This analysis used the rule-based engine.")
    if error:
        hint = "Check LLM_MODEL in .env and confirm model access." if "model" in error[1].lower() else ""
        notice("danger", f"Analysis stopped at {STEP_JOBS.get(error[0], error[0])}", error[1], hint)
    if state.get(STEP_KEYS["recommendation"]):
        show_summary(state, engine, total)

    menu, detail = st.columns([1, 4])
    sections = {title: step for step, title in STEP_TITLES.items()}
    options = [*sections, "Export"]
    with menu, card("menu"):
        selected = st.radio("Result section", options, index=options.index(STEP_TITLES["recommendation"]),
                            label_visibility="collapsed", key="result_section")
    with detail, card("detail", selected.partition(". ")[2] or selected):
        if selected != "Export":
            step = sections[selected]
            if STEP_KEYS[step] in state:
                SHOW[step](state)
            else:
                caption("No result is available for this step.")
            return

        st.write("Download the analysis and supporting evidence as JSON. The original document text is excluded.")
        output = {k: v for k, v in state.items() if k != "raw_text"}
        file_name = f"{(state.get('claim') or {}).get('claim_id') or 'claim'}_result.json"
        st.download_button("Export result (JSON)", json.dumps(output, indent=2, default=str),
                           file_name, "application/json", type="secondary")
        st.json(output)


def document_text(upload):
    """Read the uploaded file and retain the optional text preview."""
    if upload is None:
        return ""
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / Path(upload.name).name
            path.write_bytes(upload.getvalue())
            raw_text = read_claim_file(path)
    except Exception as exc:
        notice("danger", f"Could not read {upload.name}", exc)
        return ""
    if not raw_text.strip():
        notice("danger", "No text found", hint="Upload a text-based PDF or TXT file.")
        return ""
    with st.expander("Document text"):
        st.text(raw_text)
    return raw_text


def analyse_page():
    """Run the existing upload-only workflow."""
    header("Warranty claim analysis", "Review claim evidence, assess risk and prepare a warranty recommendation.")
    ready, needs = llm_ready()
    if not ready:
        notice("danger", "LLM not configured", f"Set {needs} in .env to enable analysis.")

    with card("upload", "Claim document"):
        caption("PDF or TXT, up to 200 MB")
        upload = st.file_uploader("Claim document", type=["pdf", "txt"], label_visibility="collapsed")
        raw_text = document_text(upload)
        can_run = bool(raw_text.strip()) and knowledge_ready and ready
        with st.container(horizontal=True, horizontal_alignment="right"):
            submitted = st.button("Analyse claim", type="primary", disabled=not can_run)

    if upload is None:
        render('<div class="panel empty"><svg width="44" height="44" viewBox="0 0 48 48" aria-hidden="true" '
               'fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round">'
               '<path d="M11 4h17l10 10v27a3 3 0 0 1-3 3H11a3 3 0 0 1-3-3V7a3 3 0 0 1 3-3Z"/>'
               '<path d="M28 4v11h10M16 24h14M16 31h10"/></svg><h2>No claim loaded</h2>'
               '<div class="muted">Upload a warranty claim document to run the analysis.</div></div>')
        return
    if submitted:
        with st.status("Analysing claim", expanded=True) as box:
            started = time.perf_counter()
            state, _, error, engine = analyse_claim(raw_text, box)
            total = time.perf_counter() - started
            box.update(label="Analysis stopped" if error else "Analysis complete",
                       state="error" if error else "complete", expanded=False)
        st.session_state.pop("result_section", None)
        st.session_state["run"] = (state, error, engine, total)
        st.session_state["run_file"] = upload.file_id

    if st.session_state.get("run") and st.session_state.get("run_file") == upload.file_id:
        show_result(*st.session_state["run"])


def trend_page():
    """Summarise the agent's trend labels without reclassifying parts."""
    header("Trend scan", "Compare claim volume by part across the two most recent six-month periods.")
    try:
        claims, _, _ = vectordb.load_data()
        rows = [agent7_trend.analyse(claims, part) for part in sorted(claims["part_number"].unique())]
    except Exception as exc:
        notice("danger", "Could not read the claims data", exc)
        return
    labels = [row["label"] for row in rows]
    kpis(("Parts monitored", len(rows)), ("Rising", labels.count("RISING")),
         ("Stable", labels.count("STABLE")), ("Falling", labels.count("FALLING")))
    if not rows:
        caption("No parts available.")
        return
    with card("trends", "Part trends"):
        other = sorted(set(labels) - {"RISING", "STABLE", "FALLING"})
        if other:
            caption("Also monitored: " + ", ".join(f"{labels.count(k)} {k.lower()}" for k in other))
        display = [dict(row, suggested_actions=", ".join(row["suggested_actions"]) or "None",
                        ratio=f"{row['ratio']:.1f}x" if row["ratio"] is not None else "N/A") for row in rows]
        status_table(display, ["part_number", "label", "previous_claims", "recent_claims", "ratio",
                               "suggested_actions"], "label")
    with card("chart", "Claim volume by part"):
        frame = pd.DataFrame(rows).set_index("part_number")[["previous_claims", "recent_claims"]]
        st.bar_chart(frame.rename(columns=label).rename_axis("Part number"), stack=False,
                     color=["#91A7C8", "#1F4FD8"])
        caption(f"Claim volume, not failure rate. As of {rows[0]['as_of']}.")


def knowledge_page():
    """Show each reference dataset with its record count."""
    header("Knowledge base", "Browse the claims, service bulletins and part records used in analysis.")
    for name, path in [("Past claims", config.CLAIMS_CSV), ("Technical service bulletins", config.TSB_CSV),
                       ("Parts", config.PARTS_CSV)]:
        try:
            frame = pd.read_csv(path, dtype=str)
        except Exception as exc:
            notice("danger", f"Could not read {path.name}", exc)
            continue
        with card(path.stem, name, f"{len(frame):,}"):
            show_table(frame)


pages = [
    st.Page(analyse_page, title="Analyse claim", default=True),
    st.Page(trend_page, title="Trend scan", url_path="trend"),
    st.Page(knowledge_page, title="Knowledge base", url_path="knowledge"),
]
page = st.navigation(pages, position="hidden")
with st.sidebar:
    render('<div class="brand">Warranty Intelligence<small>Claim analysis workspace</small></div>')
    for item in pages:
        with st.container(key="current" if page.url_path == item.url_path else f"nav_{item.title}"):
            st.page_link(item)
    render('<div class="policy">Decision support. Final approval rests with a warranty engineer.</div>')

try:
    prepare_knowledge_base()
    knowledge_ready = True
except Exception as exc:
    knowledge_ready = False
    notice("danger", "Knowledge base could not be loaded", exc)

page.run()
