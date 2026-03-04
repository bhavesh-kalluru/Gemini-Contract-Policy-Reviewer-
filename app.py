from __future__ import annotations

import os
import time
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv

from src.gemini_client import GeminiClient, GeminiConfig
from src.rag import build_index, retrieve, RAGIndex
from src.pdf_utils import read_pdf, chunk_text
from src.prompts import SYSTEM_STYLE, QA_PROMPT, RISK_PROMPT, REWRITE_PROMPT
from src.reporting import safe_json_loads, to_markdown_report


# -----------------------------
# Page config + global styling
# -----------------------------
st.set_page_config(
    page_title="Gemini Contract & Policy Reviewer",
    page_icon="🛡️",
    layout="wide",
)

CUSTOM_CSS = """
<style>
/* App background */
.stApp {
  background: radial-gradient(1200px 600px at 10% 10%, rgba(124,58,237,0.25), rgba(11,16,32,0)),
              radial-gradient(900px 500px at 80% 20%, rgba(56,189,248,0.18), rgba(11,16,32,0)),
              linear-gradient(180deg, #0B1020 0%, #070A14 100%);
}

/* Glass cards */
.glass {
  background: rgba(17, 26, 51, 0.55);
  border: 1px solid rgba(255,255,255,0.08);
  box-shadow: 0 10px 40px rgba(0,0,0,0.35);
  backdrop-filter: blur(10px);
  border-radius: 18px;
  padding: 18px 18px;
}

/* Headline glow */
h1, h2, h3 {
  letter-spacing: -0.02em;
}
.glow {
  text-shadow: 0 0 18px rgba(124,58,237,0.35);
}

/* Pills */
.pill {
  display:inline-block;
  padding: 6px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.04);
  font-size: 0.85rem;
  margin-right: 8px;
}

/* Make buttons a bit rounder */
.stButton>button {
  border-radius: 12px;
  padding: 0.55rem 0.9rem;
  font-weight: 600;
}

/* Chat bubbles */
.chat-user {
  border-radius: 16px;
  padding: 12px 14px;
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(124,58,237,0.12);
}
.chat-ai {
  border-radius: 16px;
  padding: 12px 14px;
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(56,189,248,0.10);
}
.small-muted {
  color: rgba(232,234,246,0.7);
  font-size: 0.9rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------
# State
# -----------------------------
def init_state():
    st.session_state.setdefault("doc_text", "")
    st.session_state.setdefault("doc_name", "")
    st.session_state.setdefault("chunks", [])
    st.session_state.setdefault("index", None)
    st.session_state.setdefault("qa_history", [])
    st.session_state.setdefault("risk_json", {})
    st.session_state.setdefault("plain_summary", "")


init_state()


# -----------------------------
# Helpers
# -----------------------------
def require_key() -> bool:
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return True
    st.error("Missing API key. Create a .env file with GEMINI_API_KEY=... (see README).")
    return False


def gemini() -> GeminiClient:
    return GeminiClient()


def build_context(index: RAGIndex, question: str, k: int) -> str:
    hits = retrieve(index, question, k=k)
    context_blocks = []
    for rank, (i, score, chunk) in enumerate(hits, start=1):
        context_blocks.append(f"[Chunk {i} | score={score:.3f}]\n{chunk}")
    return "\n\n---\n\n".join(context_blocks).strip()


import concurrent.futures

def call_gemini_text(prompt: str, model: str, temperature: float, max_tokens: int, timeout_s: int = 40) -> str:
    cfg = GeminiConfig(
        model=model,
        fallback_model="gemini-1.5-flash",
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    def _run():
        return (gemini().generate_text(prompt, cfg) or "").strip()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_run)
            return fut.result(timeout=timeout_s) or "⚠️ Empty response returned."
    except concurrent.futures.TimeoutError:
        return "⚠️ Timed out waiting for Gemini. Try again or switch to gemini-1.5-flash."
    except Exception as e:
        return f"⚠️ Gemini error: {e}"

# -----------------------------
# Sidebar
# -----------------------------
load_dotenv()

with st.sidebar:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("## 🛡️ DocShield AI")
    st.markdown('<span class="pill">Gemini</span><span class="pill">RAG</span><span class="pill">PDF</span>', unsafe_allow_html=True)
    st.markdown("---")

    model = st.selectbox(
        "Model",
        [
            "gemini - 2.5 - flash"
        ],
        index=0,
        help="Pick a model based on speed vs. quality.",
    )
    temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("RAG context chunks", 2, 10, 6, 1)
    st.caption("Tip: Increase chunks for long documents; keep it lower for speed.")

    st.markdown("---")
    st.caption("Disclaimer: This app provides general information, not legal advice.")
    st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Header
# -----------------------------
left, right = st.columns([1.4, 1])
with left:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("# 🛡️ <span class='glow'>Gemini Contract & Policy Reviewer</span>", unsafe_allow_html=True)
    st.markdown(
        "<div class='small-muted'>Upload a PDF → ask questions grounded in the text → flag risks → rewrite clauses → export a report.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    doc_loaded = bool(st.session_state.doc_text)
    st.metric("Document loaded", "Yes ✅" if doc_loaded else "No ⛔")
    if st.session_state.doc_name:
        st.caption(f"File: {st.session_state.doc_name}")
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")


# -----------------------------
# Tabs
# -----------------------------
tab_upload, tab_ask, tab_risk, tab_rewrite, tab_export = st.tabs(
    ["📄 Upload & Index", "💬 Ask the Document", "🚦 Risk Flags", "✍️ Rewrite Clause", "⬇️ Export"]
)


# --- Upload & Index
with tab_upload:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Upload a PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"], label_visibility="collapsed")

    colA, colB, colC = st.columns([1.1, 1, 1])
    with colA:
        chunk_size = st.number_input("Chunk size (chars)", 300, 2000, 900, 50)
    with colB:
        overlap = st.number_input("Overlap (chars)", 0, 600, 150, 25)
    with colC:
        st.write("")
        st.write("")
        do_index = st.button("✨ Build Index", use_container_width=True)

    if uploaded and do_index:
        if not require_key():
            st.stop()

        with st.spinner("Reading PDF…"):
            doc = read_pdf(uploaded.read())
            st.session_state.doc_text = doc.text
            st.session_state.doc_name = uploaded.name

        if not st.session_state.doc_text.strip():
            st.error("Could not extract text from that PDF. Try a different file.")
        else:
            with st.spinner("Chunking…"):
                chunks = chunk_text(st.session_state.doc_text, chunk_size=int(chunk_size), overlap=int(overlap))
                st.session_state.chunks = chunks

            with st.spinner("Building search index…"):
                st.session_state.index = build_index(chunks)

            with st.spinner("Generating plain-English summary…"):
                prompt = (
                    SYSTEM_STYLE
                    + "\n\nSummarize this document in plain English in 10-14 bullet points. "
                      "Focus on responsibilities, money, timelines, termination, renewals, and privacy/data."
                    + "\n\nDOCUMENT:\n"
                    + "\n".join(chunks[:6])
                )
                st.session_state.plain_summary = call_gemini_text(prompt, model, temperature, 900)

            st.success("Index ready! Go to **Ask the Document** or **Risk Flags**.")
            st.balloons()

    if st.session_state.doc_text:
        st.markdown("---")
        st.subheader("Preview (first ~1,500 chars)")
        st.text(st.session_state.doc_text[:1500])

    st.markdown("</div>", unsafe_allow_html=True)


# --- Ask the Document
with tab_ask:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Ask questions grounded in your PDF")
    if not st.session_state.index:
        st.info("Upload a PDF and build the index first.")
        st.stop()

    q = st.text_input("Ask something like: “What are termination conditions?”", placeholder="Type your question…")
    ask = st.button("Ask ✨", use_container_width=True)

    if ask and q.strip():
        if not require_key():
            st.stop()

        context = build_context(st.session_state.index, q, k=int(top_k))
        prompt = SYSTEM_STYLE + "\n\n" + QA_PROMPT.format(context=context, question=q)

        with st.spinner("Thinking…"):
            a = call_gemini_text(prompt, model, temperature, 900)

        st.session_state.qa_history.append({"q": q, "a": a})

    # chat history
    if st.session_state.qa_history:
        st.markdown("---")
        for item in reversed(st.session_state.qa_history[-8:]):
            st.markdown(f"<div class='chat-user'><b>You</b><br/>{item['q']}</div>", unsafe_allow_html=True)
            st.write("")
            st.markdown(f"<div class='chat-ai'><b>Gemini</b><br/>{item['a']}</div>", unsafe_allow_html=True)
            st.write("")

    st.markdown("</div>", unsafe_allow_html=True)


# --- Risk Flags
with tab_risk:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Risk dashboard")
    st.caption("This flags common risky patterns: indemnity, liability limits, arbitration, auto-renew, termination, fees, data-sharing, etc.")

    if not st.session_state.index:
        st.info("Upload a PDF and build the index first.")
        st.stop()

    run_risk = st.button("🚦 Analyze risk", use_container_width=True)

    if run_risk:
        if not require_key():
            st.stop()

        # Use top chunks from a “risk” query to focus the analysis
        focus_query = "termination indemnity liability arbitration auto-renew fees payment confidentiality data privacy governing law"
        context = build_context(st.session_state.index, focus_query, k=max(int(top_k), 7))

        prompt = SYSTEM_STYLE + "\n\n" + RISK_PROMPT.format(context=context)

        with st.spinner("Scanning for risky clauses…"):
            raw = call_gemini_text(prompt, model, temperature, 1200)

        try:
            st.session_state.risk_json = safe_json_loads(raw)
        except Exception:
            st.session_state.risk_json = {"overall_risk": "unknown", "highlights": []}
            st.warning("Could not parse structured risk output. Try again with a lower temperature (0.0–0.2).")

    risk = st.session_state.risk_json or {}
    overall = (risk.get("overall_risk") or "unknown").lower()

    # Overview metrics
    cols = st.columns(4)
    reds = sum(1 for h in risk.get("highlights", []) if h.get("risk_level") == "red")
    yellows = sum(1 for h in risk.get("highlights", []) if h.get("risk_level") == "yellow")
    greens = sum(1 for h in risk.get("highlights", []) if h.get("risk_level") == "green")
    cols[0].metric("Overall", overall.upper() if overall else "—")
    cols[1].metric("Red flags", reds)
    cols[2].metric("Yellow flags", yellows)
    cols[3].metric("Green notes", greens)

    st.markdown("---")

    highlights = risk.get("highlights", [])
    if not highlights:
        st.info("No risk highlights yet. Click **Analyze risk**.")
    else:
        for h in highlights:
            level = (h.get("risk_level") or "yellow").lower()
            icon = {"red": "🟥", "yellow": "🟨", "green": "🟩"}.get(level, "🟨")
            with st.expander(f"{icon} {h.get('topic','(topic)')}"):
                st.markdown(f"**Excerpt**: {h.get('excerpt','')}")
                st.markdown(f"**Why it matters**: {h.get('why_it_matters','')}")
                st.markdown(f"**Suggested change**: {h.get('suggested_change','')}")

    st.markdown("</div>", unsafe_allow_html=True)


# --- Rewrite Clause
with tab_rewrite:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Rewrite a clause safely")
    st.caption("Paste a clause, choose your goal, and get a safer rewrite + change log.")

    clause = st.text_area("Clause", height=160, placeholder="Paste the clause here…")
    goal = st.text_input("Your goal", placeholder="e.g., 'Reduce liability' or 'Make termination fairer'")
    do_rewrite = st.button("✍️ Rewrite", use_container_width=True)

    if do_rewrite and clause.strip():
        if not require_key():
            st.stop()

        prompt = SYSTEM_STYLE + "\n\n" + REWRITE_PROMPT.format(clause=clause, goal=goal or "Make it safer and clearer.")
        with st.spinner("Rewriting…"):
            raw = call_gemini_text(prompt, model, temperature, 900)

        try:
            data = safe_json_loads(raw)
        except Exception:
            data = {"rewrite": raw, "what_changed": ["Could not parse JSON; showing raw output."]}

        st.markdown("### ✅ Rewrite")
        st.write(data.get("rewrite", ""))

        st.markdown("### 🔎 What changed")
        for item in data.get("what_changed", []):
            st.write(f"• {item}")

    st.markdown("</div>", unsafe_allow_html=True)


# --- Export
with tab_export:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Export a report")
    if not st.session_state.doc_text:
        st.info("Upload a PDF first.")
        st.stop()

    report_md = to_markdown_report(
        summary=st.session_state.plain_summary or "",
        qa_history=st.session_state.qa_history or [],
        risk=st.session_state.risk_json or {},
    )

    st.markdown("### Preview")
    st.markdown(report_md)

    st.download_button(
        "⬇️ Download report (Markdown)",
        data=report_md.encode("utf-8"),
        file_name="doc_review_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)
