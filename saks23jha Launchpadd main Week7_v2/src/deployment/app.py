"""
app.py  —  Enterprise Knowledge Intelligence System
Day 5 Capstone  |  Text RAG + Image RAG + SQL QA
"""

import os, sys, io, uuid, tempfile, sqlite3
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

st.set_page_config(
    page_title="KnowledgeOS",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",  # force sidebar open

)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── reset & base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stApp"] {
    background: #0a0a0f;
    color: #e8e8f0;
    font-family: 'Space Grotesk', sans-serif;
}

/* ── hide streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.stDeployButton { display: none; }
[data-testid="collapsedControl"] { display: flex !important; visibility: visible !important; }

/* ── sidebar ── */
section[data-testid="stSidebar"] {
    display: flex !important;
    visibility: visible !important;
    background: #0f0f18 !important;
    border-right: 1px solid #1e1e30 !important;
    min-width: 220px !important;
    transform: none !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1.2rem; }

/* ── main container ── */
.block-container {
    padding: 2rem 2.5rem !important;
    max-width: 1100px !important;
    min-height: 100vh !important;
}

/* force all content visible */
.main .block-container > div { overflow: visible !important; }

/* ── logo / wordmark ── */
.logo-block {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 2rem;
}
.logo-hex {
    font-size: 1.8rem;
    color: #7c6af7;
    line-height: 1;
}
.logo-text {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #fff;
}
.logo-sub {
    font-size: 0.68rem;
    color: #555570;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── nav pills ── */
.nav-label {
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #44445a;
    margin-bottom: 0.5rem;
    margin-top: 1.5rem;
}

/* ── upload zone ── */
[data-testid="stFileUploader"] {
    border: 1.5px dashed #2a2a40 !important;
    border-radius: 12px !important;
    background: #0d0d18 !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #7c6af7 !important;
}
[data-testid="stFileUploadDropzone"] { background: transparent !important; }

/* ── buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #7c6af7 0%, #5e4dd6 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    padding: 0.55rem 1.5rem !important;
    transition: opacity 0.15s, transform 0.1s !important;
    cursor: pointer !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── text inputs ── */
.stTextInput > div > div > input,
.stTextArea textarea {
    background: #0f0f1a !important;
    border: 1.5px solid #1e1e30 !important;
    border-radius: 8px !important;
    color: #e8e8f0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.9rem !important;
    transition: border-color 0.2s !important;
}
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: #7c6af7 !important;
    box-shadow: 0 0 0 3px rgba(124,106,247,0.12) !important;
}

/* ── selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: #0f0f1a !important;
    border: 1.5px solid #1e1e30 !important;
    border-radius: 8px !important;
    color: #e8e8f0 !important;
}

/* ── chat messages ── */
.chat-wrap { display: flex; flex-direction: column; gap: 1rem; margin-bottom: 1.5rem; }

.msg-user {
    align-self: flex-end;
    background: linear-gradient(135deg, #7c6af7 0%, #5e4dd6 100%);
    color: #fff;
    padding: 0.75rem 1.1rem;
    border-radius: 18px 18px 4px 18px;
    max-width: 72%;
    font-size: 0.9rem;
    line-height: 1.5;
    box-shadow: 0 4px 20px rgba(124,106,247,0.25);
}

.msg-assistant {
    align-self: flex-start;
    background: #13131f;
    border: 1px solid #1e1e30;
    color: #d8d8ee;
    padding: 0.85rem 1.15rem;
    border-radius: 18px 18px 18px 4px;
    max-width: 82%;
    font-size: 0.9rem;
    line-height: 1.6;
}

.msg-meta {
    font-size: 0.68rem;
    color: #44445a;
    margin-top: 0.35rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ── eval badge ── */
.eval-row {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-top: 0.6rem;
}
.badge {
    font-size: 0.72rem;
    padding: 0.25rem 0.65rem;
    border-radius: 99px;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
}
.badge-green  { background: rgba(52,211,153,0.12); color: #34d399; border: 1px solid rgba(52,211,153,0.25); }
.badge-yellow { background: rgba(251,191,36,0.12); color: #fbbf24; border: 1px solid rgba(251,191,36,0.25); }
.badge-red    { background: rgba(239,68,68,0.12);  color: #ef4444; border: 1px solid rgba(239,68,68,0.25); }
.badge-purple { background: rgba(124,106,247,0.12); color: #a78bfa; border: 1px solid rgba(124,106,247,0.25); }
.badge-gray   { background: rgba(100,100,130,0.12); color: #8888aa; border: 1px solid rgba(100,100,130,0.25); }

/* ── source pills ── */
.source-block { margin-top: 0.5rem; }
.source-pill {
    display: inline-block;
    font-size: 0.68rem;
    background: #0d0d18;
    border: 1px solid #2a2a40;
    border-radius: 6px;
    padding: 0.2rem 0.5rem;
    color: #7c6af7;
    margin: 0.15rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ── section headers ── */
.section-header {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #44445a;
    margin: 1.5rem 0 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1a1a28;
}

/* ── status indicator ── */
.status-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
}
.dot-green  { background: #34d399; box-shadow: 0 0 6px #34d399; }
.dot-yellow { background: #fbbf24; }
.dot-gray   { background: #44445a; }

/* ── info card ── */
.info-card {
    background: #0d0d18;
    border: 1px solid #1a1a28;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
    font-size: 0.85rem;
    color: #8888aa;
    line-height: 1.6;
}
.info-card strong { color: #c8c8e0; }

/* ── progress bar override ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #7c6af7, #5e4dd6) !important;
    border-radius: 4px !important;
}

/* ── dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1e1e30 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* ── divider ── */
hr { border-color: #1a1a28 !important; margin: 1.5rem 0 !important; }

/* ── welcome hero ── */
.hero {
    text-align: center;
    padding: 3rem 2rem;
    background: radial-gradient(ellipse at 50% 0%, rgba(124,106,247,0.08) 0%, transparent 70%);
    border-radius: 16px;
    border: 1px solid #1a1a28;
    margin-bottom: 2rem;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.04em;
    color: #fff;
    margin-bottom: 0.5rem;
}
.hero-title span { color: #7c6af7; }
.hero-sub {
    font-size: 0.95rem;
    color: #555570;
    line-height: 1.6;
}
.hero-chips {
    display: flex;
    justify-content: center;
    gap: 0.75rem;
    margin-top: 1.25rem;
    flex-wrap: wrap;
}
.hero-chip {
    background: #13131f;
    border: 1px solid #2a2a40;
    border-radius: 99px;
    padding: 0.3rem 0.9rem;
    font-size: 0.78rem;
    color: #a78bfa;
    font-weight: 500;
}

/* ── thinking animation ── */
@keyframes pulse { 0%,100%{opacity:.4} 50%{opacity:1} }
.thinking { animation: pulse 1.4s ease-in-out infinite; color: #7c6af7; font-size:0.85rem; }

</style>
""", unsafe_allow_html=True)


# ── lazy imports (heavy) ─────────────────────────────────────────────────────
@st.cache_resource
def load_clip():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return m, p, device

# ── session state init ───────────────────────────────────────────────────────
def _init_state():
    defaults = dict(
        faiss_index    = None,
        chunks         = None,
        bm25           = None,
        pdf_name       = None,
        sql_db_path    = None,
        sql_table      = None,
        image_metadata = None,
        image_index    = None,
        messages       = [],       # [{role, content, eval?, sources?, sql_df?}]
        session_id     = str(uuid.uuid4())[:8],
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="logo-block">
        <div class="logo-hex">⬡</div>
        <div>
            <div class="logo-text">KnowledgeOS</div>
            <div class="logo-sub">Enterprise RAG · Day 5</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # API key check
    api_ok = bool(os.getenv("GROQ_API_KEY"))
    st.markdown(
        f'<div style="font-size:0.78rem;margin-bottom:1rem;">'
        f'<span class="status-dot {"dot-green" if api_ok else "dot-yellow"}"></span>'
        f'{"Groq API connected" if api_ok else "⚠️ Set GROQ_API_KEY in .env"}'
        f'</div>',
        unsafe_allow_html=True
    )

    if not api_ok:
        st.stop()

    if "mode" not in st.session_state:
        st.session_state.mode = "Document Q&A"

    st.markdown('<div class="nav-label">Mode</div>', unsafe_allow_html=True)

    st.markdown('''<style>
    /* Radio container */
    div[data-testid="stRadio"] > div { gap: 4px !important; }
    /* Each label */
    div[data-testid="stRadio"] label {
        background: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        padding: 7px 10px !important;
        cursor: pointer !important;
        font-size: 12px !important;
        color: #555570 !important;
        font-family: Space Grotesk, system-ui !important;
        transition: all 0.15s !important;
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
    }
    div[data-testid="stRadio"] label:hover {
        background: #13131f !important;
        color: #8888aa !important;
    }
    /* Active label - target via has checked input */
    div[data-testid="stRadio"] label:has(input:checked) {
        background: rgba(124,106,247,0.15) !important;
        border-color: rgba(124,106,247,0.4) !important;
        color: #a78bfa !important;
        font-weight: 600 !important;
    }
    /* Style the radio circle */
    div[data-testid="stRadio"] input[type="radio"] {
        accent-color: #7c6af7 !important;
        width: 12px !important;
        height: 12px !important;
    }
    </style>''', unsafe_allow_html=True)

    selected = st.radio(
        "Navigation",
        ["Document Q&A", "Image Search", "Data Analysis"],
        index=["Document Q&A", "Image Search", "Data Analysis"].index(st.session_state.mode),
        label_visibility="collapsed",
    )
    if selected != st.session_state.mode:
        st.session_state.mode = selected
        st.rerun()

    mode = st.session_state.mode


    mode = st.session_state.mode



    # inject custom nav icons via CSS
    st.markdown('''
    <style>
    /* hide default radio circles */
    div[data-testid="stRadio"] > div { gap: 0 !important; }
    div[data-testid="stRadio"] label {
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
        padding: 7px 10px !important;
        border-radius: 8px !important;
        cursor: pointer !important;
        font-size: 12px !important;
        color: #555570 !important;
        margin-bottom: 2px !important;
        transition: all 0.15s !important;
    }
    div[data-testid="stRadio"] label:hover {
        background: #13131f !important;
        color: #8888aa !important;
    }
    div[data-testid="stRadio"] label[data-checked="true"] {
        background: rgba(124,106,247,0.15) !important;
        color: #a78bfa !important;
    }
    div[data-testid="stRadio"] input { display: none !important; }
    </style>
    ''', unsafe_allow_html=True)



    st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)
    if st.button("🗑  Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        f'<div style="font-family:JetBrains Mono,monospace;font-size:0.7rem;color:#2a2a40;margin-bottom:0.5rem;">'
        f'Session: {st.session_state.session_id}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div style="font-size:0.7rem;color:#33334a;line-height:1.7;">'
        'Stack: Groq · FAISS · BGE-small<br>'
        'BM25 · CLIP · BLIP · SQLite<br>'
        'Hybrid RAG + MMR reranking'
        '</div>',
        unsafe_allow_html=True
    )

# ── helpers ──────────────────────────────────────────────────────────────────

def _score_badge(score: float) -> str:
    if score >= 0.75:
        cls, icon = "badge-green", "✓"
    elif score >= 0.50:
        cls, icon = "badge-yellow", "~"
    else:
        cls, icon = "badge-red", "!"
    return f'<span class="badge {cls}">{icon} {score:.0%}</span>'


def _render_messages():
    if not st.session_state.messages:
        return
    st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            st.markdown(
                f'<div class="msg-user">{content}</div>',
                unsafe_allow_html=True
            )
        else:
            # eval badges
            eval_html = ""
            ev = msg.get("eval")
            if ev:
                f_badge = _score_badge(ev.get("faithfulness_score", 0))
                c_badge = _score_badge(ev.get("context_match_score", 0))
                h_color = "badge-red" if ev.get("hallucination_flag") else "badge-green"
                h_label = "Hallucination risk" if ev.get("hallucination_flag") else "Grounded"
                eval_html = (
                    f'<div class="eval-row">'
                    f'<span class="badge badge-purple">Faithfulness</span>{f_badge}'
                    f'<span class="badge badge-purple">Context</span>{c_badge}'
                    f'<span class="badge {h_color}">{h_label}</span>'
                    f'</div>'
                )

            # source pills
            src_html = ""
            sources = msg.get("sources", [])
            if sources:
                pills = "".join(
                    f'<span class="source-pill">p.{s["metadata"]["page"]}</span>'
                    for s in sources
                )
                src_html = f'<div class="source-block">Sources: {pills}</div>'

            st.markdown(
                f'<div class="msg-assistant">'
                f'{content}'
                f'{src_html}'
                f'{eval_html}'
                f'</div>',
                unsafe_allow_html=True
            )

            # SQL table inline
            df = msg.get("sql_df")
            if df is not None and not df.empty:
                st.dataframe(df, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)


def _add_msg(role, content, **kwargs):
    st.session_state.messages.append({"role": role, "content": content, **kwargs})


# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 — DOCUMENT Q&A
# ══════════════════════════════════════════════════════════════════════════════
if mode == "Document Q&A":

    # ── welcome / upload ────────────────────────────────────────────────────
    if st.session_state.faiss_index is None:
        st.markdown("""
        <div class="hero">
            <div class="hero-title">Ask your <span>documents</span></div>
            <div class="hero-sub">
                Upload any PDF and ask questions in plain English.<br>
                Answers come exclusively from your document — no hallucination.
            </div>
            <div class="hero-chips">
                <span class="hero-chip">📄 PDF</span>
                <span class="hero-chip">🔍 Hybrid Retrieval</span>
                <span class="hero-chip">⚖️ Faithfulness Scoring</span>
                <span class="hero-chip">💬 Conversation Memory</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Drop your PDF here",
            type=["pdf"],
            help="Upload any PDF document to start asking questions"
        )

        if uploaded:
            prog_bar = st.progress(0)
            status   = st.empty()

            def on_progress(pct, msg):
                prog_bar.progress(pct)
                status.markdown(
                    f'<div class="thinking">⬡ {msg}</div>',
                    unsafe_allow_html=Truehhjj
                )

            try:
                from src.pipelines.live_ingest   import ingest_pdf
                from src.retriever.live_retriever import build_bm25

                index, chunks = ingest_pdf(
                    uploaded.read(),
                    filename=uploaded.name,
                    progress_callback=on_progress,
                )
                bm25 = build_bm25(chunks)

                st.session_state.faiss_index = index
                st.session_state.chunks      = chunks
                st.session_state.bm25        = bm25
                st.session_state.pdf_name    = uploaded.name
                st.session_state.messages    = []

                prog_bar.empty()
                status.empty()
                st.rerun()

            except Exception as e:
                st.error(f"Error processing PDF: {e}")

    else:
        # ── chat interface ───────────────────────────────────────────────
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(
                f'<div style="font-size:0.8rem;color:#555570;margin-bottom:1rem;">'
                f'<span class="status-dot dot-green"></span>'
                f'<strong style="color:#a78bfa">{st.session_state.pdf_name}</strong>'
                f' · {len(st.session_state.chunks)} chunks indexed'
                f'</div>',
                unsafe_allow_html=True
            )
        with col2:
            if st.button("↑ New PDF"):
                st.session_state.faiss_index = None
                st.session_state.chunks      = None
                st.session_state.bm25        = None
                st.session_state.messages    = []
                st.rerun()

        _render_messages()

        query = st.text_input(
            "Ask anything about your document…",
            key="doc_input",
            placeholder="e.g. What are the key financial highlights?",
            label_visibility="collapsed"
        )

        if st.button("Ask →", key="doc_ask"):
            if query.strip():
                _add_msg("user", query)

                with st.spinner(""):
                    st.markdown('<div class="thinking">⬡ Searching document…</div>', unsafe_allow_html=True)

                    from src.retriever.live_retriever import retrieve
                    from src.generator.llm_client    import generate_rag_answer
                    from src.evaluation.rag_eval     import evaluate

                    context = retrieve(
                        query,
                        st.session_state.faiss_index,
                        st.session_state.chunks,
                        st.session_state.bm25,
                        top_k=5,
                    )

                    memory = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[-10:]
                    ]

                    result = generate_rag_answer(query, context, memory)
                    ev     = evaluate(query, result["answer"], context)

                _add_msg(
                    "assistant",
                    result["answer"],
                    eval=ev,
                    sources=context,
                )
                st.rerun()


elif mode == "Image Search":

    if st.session_state.image_index is None:
        st.markdown("""
        <div class="hero">
            <div class="hero-title">Search your <span>images</span></div>
            <div class="hero-sub">
                Upload images (diagrams, charts, forms).<br>
                Search by text description or find similar images.
            </div>
            <div class="hero-chips">
                <span class="hero-chip">🔬 CLIP Embeddings</span>
                <span class="hero-chip">📝 OCR Extraction</span>
                <span class="hero-chip">🤖 LLM Image Answer</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_imgs = st.file_uploader(
            "Upload images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )

        if uploaded_imgs and st.button("Index Images →"):
            import torch, numpy as np, pickle
            from PIL import Image
            import pytesseract
            from transformers import BlipProcessor, BlipForConditionalGeneration

            clip_model, clip_proc, device = load_clip()

            prog = st.progress(0)
            stat = st.empty()

            records, vectors = [], []

            blip_proc  = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

            for i, f in enumerate(uploaded_imgs):
                stat.markdown(f'<div class="thinking">⬡ Processing {f.name}…</div>', unsafe_allow_html=True)
                prog.progress(int((i + 1) / len(uploaded_imgs) * 80))

                img_bytes = f.read()
                image     = Image.open(io.BytesIO(img_bytes)).convert("RGB")

                # OCR
                try:
                    ocr = pytesseract.image_to_string(image).strip()
                except Exception:
                    ocr = ""

                # Caption (BLIP)
                try:
                    b_inputs = blip_proc(image, return_tensors="pt")
                    b_out    = blip_model.generate(**b_inputs, max_length=50)
                    caption  = blip_proc.decode(b_out[0], skip_special_tokens=True)
                except Exception:
                    caption = f.name

                # CLIP embedding
                c_inputs = clip_proc(images=image, return_tensors="pt").to(device)
                with torch.no_grad():
                    vis_out = clip_model.vision_model(pixel_values=c_inputs["pixel_values"])
                    img_emb = clip_model.visual_projection(vis_out.pooler_output)
                img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
                vectors.append(img_emb.cpu().numpy()[0])

                records.append({
                    "image_id":   f.name,
                    "img_bytes":  img_bytes,
                    "ocr_text":   ocr,
                    "caption":    caption,
                })

            prog.progress(95)
            vectors_np = np.array(vectors).astype("float32")
            idx        = __import__("faiss").IndexFlatIP(vectors_np.shape[1])
            idx.add(vectors_np)

            st.session_state.image_index    = idx
            st.session_state.image_metadata = records
            prog.progress(100)
            stat.empty()
            st.rerun()

    else:
        meta = st.session_state.image_metadata

        st.success(f"✅ {len(meta)} images indexed — select one below to analyse")

        image_names = [m["image_id"] for m in meta]
        selected_name = st.selectbox("", image_names, key="img_select", label_visibility="collapsed")
        selected_meta = next((m for m in meta if m["image_id"] == selected_name), None)

        if selected_meta:
            from PIL import Image as PILImage
            st.image(PILImage.open(__import__("io").BytesIO(selected_meta["img_bytes"])), width=300)

        img_query = st.text_input(
            "Ask something about this image...",
            placeholder="Ask your query about the image...",
            label_visibility="collapsed",
            key="img_q"
        )

        if st.button("Analyse Image →", key="img_search"):
            from PIL import Image
            from transformers import BlipProcessor, BlipForConditionalGeneration
            import pytesseract, io as _io

            if selected_meta:
                image = Image.open(_io.BytesIO(selected_meta["img_bytes"])).convert("RGB")

                with st.spinner("Analysing image..."):
                    # use stored caption + ocr from indexing if available
                    caption = selected_meta.get("caption", "")
                    ocr     = selected_meta.get("ocr_text", "")

                    # if caption missing, run BLIP now
                    if not caption:
                        try:
                            blip_proc  = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                            blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
                            b_inputs   = blip_proc(image, return_tensors="pt")
                            b_out      = blip_model.generate(**b_inputs, max_length=80)
                            caption    = blip_proc.decode(b_out[0], skip_special_tokens=True)
                        except Exception:
                            caption = "Unable to generate caption"

                    from src.generator.llm_client import generate_image_answer
                    answer = generate_image_answer(
                        img_query or "Describe this image in detail.",
                        caption, ocr
                    )

                st.markdown(
                    f'<div class="msg-assistant" style="max-width:100%;">' 
                    f'{answer}'
                    f'<div style="margin-top:0.5rem;font-size:0.72rem;color:#44445a;">' 
                    f'Caption: {caption}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                st.warning("No image selected.")

        if st.button("↑ New Images", key="new_imgs"):
            st.session_state.image_index    = None
            st.session_state.image_metadata = None
            st.rerun()


elif mode == "Data Analysis":

    if st.session_state.sql_db_path is None:
        st.markdown("""
        <div class="hero">
            <div class="hero-title">Query your <span>data</span></div>
            <div class="hero-sub">
                Upload a CSV file and ask questions in plain English.<br>
                Automatically converts to SQL and returns a summary.
            </div>
            <div class="hero-chips">
                <span class="hero-chip">📊 CSV Upload</span>
                <span class="hero-chip">🤖 Text → SQL</span>
                <span class="hero-chip">📝 Natural Language Results</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        csv_file = st.file_uploader("Upload CSV", type=["csv"])

        if csv_file and st.button("Load Data →"):
            from src.utils.schema_loader import csv_to_sqlite

            tmp   = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
            table = csv_to_sqlite(csv_file.read(), csv_file.name, tmp.name)

            st.session_state.sql_db_path = tmp.name
            st.session_state.sql_table   = table
            st.session_state.messages    = []
            st.rerun()

    else:
        import pandas as pd

        # show schema preview
        from src.utils.schema_loader import load_schema
        schema = load_schema(st.session_state.sql_db_path)

        with st.expander("📋 Schema", expanded=False):
            st.code(schema, language="text")

        _render_messages()

        nl_query = st.text_input(
            "Ask a question about your data…",
            placeholder="e.g. What are the top 5 products by revenue?",
            label_visibility="collapsed",
            key="sql_input"
        )

        if st.button("Analyse →", key="sql_ask"):
            if nl_query.strip():
                _add_msg("user", nl_query)

                with st.spinner(""):
                    from src.generator.sql_generator  import generate_sql
                    from src.generator.llm_client     import summarize_sql_result

                    try:
                        sql  = generate_sql(nl_query, schema)
                        conn = sqlite3.connect(st.session_state.sql_db_path)
                        df   = pd.read_sql_query(sql, conn)
                        conn.close()

                        cols = list(df.columns)
                        rows = df.values.tolist()

                        summary = summarize_sql_result(nl_query, sql, cols, rows)

                        _add_msg(
                            "assistant",
                            f"{summary}\n\n<span style='font-family:JetBrains Mono,monospace;font-size:0.72rem;color:#44445a;'>SQL: {sql}</span>",
                            sql_df=df,
                        )

                    except Exception as e:
                        _add_msg("assistant", f"⚠️ Error: {str(e)}")

                st.rerun()

        if st.button("↑ New CSV", key="new_csv"):
            st.session_state.sql_db_path = None
            st.session_state.sql_table   = None
            st.session_state.messages    = []
            st.rerun()