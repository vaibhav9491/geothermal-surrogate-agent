# main.py 
import os, io, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ---- your project imports ----
from agents.prediction_agent import PredictionAgent
from components.plot_utils import (
    plot_prediction_only,
    compute_power_curve,
)

# =========================================================
# Page config
# =========================================================
st.set_page_config(page_title="Agentic Geothermal AI Dashboard", layout="wide")
st.title("🌐 Agentic Geothermal AI System")

# =========================================================
# Model registry (no sidebar; we switch in-chat)
# =========================================================
GRID_TO_MODEL = {
    "36x19": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_36x19",
    "67x37": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_67x37",
    "130x73": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_130x73",
    "130x73": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_130x73",
    "20x11": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_20x11",
}

def get_prediction_agent(model_key: str) -> PredictionAgent:
    """Lazy-create and cache a PredictionAgent per model."""
    cache = st.session_state.setdefault("agents_cache", {})
    if model_key not in cache:
        cache[model_key] = PredictionAgent(GRID_TO_MODEL[model_key])
    return cache[model_key]

# =========================================================
# Tabs
# =========================================================
tab3, tab4 = st.tabs(["AI Agent", "Ask & Convert"])

# ============================================
# TAB 3 — QA Assistant (guided flow + cards on RIGHT + REPORT)
# ============================================
with tab3:
    import io, re
    from datetime import datetime
    import numpy as np
    import matplotlib.pyplot as plt
    import pandas as pd

    # try DOCX first; fallback to Markdown if python-docx isn't available
    try:
        from docx import Document as DocxDocument
        from docx.shared import Inches
    except Exception:
        DocxDocument = None
        Inches = None

    # -------- presentation (UI only) --------
    RIGHT_SPLIT = [10, 6]   # chat spacer | right card rail
    CARD_IMG_W  = 200
    DF_HEIGHT   = 190
    DPI         = 300
    GAP         = "small"

    st.markdown("""
    <style>
      .chat-row { display:flex; margin:10px 0; gap:10px; }
      .chat-row.user { justify-content:flex-end; }
      .chat-row.ai   { justify-content:flex-start; }
      .bubble {
        max-width:84%;
        background:#F7F7FB; border:1px solid #ECECF1;
        border-radius:14px; padding:10px 12px;
        box-shadow:0 1px 2px rgba(0,0,0,.04); line-height:1.35;
      }
      .bubble.user { background:#E8F0FE; border:1px solid #DBE7FF; }
      .who { font-weight:600; font-size:12.5px; color:#6b7280; margin-bottom:4px; }
      .sticky { position:sticky; bottom:0; background:white; padding:8px 0 2px 0; border-top:1px solid #EEE; }
      .chip {
        display:inline-flex; align-items:center; gap:6px;
        background:#EEF2FF; border:1px solid #E0E7FF; color:#374151;
        padding:5px 10px; border-radius:999px; font-size:12.5px; margin-right:8px;
      }
    </style>
    """, unsafe_allow_html=True)

    st.subheader(" GeoThermal AI Agent")

    # -------- sidebar HISTORY panel (like ChatGPT) --------
    hist_box = st.sidebar.container()
    hist_box.markdown("### 🕒 History")

    # -------- state --------
    if "qa_messages" not in st.session_state:
        st.session_state.qa_messages = []   # bubbles + cards
    if "qa_phase" not in st.session_state:
        # start → await_study → await_model → await_file → await_year → ready → ask
        st.session_state.qa_phase = "start"
    if "qa_ctx" not in st.session_state:
        st.session_state.qa_ctx = {"study": None, "model": None, "year": None}
    if "qa_uploaded_df" not in st.session_state:
        st.session_state.qa_uploaded_df = None
    if "qa_uploaded_name" not in st.session_state:
        st.session_state.qa_uploaded_name = None
    if "qa_report_bytes" not in st.session_state:
        st.session_state.qa_report_bytes = None
        st.session_state.qa_report_name  = None
    if "qa_history" not in st.session_state:
        # list of dicts: {"type": "...", "model": "...", "year"/"horizon": int, "title": str}
        st.session_state.qa_history = []

    # ---- render history panel ----
    if st.session_state.qa_history:
        for i, h in enumerate(reversed(st.session_state.qa_history), 1):
            hist_box.markdown(f"{i}. {h['title']}")
    else:
        hist_box.caption("No runs yet. Results will appear here.")

    if hist_box.button("🗑 Clear history"):
        st.session_state.qa_history = []
        hist_box.success("History cleared.")

    # -------- helpers --------
    def say_user(text: str):
        st.session_state.qa_messages.append({"role": "user", "text": text})

    def say_ai(text: str):
        st.session_state.qa_messages.append({"role": "assistant", "text": text})

    def say_card(title: str, *, images=None, captions=None, table: pd.DataFrame | None = None, summary: str | None = None):
        st.session_state.qa_messages.append({
            "role": "assistant",
            "card": {
                "title": title,
                "images": images or [],
                "captions": captions or [],
                "table": table,
                "summary": summary or ""
            }
        })

    def _combined_power_img(years, powers):
        cum = np.cumsum(powers)
        fig, ax1 = plt.subplots(figsize=(2.6, 1.7), dpi=DPI)
        l1 = ax1.plot(years, powers, marker="o", linewidth=1.6, markersize=2.8, color="#D62728", label="Power (MW)")
        ax1.set_xlabel("Year", fontsize=8)
        ax1.set_ylabel("Power (MW)", fontsize=8, color="#D62728")
        ax1.tick_params(axis="both", labelsize=8); ax1.tick_params(axis="y", labelcolor="#D62728")
        ax1.grid(True, alpha=0.25)
        ax2 = ax1.twinx()
        l2 = ax2.plot(years, cum, marker="s", linewidth=1.6, markersize=2.6, color="#2CA02C", label="Cumulative (MW·yr)")
        ax2.set_ylabel("Cumulative (MW·yr)", fontsize=8, color="#2CA02C")
        ax2.tick_params(axis="y", labelsize=8, labelcolor="#2CA02C")
        ax1.legend(l1 + l2, [ln.get_label() for ln in (l1 + l2)], loc="upper left", frameon=False, fontsize=8)
        fig.tight_layout(pad=0.4)
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight"); buf.seek(0); plt.close(fig)
        return buf

    # -------- simple intent parsers --------
    def _parse_study(msg: str):
        m = msg.lower()
        if "opt" in m: return "OPTIMIZATION"
        if "pred" in m: return "PREDICTION"
        return None

    def _parse_model(msg: str):
        m = msg.replace(" ", "").lower()
        if "36x19" in m or ("36" in m and "19" in m):   return "36x19"
        if "67x37" in m or ("67" in m and "37" in m):   return "67x37"
        if "130x73" in m or ("130" in m and "73" in m): return "130x73"
        if "20x11" in m or ("20" in m and "11" in m): return "20x11"
        return None

    def _parse_year_1_25(msg: str):
        nums = re.findall(r"\d+", msg)
        if not nums: return None
        y = int(nums[0]);  return y if 1 <= y <= 25 else None

    # -------- runners (use the selected model's agent) --------
    def _get_agent():
        model_key = st.session_state.qa_ctx.get("model")
        if not model_key: return None
        return get_prediction_agent(model_key)

    def _run_prediction(df, year):
        model_key = st.session_state.qa_ctx["model"]
        agent = _get_agent()
        pred, _ = agent.run(df, year)
        heat = plot_prediction_only(pred, year)

        years = list(range(1, year + 1))
        yrs, powers, Tinj, Tprod = compute_power_curve(
            df=df, prediction_agent=agent, years_range=years, flow_rate_m3_day=236
        )
        comb = _combined_power_img(yrs, powers)

        summary = (
            f"Predicted temperature heat map for Year {year}. "
            f"Right chart shows yearly power (red) and cumulative output (green). "
            f"T_inj—{Tinj:.2f} °C, T_prod—{Tprod:.2f} °C."
        )
        title = f"Prediction — {model_key} — Year {year}"

        say_ai(f"Here are your results for Year {year}.")
        say_card(title,
                 images=[heat, comb],
                 captions=[f"Predicted Temperature – Year {year}", "Power & Cumulative"],
                 summary=summary)

        # --- log to history sidebar ---
        st.session_state.qa_history.append({
            "type": "prediction",
            "model": model_key,
            "year": year,
            "title": f"{model_key} · Prediction (Year {year})"
        })

    def _run_optimization(df, horizon_years):
        model_key = st.session_state.qa_ctx["model"]
        agent = _get_agent()
        spacings = [500, 600, 700, 800, 900, 1000, 1100, 1200, 1300]
        x_cells, _ = agent.grid_shape
        meters_per_cell = 1500 / x_cells

        spacing_to_total, spacing_to_tprod_avg = {}, {}
        for spacing in spacings:
            power_list, tprod_list = [], []
            for y in range(1, horizon_years + 1):
                pred_y, _ = agent.run(df, y)
                grid = pred_y.reshape(agent.grid_shape)
                Tinj = float(grid[0, 0])
                prod_col = min(int(spacing / meters_per_cell), x_cells - 1)
                Tprod = float(grid[prod_col, 0])
                tprod_list.append(Tprod)
                flow = 236; rho = 1000; cp = 4.18
                power_list.append(flow * rho * cp * (Tprod - Tinj) / 1e9)
            spacing_to_total[spacing] = sum(power_list)
            spacing_to_tprod_avg[spacing] = sum(tprod_list) / len(tprod_list)

        df_opt = pd.DataFrame({
            "Spacing (m)": spacings,
            f"Total_{horizon_years}yr_MWyr": [spacing_to_total[s] for s in spacings],
            "Avg_Tprod(°C)": [spacing_to_tprod_avg[s] for s in spacings],
        })

        # charts
        def _mk():
            fig, ax = plt.subplots(figsize=(2.6, 1.7), dpi=DPI)
            ax.tick_params(labelsize=8); ax.grid(True, alpha=.25); return fig, ax
        bufs, caps = [], []
        totals = [spacing_to_total[s] for s in spacings]

        fig1, ax1 = _mk()
        ax1.plot(spacings, totals, marker="o", linewidth=1.8, markersize=2.8, color="#7B61FF")
        ax1.set_title(f"Total Energy (1–{horizon_years} yrs)", fontsize=9)
        ax1.set_xlabel("Spacing (m)", fontsize=8); ax1.set_ylabel("Energy (MW·yr)", fontsize=8)
        b = io.BytesIO(); fig1.savefig(b, format="png", dpi=DPI, bbox_inches="tight"); b.seek(0); plt.close(fig1)
        bufs.append(b); caps.append(f"Total Energy (1–{horizon_years} yrs)")

        fig2, ax2 = _mk()
        ax2.plot(spacings, np.cumsum(totals), marker="o", linewidth=1.8, markersize=2.8, color="#2CA02C")
        ax2.set_title("Cumulative Energy", fontsize=9)
        ax2.set_xlabel("Spacing (m)", fontsize=8); ax2.set_ylabel("Cumulative", fontsize=8)
        b = io.BytesIO(); fig2.savefig(b, format="png", dpi=DPI, bbox_inches="tight"); b.seek(0); plt.close(fig2)
        bufs.append(b); caps.append("Cumulative Energy")

        fig3, ax3 = _mk()
        ax3.plot(spacings, [spacing_to_tprod_avg[s] for s in spacings],
                 marker="o", linewidth=1.8, markersize=2.8, color="#FF7F0E")
        ax3.set_title(f"Avg Tprod (1–{horizon_years} yrs)", fontsize=9)
        ax3.set_xlabel("Spacing (m)", fontsize=8); ax3.set_ylabel("Temperature (°C)", fontsize=8)
        b = io.BytesIO(); fig3.savefig(b, format="png", dpi=DPI, bbox_inches="tight"); b.seek(0); plt.close(fig3)
        bufs.append(b); caps.append(f"Avg Tprod (1–{horizon_years} yrs)")

        # summary (best spacing)
        total_col = [c for c in df_opt.columns if c.startswith("Total_")][0]
        i_best = int(df_opt[total_col].idxmax())
        best_spacing = int(df_opt.iloc[i_best]["Spacing (m)"])
        best_total = float(df_opt.iloc[i_best][total_col])
        summary = (f"Spacing study across Years 1–{horizon_years}. "
                   f"Best spacing ≈ {best_spacing} m with total energy ≈ {best_total:.3f} MW·yr.")

        title = f"Spacing optimization — {model_key} — 1–{horizon_years}"

        say_ai(f"Optimization results for Years 1–{horizon_years}.")
        say_card(title,
                 images=bufs, captions=caps, table=df_opt, summary=summary)

        # --- log to history sidebar ---
        st.session_state.qa_history.append({
            "type": "optimization",
            "model": model_key,
            "horizon": horizon_years,
            "title": f"{model_key} · Optimization (1–{horizon_years} yrs)"
        })

    # -------- report builder --------
    def _explain_card(card: dict) -> str:
        if card.get("summary"): return card["summary"]
        title = (card.get("title") or "").lower()
        if "prediction" in title:
            return ("Predicted temperature distribution (left) and power vs. cumulative output (right). "
                    "Use these plots to understand expected production and energy yield at the chosen year.")
        if "optimization" in title:
            df = card.get("table")
            if isinstance(df, pd.DataFrame):
                tc = [c for c in df.columns if c.startswith("Total_")]
                if tc:
                    idx = int(df[tc[0]].idxmax())
                    return (f"Well spacing sensitivity. Highest total energy at spacing "
                            f"{int(df.iloc[idx]['Spacing (m)'])} m.")
        return ""

    def build_report_from_history() -> tuple[str, bytes]:
        """Return (filename, bytes) for the compiled report over all cards."""
        cards = [m["card"] for m in st.session_state.qa_messages if m.get("card")]
        if not cards:
            return None, None

        ts = datetime.now().strftime("%Y%m%d_%H%M")
        model = st.session_state.qa_ctx.get("model") or "-"
        title = f"Geothermal_Study_Report_{model}_{ts}"

        # Prefer DOCX; fallback to Markdown
        if DocxDocument:
            doc = DocxDocument()
            doc.add_heading("Geothermal Study Report", 0)
            doc.add_paragraph(f"Model: {model}")
            if st.session_state.qa_uploaded_name:
                doc.add_paragraph(f"Dataset: {st.session_state.qa_uploaded_name}")
            doc.add_paragraph(f"Generated: {datetime.now().isoformat(timespec='seconds')}")

            for i, c in enumerate(cards, 1):
                doc.add_heading(c.get("title", f"Result {i}"), level=1)
                expl = _explain_card(c)
                if expl: doc.add_paragraph(expl)

                # images
                for img in c.get("images") or []:
                    try:
                        img.seek(0)
                    except Exception:
                        pass
                    try:
                        if Inches:
                            doc.add_picture(img, width=Inches(4.8))
                        else:
                            doc.add_picture(img)
                    except Exception:
                        # ignore bad image
                        pass

                # table
                df = c.get("table")
                if isinstance(df, pd.DataFrame) and not df.empty:
                    t = doc.add_table(rows=1, cols=len(df.columns))
                    hdr = t.rows[0].cells
                    for j, col in enumerate(df.columns):
                        hdr[j].text = str(col)
                    for _, row in df.iterrows():
                        cells = t.add_row().cells
                        for j, val in enumerate(row):
                            cells[j].text = str(round(val, 4)) if isinstance(val, (float, np.floating)) else str(val)

            bio = io.BytesIO()
            doc.save(bio)
            bio.seek(0)
            return f"{title}.docx", bio.read()

        # Markdown fallback
        parts = [f"# Geothermal Study Report\n\nModel: {model}\n\n"
                 f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n"]
        for i, c in enumerate(cards, 1):
            parts.append(f"## {c.get('title', f'Result {i}')}\n")
            expl = _explain_card(c)
            if expl: parts.append(expl + "\n")
            df = c.get("table")
            if isinstance(df, pd.DataFrame) and not df.empty:
                parts.append("\n" + df.head(15).to_markdown(index=False) + "\n")
        md_bytes = "\n".join(parts).encode("utf-8")
        return f"{title}.md", md_bytes

    # -------- greet on first load --------
    if not st.session_state.qa_messages:
        say_ai("Hi! I can run a geothermal study. Do you want Prediction or Optimization?")
        st.session_state.qa_phase = "await_study"

    # -------- render stream (cards on RIGHT) --------
    def _render_card(card: dict):
        imgs = card.get("images") or []
        caps = card.get("captions") or []
        if imgs:
            cols = st.columns(min(len(imgs), 3), gap=GAP)
            for i, img in enumerate(imgs[:3]):
                with cols[i]:
                    st.image(img, caption=(caps[i] if i < len(caps) else None), width=CARD_IMG_W)
        if card.get("summary"):
            st.caption(card["summary"])
        if card.get("table") is not None:
            st.dataframe(card["table"], height=DF_HEIGHT, use_container_width=True)

    newest_card_idx = max([i for i, m in enumerate(st.session_state.qa_messages) if m.get("card")], default=-1)

    # header chips
    ctx = st.session_state.qa_ctx
    chips = []
    if ctx["study"]: chips.append(f"<span class='chip'>Study: {ctx['study'].title()}</span>")
    if ctx["model"]: chips.append(f"<span class='chip'>Model: {ctx['model']}</span>")
    if st.session_state.qa_uploaded_name: chips.append(f"<span class='chip'>📎 {st.session_state.qa_uploaded_name}</span>")
    if chips: st.markdown(" ".join(chips), unsafe_allow_html=True)

    for i, m in enumerate(st.session_state.qa_messages):
        if m.get("text") is not None:
            side = "user" if m["role"] == "user" else "ai"
            who  = "You" if side == "user" else "AI"
            st.markdown(
                f"<div class='chat-row {side}'><div class='bubble {m['role']}'><div class='who'>{who}</div>{m['text']}</div></div>",
                unsafe_allow_html=True
            )
        if m.get("card"):
            spacer, right = st.columns(RIGHT_SPLIT, gap=GAP)
            with right:
                with st.expander(m["card"].get("title", "Result"), expanded=(i == newest_card_idx)):
                    _render_card(m["card"])

    # show a download button if a report is already prepared
    if st.session_state.qa_report_bytes and st.session_state.qa_report_name:
        st.download_button(
            "⬇️ Download report",
            st.session_state.qa_report_bytes,
            file_name=st.session_state.qa_report_name,
            key="qa_report_dl_btn",
            use_container_width=False,
        )

    # -------- uploader (only when requested) --------
    if st.session_state.qa_phase == "await_file":
        st.info("Please upload the Data for the selected model.")
        uploaded = st.file_uploader("Upload Data", type="csv", key="qa_upload_once")
        if uploaded is not None:
            st.session_state.qa_uploaded_df = pd.read_csv(uploaded)
            st.session_state.qa_uploaded_name = uploaded.name
            say_ai("Data received. How many years simulation You want (1–25)?")
            st.session_state.qa_phase = "await_year"

    # -------- input --------
    st.markdown("<div class='sticky'>", unsafe_allow_html=True)
    with st.form("qa_input_form", clear_on_submit=True):
        user_msg = st.text_input("Type here…")
        sent = st.form_submit_button("Send")
    st.markdown("</div>", unsafe_allow_html=True)

    # -------- controller --------
    def handle_user_turn(message: str):
        say_user(message)
        phase = st.session_state.qa_phase
        ctx = st.session_state.qa_ctx
        mlow = message.lower()

        # --- report request (can be asked anytime) ---
        if any(k in mlow for k in ["report", "download report", "pdf report", "make report"]):
            fname, fbytes = build_report_from_history()
            if not fbytes:
                say_ai("I don’t have any results yet to compile. Run a prediction or optimization first.")
            else:
                st.session_state.qa_report_name = fname
                st.session_state.qa_report_bytes = fbytes
                say_ai("Report is ready. Use Download report below.")

                # optional: also log report creation in history
                st.session_state.qa_history.append({
                    "type": "report",
                    "model": ctx.get("model") or "-",
                    "title": f"📄 Report generated ({fname})"
                })
            return

        if phase in ("start", "await_study"):
            study = _parse_study(message)
            if not study:
                say_ai("Please choose Prediction or Optimization.")
                st.session_state.qa_phase = "await_study"; return
            ctx["study"] = study
            say_ai("Great. Which prediction model should I use:20×11, 36×19,67×37, or 130×73?")
            st.session_state.qa_phase = "await_model"; return

        if phase == "await_model":
            model = _parse_model(message)
            if model not in GRID_TO_MODEL:
                say_ai("Please reply with one of: 20×11,36×19, 67×37, 130×73,.")
                return
            ctx["model"] = model
            say_ai(f"Model {model} selected. Please upload the Data for this model.")
            st.session_state.qa_phase = "await_file"; return

        if phase == "await_year":
            year = _parse_year_1_25(message)
            if not year:
                say_ai("Please give a single year between 1 and 25.")
                return
            ctx["year"] = year
            st.session_state.qa_phase = "ready"

        if phase == "ask":
            # allow starting a new flow from free text
            study = _parse_study(message); model = _parse_model(message); year = _parse_year_1_25(message)
            if study and not ctx["study"]:
                ctx["study"] = study; say_ai("Which model: 20×11,36×19, 67×37, or 130×73?")
                st.session_state.qa_phase = "await_model"; return
            if model and not ctx["model"]:
                ctx["model"] = model; say_ai("Got it. Please upload the Data for this model.")
                st.session_state.qa_phase = "await_file"; return
            if year and st.session_state.qa_uploaded_df is not None:
                ctx["year"] = year; st.session_state.qa_phase = "ready"
            else:
                say_ai("To begin a new run, tell me Prediction or Optimization, then the model, then upload the Data.")
                return

        if st.session_state.qa_phase == "ready":
            df = st.session_state.qa_uploaded_df
            if df is None:
                say_ai("I still need the Data. Please upload it.")
                st.session_state.qa_phase = "await_file"; return

            if ctx["study"] == "PREDICTION":
                _run_prediction(df, ctx["year"])
            else:
                _run_optimization(df, ctx["year"])

            st.session_state.qa_phase = "ask"
            # keep chosen model for convenience
            st.session_state.qa_ctx = {"study": None, "model": ctx["model"], "year": None}

    if sent and user_msg:
        handle_user_turn(user_msg)
        st.rerun()
    
# TAB 4 — Document Chat + Convert-to-CSV (two options)
# =========================================================
with tab4:
    # ---- optional deps; all graceful fallbacks ----
    try: import pdfplumber
    except Exception: pdfplumber = None
    try:
        from docx import Document as DocxDocument
    except Exception:
        DocxDocument = None
    try:
        from pptx import Presentation
    except Exception:
        Presentation = None
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        SentenceTransformer = None
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception:
        TfidfVectorizer = None; cosine_similarity = None
    try:
        from groq import Groq
    except Exception:
        Groq = None

    # ---------- state ----------
    if "doc_messages" not in st.session_state:
        st.session_state.doc_messages = []
    if "doc_library" not in st.session_state:
        st.session_state.doc_library = {
            "files": [], "raw": {}, "chunks": [], "metas": [],
            "embeddings": None, "backend": None, "vectorizer": None
        }
    if "doc_indexed_names" not in st.session_state:
        st.session_state.doc_indexed_names = set()
    if "sbert_model" not in st.session_state:
        st.session_state.sbert_model = None
    if "groq_client" not in st.session_state:
        api = st.secrets.get("GROQ_API_KEY")
        st.session_state.groq_client = Groq(api_key=api) if (Groq and api) else None

    # ---------- styles ----------
    st.markdown("""
    <style>
      .doc-row { display:flex; margin:8px 0; }
      .doc-row.user { justify-content:flex-end; }
      .doc-row.ai   { justify-content:flex-start; }
      .doc-bubble {
        max-width:96%; border-radius:12px; padding:10px;
        background:#F7F7FB; border:1px solid #ECECF1; box-shadow:0 1px 2px rgba(0,0,0,.04);
      }
      .doc-bubble.user { background:#E8F0FE; border-color:#DBE7FF; }
      .chip { display:inline-flex; gap:6px; align-items:center; padding:5px 10px;
        background:#EEF2FF; border:1px solid #E0E7FF; border-radius:999px; font-size:12.5px; margin-bottom:6px; }
      .sticky-right { position: sticky; bottom: 0; background: white; padding-top: 8px; }
    </style>
    """, unsafe_allow_html=True)

    # ---------- tiny helpers ----------
    def say_user(t: str): st.session_state.doc_messages.append({"role": "user", "text": t})
    def say_ai(t: str):   st.session_state.doc_messages.append({"role": "assistant", "text": t})

    def _load_sbert():
        if st.session_state.sbert_model is None and SentenceTransformer:
            st.session_state.sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

    def chunk_text(text: str, chunk_size=1200, overlap=200):
        text = re.sub(r"\s+", " ", text).strip()
        if not text: return []
        out, start = [], 0
        while start < len(text):
            end = start + chunk_size
            out.append(text[start:end])
            start = max(0, end - overlap)
        return out

    def extract_text_from_bytes(name: str, data: bytes) -> str:
        lower = name.lower(); buf = io.BytesIO(data)
        try:
            if lower.endswith(".pdf") and pdfplumber:
                pages = []
                with pdfplumber.open(buf) as pdf:
                    for pg in pdf.pages: pages.append(pg.extract_text() or "")
                return "\n\n".join(pages)
            if lower.endswith(".docx") and DocxDocument:
                doc = DocxDocument(buf); return "\n".join(p.text for p in doc.paragraphs)
            if lower.endswith(".pptx") and Presentation:
                prs = Presentation(buf); slides=[]
                for s in prs.slides:
                    t=[]; 
                    for sh in s.shapes:
                        if hasattr(sh, "text_frame") and sh.text_frame: t.append(sh.text_frame.text)
                    slides.append("\n".join(t))
                return "\n\n".join(slides)
            if lower.endswith(".csv"):
                df = pd.read_csv(buf); return df.to_csv(index=False)
            if lower.endswith(".xlsx") or lower.endswith(".xls"):
                try: df = pd.read_excel(buf)
                except Exception:
                    xls = pd.ExcelFile(buf); df = pd.concat([xls.parse(s) for s in xls.sheet_names], ignore_index=True)
                return df.to_csv(index=False)
            if lower.endswith(".txt"):
                try: return data.decode("utf-8")
                except Exception: return data.decode("latin-1", errors="ignore")
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return ""

    # index + embeddings
    def _rebuild_embeddings():
        lib = st.session_state.doc_library; chunks = lib["chunks"]
        if not chunks: lib["embeddings"]=None; lib["backend"]=None; lib["vectorizer"]=None; return
        if SentenceTransformer:
            _load_sbert(); embs = st.session_state.sbert_model.encode(chunks, show_progress_bar=False, normalize_embeddings=True)
            lib["embeddings"]=embs; lib["backend"]="sbert"; lib["vectorizer"]=None
        else:
            if not TfidfVectorizer: lib["embeddings"]=None; lib["backend"]=None; lib["vectorizer"]=None; return
            vec = TfidfVectorizer(min_df=1, stop_words="english")
            X = vec.fit_transform(chunks)
            lib["embeddings"]=X; lib["backend"]="tfidf"; lib["vectorizer"]=vec

    def _index_files(files):
        added = 0
        for f in files:
            if f.name in st.session_state.doc_indexed_names: continue
            raw = f.read(); name = f.name; ext = os.path.splitext(name)[1].lower()
            text = extract_text_from_bytes(name, raw); chs = chunk_text(text)
            for i, ch in enumerate(chs):
                st.session_state.doc_library["chunks"].append(ch)
                st.session_state.doc_library["metas"].append({"file": name, "chunk_id": i})
            st.session_state.doc_library["files"].append({"name": name, "size": len(raw), "ext": ext})
            st.session_state.doc_library["raw"][name] = raw
            st.session_state.doc_indexed_names.add(name); added += 1
        if added: _rebuild_embeddings(); st.toast(f"Indexed {added} file(s)")

    def _retrieve(query, top_k=6):
        lib = st.session_state.doc_library
        if not lib["chunks"]: return []
        if lib["backend"] == "sbert":
            q = st.session_state.sbert_model.encode([query], normalize_embeddings=True)
            sims = (lib["embeddings"] @ q.T).ravel()
        else:
            q = lib["vectorizer"].transform([query]); sims = cosine_similarity(lib["embeddings"], q).ravel()
        idx = np.argsort(-sims)[:top_k]
        return [(lib["chunks"][i], lib["metas"][i], float(sims[i])) for i in idx]

    def _answer_with_llm(question, contexts):
        client = st.session_state.groq_client
        if not client: return None
        ctx = ""
        for i, (txt, meta, _) in enumerate(contexts, 1):
            ctx += f"[{i}] File: {meta['file']}\n{txt}\n\n"
        sys = "Answer strictly from the provided context. Be concise and cite files inline."
        try:
            r = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                temperature=0.2,
                messages=[{"role":"system","content":sys},
                          {"role":"user","content":f"Question: {question}\n\nContext:\n{ctx}\n\nAnswer:"}],
            ); return r.choices[0].message.content.strip()
        except Exception: return None

    def _answer_extractive(contexts):
        bullets=[]
        for txt, meta, _ in contexts[:4]:
            snip = txt.strip(); 
            if len(snip)>220: snip = snip[:220].rsplit(" ",1)[0]+"…"
            bullets.append(f"- {meta['file']}: {snip}")
        return "Here’s what your documents say:\n" + "\n".join(bullets)

    def answer_question(q: str):
        if not q.strip(): return
        st.session_state.doc_messages.append({"role":"user","text":q})
        hits = _retrieve(q, top_k=6)
        if not hits:
            st.session_state.doc_messages.append({"role":"assistant","text":"Please upload at least one document first."})
            return
        ans = _answer_with_llm(q, hits) or _answer_extractive(hits)
        st.session_state.doc_messages.append({"role":"assistant","text":ans})

    # converters
    def _to_single_text_csv(name, raw):
        text = extract_text_from_bytes(name, raw)
        rows = [p.strip() for p in re.split(r"\n{1,}", text) if p.strip()]
        df = pd.DataFrame({"text": rows})
        return os.path.splitext(name)[0] + "_text.csv", df.to_csv(index=False).encode("utf-8"), df.head(12)

    def _docx_tables_to_csvs(name, raw):
        outs=[]; 
        if not DocxDocument: return outs
        doc = DocxDocument(io.BytesIO(raw))
        for ti, t in enumerate(doc.tables, 1):
            data = [[cell.text for cell in row.cells] for row in t.rows]
            if not data: continue
            df = pd.DataFrame(data)
            outs.append((f"{os.path.splitext(name)[0]}_table{ti}.csv", df.to_csv(index=False, header=False).encode("utf-8"), df.head(8)))
        return outs

    def _pdf_tables_to_csvs(name, raw):
        outs=[]; 
        if not pdfplumber: return outs
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            ti=1
            for p in pdf.pages:
                try: tables = p.extract_tables() or []
                except Exception: tables = []
                for tbl in tables:
                    if not tbl: continue
                    df = pd.DataFrame(tbl)
                    outs.append((f"{os.path.splitext(name)[0]}_table{ti}.csv", df.to_csv(index=False, header=False).encode("utf-8"), df.head(8))); ti+=1
        return outs

    def _excel_to_csvs(name, raw):
        outs=[]; xls = pd.ExcelFile(io.BytesIO(raw))
        for sheet in xls.sheet_names:
            df = xls.parse(sheet)
            outs.append((f"{os.path.splitext(name)[0]}_{sheet}.csv", df.to_csv(index=False).encode("utf-8"), df.head(8)))
        return outs

    def convert_file_to_csv(name, mode):
        lib = st.session_state.doc_library; raw = lib["raw"].get(name)
        if not raw: return []
        ext = os.path.splitext(name)[1].lower(); outs=[]
        if mode == "text": outs.append(_to_single_text_csv(name, raw)); return outs
        if ext in (".xlsx",".xls"): outs.extend(_excel_to_csvs(name, raw))
        elif ext == ".docx": outs.extend(_docx_tables_to_csvs(name, raw))
        elif ext == ".pdf": outs.extend(_pdf_tables_to_csvs(name, raw))
        elif ext == ".csv":
            df = pd.read_csv(io.BytesIO(raw))
            outs.append((name, df.to_csv(index=False).encode("utf-8"), df.head(8)))
        elif ext in (".pptx",".txt"): outs.append(_to_single_text_csv(name, raw))
        else: outs.append(_to_single_text_csv(name, raw))
        return outs

    # ---------- UI ----------
    st.subheader("📄 Document Tools")
    ask_tab, convert_tab = st.tabs(["🔎 Ask & summarize", "🧰 Convert to CSV"])

    # Ask tab
    with ask_tab:
        cA, cB = st.columns([2.2, 1.6], gap="large")
        with cA:
            lib = st.session_state.doc_library
            st.markdown(f"<span class='chip'>Files: {len(lib['files'])}</span> "
                        f"<span class='chip'>Chunks: {len(lib['chunks'])}</span> "
                        f"<span class='chip'>Search: {lib['backend'] or '—'}</span>", unsafe_allow_html=True)
            if lib["files"]:
                st.caption("Uploaded:" + "  •  ".join(f['name'] for f in lib["files"]))
            box = st.container()
            with box:
                for m in st.session_state.doc_messages:
                    who = "You" if m["role"]=="user" else "AI"
                    side = "user" if m["role"]=="user" else "ai"
                    st.markdown(f"<div class='doc-row {side}'><div class='doc-bubble {m['role']}'><b>{who}:</b><br>{m['text']}</div></div>", unsafe_allow_html=True)
        with cB:
            up = st.file_uploader("Drop files (PDF, DOCX, PPTX, CSV, XLSX, TXT)",
                                  type=["pdf","docx","pptx","csv","xlsx","xls","txt"],
                                  accept_multiple_files=True, key="doc_up_ask", label_visibility="collapsed")
            if up: _index_files(up)
            st.divider(); st.markdown("### Ask a question")
            st.markdown('<div class="sticky-right">', unsafe_allow_html=True)
            with st.form("doc_q_form", clear_on_submit=True):
                q = st.text_area("Question", height=110, placeholder="Ask about your documents…")
                send = st.form_submit_button("Send")
            st.markdown("</div>", unsafe_allow_html=True)
            cc1, cc2 = st.columns(2)
            with cc1:
                if st.button("🧹 Clear library"):
                    st.session_state.doc_library = {"files": [], "raw": {}, "chunks": [], "metas": [], "embeddings": None, "backend": None, "vectorizer": None}
                    st.session_state.doc_indexed_names = set(); st.success("Library cleared.")
            with cc2:
                if st.button("🗑 Clear chat"):
                    st.session_state.doc_messages = []; st.success("Chat cleared.")
            if send and q:
                answer_question(q); st.rerun()

    # Convert tab
    with convert_tab:
        colL, colR = st.columns([1.6, 1.4], gap="large")
        with colL:
            upc = st.file_uploader("Add files to convert (PDF, DOCX, PPTX, CSV, XLSX, TXT)",
                                   type=["pdf","docx","pptx","csv","xlsx","xls","txt"],
                                   accept_multiple_files=True, key="doc_up_conv", label_visibility="collapsed")
            if upc: _index_files(upc)
            if st.session_state.doc_library["files"]:
                file_names = [f["name"] for f in st.session_state.doc_library["files"]]
                pick = st.selectbox("File", options=file_names, index=0, key="conv_pick")
                mode = st.radio("Conversion", options=["text","tables"], index=0, horizontal=True)
                if st.button("Convert", type="primary"):
                    outs = convert_file_to_csv(pick, mode)
                    if not outs: st.warning("No CSV could be produced.")
                    st.session_state["conv_outputs"] = outs
            else:
                st.info("Upload a file to enable conversion.")
        with colR:
            st.markdown("### Downloads")
            outs = st.session_state.get("conv_outputs") or []
            if not outs:
                st.caption("No CSVs yet. Choose a file and click Convert.")
            else:
                for i, (out_name, csv_bytes, preview) in enumerate(outs):
                    st.download_button(f"⬇️ Download {out_name}", csv_bytes, file_name=out_name,
                                       use_container_width=True, key=f"dl_{out_name}_{i}")
                    if isinstance(preview, pd.DataFrame):
                        st.dataframe(preview, use_container_width=True, height=160)
                    st.markdown("---")