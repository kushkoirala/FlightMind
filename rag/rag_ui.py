#!/usr/bin/env python3
"""Gradio chat UI for the FlightMind RAG pipeline.

The web server starts instantly on port 7860 (lightweight).
The heavy backend (LLM + index + embedder) is loaded/unloaded
via Start/Stop buttons in the UI — no CLI needed.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np

from rag_cli import (
    load_index,
    retrieve,
    build_prompt,
    build_general_prompt,
    answer_indicates_missing_context,
)

# ---------------------------------------------------------------------------
# Backend state
# ---------------------------------------------------------------------------
_state = {
    "embeddings": None,
    "metadata": None,
    "settings": {},
    "embedder": None,
    "llm": None,
    "status": "stopped",   # stopped | loading | ready
    "status_msg": "",
    "chunk_count": 0,
}
_lock = threading.Lock()
_cli_args: argparse.Namespace = None

DEFAULTS = dict(
    top_k=8,
    max_context_chars=1400,
    max_tokens=512,
    temperature=0.0,
    top_p=0.9,
    repeat_penalty=1.15,
    allow_general_knowledge=True,
    general_fallback_threshold=0.72,
)


def is_ready() -> bool:
    return _state["status"] == "ready"


# ---------------------------------------------------------------------------
# Load / Unload
# ---------------------------------------------------------------------------

def _do_load():
    """Heavy loading in background thread."""
    import torch
    from sentence_transformers import SentenceTransformer
    from llama_cpp import Llama

    args = _cli_args
    try:
        _state["status"] = "loading"
        _state["status_msg"] = "Loading index..."

        index_dir = Path(args.index_dir)
        embeddings, metadata, settings = load_index(index_dir)
        _state["embeddings"] = embeddings
        _state["metadata"] = metadata
        _state["settings"] = settings
        _state["chunk_count"] = len(metadata)
        _state["status_msg"] = f"Index loaded ({len(metadata):,} chunks). Loading embedding model..."

        emb_model = settings.get("embedding_model", "BAAI/bge-small-en-v1.5")
        _state["embedder"] = SentenceTransformer(emb_model)
        _state["status_msg"] = "Embedding model loaded. Loading LLM..."

        cpu_count = os.cpu_count() or 8
        n_threads = min(16, max(4, cpu_count // 3))
        llama_kwargs = dict(
            model_path=args.model,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            n_batch=1024,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            verbose=False,
        )
        # flash_attn / offload_kqv can cause [Errno 22] on some Windows builds
        if args.flash_attn:
            llama_kwargs["flash_attn"] = True
        try:
            _state["llm"] = Llama(**llama_kwargs)
        except OSError:
            # Retry without flash_attn if it caused the error
            llama_kwargs.pop("flash_attn", None)
            _state["status_msg"] = "Retrying without flash attention..."
            _state["llm"] = Llama(**llama_kwargs)

        _state["status"] = "ready"
        _state["status_msg"] = ""
        print("Backend ready.")
    except Exception as e:
        _state["status"] = "stopped"
        _state["status_msg"] = f"Load failed: {e}"
        print(f"Load error: {e}")


def _do_unload():
    """Free all heavy resources."""
    _state["status"] = "stopped"
    _state["llm"] = None
    _state["embedder"] = None
    _state["embeddings"] = None
    _state["metadata"] = None
    _state["settings"] = {}
    _state["chunk_count"] = 0
    _state["status_msg"] = ""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    print("Backend unloaded.")


# ---------------------------------------------------------------------------
# Core answer logic
# ---------------------------------------------------------------------------

def _generate(prompt: str, max_tokens: int, temperature: float,
              top_p: float, repeat_penalty: float) -> str:
    output = _state["llm"](
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty,
        stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
    )
    text = output["choices"][0]["text"].strip()
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"</think>\s*", "", text).strip()
    return text


def answer_question(question, top_k, max_tokens, temperature,
                    top_p, repeat_penalty, max_context_chars,
                    allow_general, fallback_threshold):
    retrieved = retrieve(
        query=question,
        embeddings=_state["embeddings"],
        metadata=_state["metadata"],
        embedder=_state["embedder"],
        top_k=top_k,
    )

    fallback_reason = ""
    used_retrieved = bool(retrieved)

    if not retrieved:
        if not allow_general:
            return "No retrieval results found.", ""
        used_retrieved = False
        fallback_reason = "no retrieval hits"
    else:
        best_score = retrieved[0]["score"]
        if allow_general and fallback_threshold > 0 and best_score < fallback_threshold:
            used_retrieved = False
            fallback_reason = f"low retrieval score ({best_score:.4f} < {fallback_threshold:.4f})"

    if used_retrieved:
        prompt = build_prompt(question=question, retrieved=retrieved,
                              max_context_chars=max_context_chars,
                              allow_general_knowledge=False)
    else:
        prompt = build_general_prompt(question)

    with _lock:
        answer = _generate(prompt, max_tokens, temperature, top_p, repeat_penalty)

    if used_retrieved and allow_general and answer_indicates_missing_context(answer):
        fallback_reason = "RAG answer reported insufficient context"
        used_retrieved = False
        with _lock:
            answer = _generate(build_general_prompt(question),
                               max_tokens, temperature, top_p, repeat_penalty)

    sources_md = ""
    if used_retrieved and retrieved:
        lines = []
        for item in retrieved:
            rank = item.get("rank", 0)
            score = item.get("score", 0.0)
            source = item.get("source") or "unknown"
            domain = item.get("domain") or "unknown"
            fname = Path(item.get("file", "")).name
            line_no = item.get("line", "")
            lines.append(f"**[{rank}]** score={score:.4f} | {domain} | `{fname}:{line_no}` | source={source}")
        sources_md = "\n\n".join(lines)
    else:
        sources_md = "*No local sources used*"
        if fallback_reason:
            sources_md += f" ({fallback_reason})"

    return answer, sources_md


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="PackScale AI — RAG Assistant") as demo:
        # ---- Header ----
        gr.HTML("""
        <script>
        // Inject gap-killer into the Gradio app wrapper after Svelte renders
        requestAnimationFrame(function fix() {
          var app = document.querySelector('.gradio-container');
          if (!app) { requestAnimationFrame(fix); return; }
          // Walk up and kill gaps/padding on all wrappers
          var el = app;
          while (el && el !== document.body) {
            el.style.setProperty('gap', '0', 'important');
            el.style.setProperty('padding-top', '0', 'important');
            el = el.parentElement;
          }
          // Also target the app's direct flex children
          var kids = app.querySelectorAll(':scope > div, :scope > div > div');
          kids.forEach(function(k) {
            k.style.setProperty('gap', '0', 'important');
            k.style.setProperty('padding', '0', 'important');
          });
        });
        </script>
        <div class="ps-header">
          <div class="ps-logo">
            <svg width="32" height="28" viewBox="0 0 44 40" fill="none">
              <rect x="2" y="6" width="16" height="16" rx="2" fill="#DC2626" opacity="0.9"/>
              <rect x="20" y="18" width="18" height="18" rx="2" fill="#DC2626" opacity="0.45"/>
              <polygon points="18,9 27,18 9,18" fill="#FFFFFF"/>
            </svg>
            <span class="ps-logo-text">PACKSCALE <span class="ps-ai">AI</span></span>
          </div>
          <span class="ps-subtitle">RAG Knowledge Assistant</span>
        </div>
        """)

        # ---- Stopped panel ----
        with gr.Column(visible=True, elem_classes=["ps-stopped"]) as stopped_panel:
            status_display = gr.Markdown(
                "Backend is stopped. Click **Start** to load the model and index.",
                elem_classes=["ps-status"],
            )
            start_btn = gr.Button("Start Backend", variant="primary", size="lg",
                                  elem_classes=["ps-start-btn"])
            loading_msg = gr.Markdown("", elem_classes=["ps-loading"])

        # ---- Running panel (chat + settings) ----
        with gr.Column(visible=False) as running_panel:
            info_bar = gr.Markdown("", elem_classes=["ps-info-bar"])

            with gr.Row():
                with gr.Column(scale=4):
                    chatbot = gr.Chatbot(
                        height=520,
                        layout="bubble",
                        buttons=["copy"],
                        placeholder="Ask any aviation question...",
                        elem_classes=["ps-chatbot"],
                    )
                    with gr.Row():
                        msg = gr.Textbox(
                            placeholder="Type your question here...",
                            show_label=False,
                            scale=6,
                            container=False,
                            elem_classes=["ps-input"],
                        )
                        send_btn = gr.Button("Send", variant="primary", scale=1,
                                             elem_classes=["ps-send-btn"])

                    with gr.Accordion("Retrieved Sources", open=False,
                                      elem_classes=["ps-accordion"]):
                        sources_display = gr.Markdown(
                            value="*Sources will appear here after a question.*",
                            elem_classes=["ps-sources"],
                        )

                with gr.Column(scale=1, min_width=240, elem_classes=["ps-sidebar"]):
                    gr.Markdown("### Settings")
                    top_k = gr.Slider(1, 20, step=1, value=DEFAULTS["top_k"], label="Top-K Chunks")
                    max_context_chars = gr.Slider(400, 3000, step=100, value=DEFAULTS["max_context_chars"], label="Max Context Chars")
                    max_tokens = gr.Slider(64, 1024, step=64, value=DEFAULTS["max_tokens"], label="Max Tokens")
                    temperature = gr.Slider(0.0, 1.0, step=0.05, value=DEFAULTS["temperature"], label="Temperature")
                    top_p = gr.Slider(0.1, 1.0, step=0.05, value=DEFAULTS["top_p"], label="Top-P")
                    repeat_penalty = gr.Slider(1.0, 1.5, step=0.05, value=DEFAULTS["repeat_penalty"], label="Repeat Penalty")
                    allow_general = gr.Checkbox(value=DEFAULTS["allow_general_knowledge"], label="Allow General Knowledge")
                    fallback_threshold = gr.Slider(0.0, 1.0, step=0.02, value=DEFAULTS["general_fallback_threshold"], label="Fallback Threshold")
                    clear_btn = gr.Button("Clear Chat", elem_classes=["ps-clear-btn"])
                    gr.HTML('<div class="ps-divider"></div>')
                    stop_btn = gr.Button("Stop Backend", variant="stop",
                                         elem_classes=["ps-stop-btn"])

        # ---- Event handlers ----

        def on_start():
            """Kick off background loading, swap to loading state."""
            if _state["status"] == "ready":
                return (
                    gr.update(visible=False),
                    gr.update(visible=True),
                    f"Qwen3-8B over **{_state['chunk_count']:,}** indexed chunks | Ready",
                    "",
                )
            _state["status"] = "loading"
            threading.Thread(target=_do_load, daemon=True).start()
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                "**Loading...** This takes about 90 seconds. Refresh the page to check.",
            )

        def on_poll_status():
            """Called by a timer to check if loading finished."""
            if _state["status"] == "ready":
                return (
                    gr.update(visible=False),
                    gr.update(visible=True),
                    f"Qwen3-8B over **{_state['chunk_count']:,}** indexed chunks | Ready",
                    "",
                    "**Status:** Backend is running.",
                )
            elif _state["status"] == "loading":
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    "",
                    f"**Loading...** {_state['status_msg']}",
                    f"**Status:** Loading... {_state['status_msg']}",
                )
            else:
                msg = _state["status_msg"] or "Backend is stopped. Click Start to load the model and index."
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    "",
                    "",
                    f"**Status:** {msg}",
                )

        def on_stop():
            _do_unload()
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                "",
                "**Status:** Backend stopped. GPU memory freed.",
            )

        def chat_fn(message, history, top_k, max_tokens, temperature,
                     top_p, repeat_penalty, max_context_chars,
                     allow_general, fallback_threshold):
            if not message.strip():
                return "", history, ""
            if not is_ready():
                history = history + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": "Backend is not running. Please click Start first."},
                ]
                return "", history, ""

            answer, sources_md = answer_question(
                question=message.strip(),
                top_k=int(top_k),
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                repeat_penalty=float(repeat_penalty),
                max_context_chars=int(max_context_chars),
                allow_general=bool(allow_general),
                fallback_threshold=float(fallback_threshold),
            )
            history = history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": answer},
            ]
            return "", history, sources_md

        # Wire start button
        start_btn.click(
            fn=on_start,
            outputs=[stopped_panel, running_panel, info_bar, loading_msg],
        )

        # Wire stop button
        stop_btn.click(
            fn=on_stop,
            outputs=[stopped_panel, running_panel, info_bar, loading_msg, status_display],
        )

        # Poll timer — checks loading status every 3 seconds
        timer = gr.Timer(3)
        timer.tick(
            fn=on_poll_status,
            outputs=[stopped_panel, running_panel, info_bar, loading_msg, status_display],
        )

        # Wire chat
        chat_inputs = [msg, chatbot, top_k, max_tokens, temperature,
                       top_p, repeat_penalty, max_context_chars,
                       allow_general, fallback_threshold]
        chat_outputs = [msg, chatbot, sources_display]
        msg.submit(fn=chat_fn, inputs=chat_inputs, outputs=chat_outputs)
        send_btn.click(fn=chat_fn, inputs=chat_inputs, outputs=chat_outputs)
        clear_btn.click(
            lambda: ([], "", "*Sources will appear here after a question.*"),
            outputs=[chatbot, msg, sources_display],
        )

    return demo


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="PackScale AI — RAG Assistant")
    p.add_argument("--index-dir", default=os.environ.get("RAG_INDEX_DIR", "index/full_optimized"))
    p.add_argument("--model", default=os.environ.get("RAG_MODEL_PATH", "models/Qwen3-8B-Q4_K_M.gguf"))
    p.add_argument("--n-ctx", type=int, default=8192)
    p.add_argument("--n-gpu-layers", type=int, default=-1)
    p.add_argument("--flash-attn", action="store_true", default=True)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="0.0.0.0")
    return p.parse_args()


def main():
    global _cli_args
    _cli_args = parse_args()

    demo = build_ui()
    print(f"PackScale AI — RAG Assistant — http://0.0.0.0:{_cli_args.port}")
    tailscale_ip = os.environ.get("RAG_TAILSCALE_IP")
    if tailscale_ip:
        print(f"Tailscale: http://{tailscale_ip}:{_cli_args.port}")
    print("Backend will load when you click Start in the UI.")
    # PackScale AI theme — matches index.html brand identity
    ps_theme = gr.themes.Base(
        primary_hue=gr.themes.Color(
            c50="#FEF2F2", c100="#FEE2E2", c200="#FECACA", c300="#FCA5A5",
            c400="#F87171", c500="#DC2626", c600="#DC2626", c700="#B91C1C",
            c800="#991B1B", c900="#7F1D1D", c950="#450A0A",
        ),
        secondary_hue=gr.themes.Color(
            c50="#F8FAFC", c100="#F1F5F9", c200="#E2E8F0", c300="#CBD5E1",
            c400="#94A3B8", c500="#64748B", c600="#475569", c700="#334155",
            c800="#1E293B", c900="#0F172A", c950="#020617",
        ),
        neutral_hue=gr.themes.Color(
            c50="#F8FAFC", c100="#F1F5F9", c200="#E2E8F0", c300="#CBD5E1",
            c400="#94A3B8", c500="#64748B", c600="#475569", c700="#334155",
            c800="#1E293B", c900="#0F172A", c950="#020617",
        ),
        font=gr.themes.GoogleFont("DM Sans"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    ).set(
        # Dark mode colors matching PackScale navy
        body_background_fill="#0F172A",
        body_background_fill_dark="#0F172A",
        body_text_color="#F8FAFC",
        body_text_color_dark="#F8FAFC",
        body_text_color_subdued="#94A3B8",
        body_text_color_subdued_dark="#94A3B8",
        block_background_fill="#1E293B",
        block_background_fill_dark="#1E293B",
        block_border_color="rgba(148, 163, 184, 0.1)",
        block_border_color_dark="rgba(148, 163, 184, 0.1)",
        block_label_background_fill="#0F172A",
        block_label_background_fill_dark="#0F172A",
        block_label_text_color="#94A3B8",
        block_label_text_color_dark="#94A3B8",
        block_title_text_color="#F8FAFC",
        block_title_text_color_dark="#F8FAFC",
        border_color_primary="rgba(220, 38, 38, 0.3)",
        border_color_primary_dark="rgba(220, 38, 38, 0.3)",
        background_fill_primary="#1E293B",
        background_fill_primary_dark="#1E293B",
        background_fill_secondary="#0F172A",
        background_fill_secondary_dark="#0F172A",
        input_background_fill="#1E293B",
        input_background_fill_dark="#1E293B",
        input_border_color="rgba(148, 163, 184, 0.15)",
        input_border_color_dark="rgba(148, 163, 184, 0.15)",
        input_border_color_focus="rgba(220, 38, 38, 0.5)",
        input_border_color_focus_dark="rgba(220, 38, 38, 0.5)",
        input_placeholder_color="#64748B",
        input_placeholder_color_dark="#64748B",
        button_primary_background_fill="#DC2626",
        button_primary_background_fill_dark="#DC2626",
        button_primary_background_fill_hover="#B91C1C",
        button_primary_background_fill_hover_dark="#B91C1C",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_dark="transparent",
        button_secondary_border_color="rgba(148, 163, 184, 0.3)",
        button_secondary_border_color_dark="rgba(148, 163, 184, 0.3)",
        button_secondary_text_color="#F8FAFC",
        button_secondary_text_color_dark="#F8FAFC",
        slider_color="#DC2626",
        slider_color_dark="#DC2626",
        checkbox_background_color="#1E293B",
        checkbox_background_color_dark="#1E293B",
        checkbox_background_color_selected="#DC2626",
        checkbox_background_color_selected_dark="#DC2626",
        checkbox_border_color="rgba(148, 163, 184, 0.3)",
        checkbox_border_color_dark="rgba(148, 163, 184, 0.3)",
        shadow_spread="0px",
        block_shadow="none",
        block_shadow_dark="none",
        block_radius="12px",
        block_padding="0.5rem",
        button_large_radius="8px",
        button_small_radius="6px",
        input_radius="8px",
        loader_color="#DC2626",
        loader_color_dark="#DC2626",
        color_accent="#DC2626",
        color_accent_soft="rgba(220, 38, 38, 0.1)",
        color_accent_soft_dark="rgba(220, 38, 38, 0.1)",
    )

    ps_css = """
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ═══ GLOBAL — kill Gradio's default spacing ═══ */
    gradio-app {
        background: #0F172A !important;
    }
    .gradio-container {
        max-width: 100% !important;
        padding: 0 1.5rem !important;
        margin: 0 !important;
        background: #0F172A !important;
    }
    .contain {
        background: #0F172A !important;
    }
    /* Kill Gradio's vertical gaps on every flex wrapper */
    .gradio-container > div,
    .gradio-container > div > div,
    .gradio-container > div > div > div,
    .gradio-container .flex {
        gap: 0 !important;
    }
    /* Tighten column/row gaps inside panels */
    .gradio-column {
        gap: 0.35rem !important;
    }
    .gradio-row {
        gap: 0.75rem !important;
    }
    /* Target the Blocks root wrapper (#component-0) directly */
    #component-0 {
        padding: 0 !important;
        gap: 0 !important;
        display: flex !important;
        flex-direction: column !important;
    }
    /* Kill margin/padding on ALL direct children of the root */
    #component-0 > * {
        margin: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
    }
    /* Reset all blocks' margin */
    .gradio-container .block {
        margin: 0 !important;
    }
    /* Gradio adds min-height to the main wrapper — remove it */
    .gradio-container .main {
        min-height: 0 !important;
        padding: 0 !important;
        gap: 0 !important;
    }

    /* ═══ SUBTLE GRID (matching packscale.ai) ═══ */
    gradio-app::before {
        content: '';
        position: fixed;
        inset: 0;
        background-image:
            linear-gradient(rgba(220, 38, 38, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(220, 38, 38, 0.03) 1px, transparent 1px);
        background-size: 60px 60px;
        pointer-events: none;
        z-index: 0;
    }

    /* ═══ HEADER ═══ */
    .ps-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.6rem 0.25rem;
        margin: 0;
        border-bottom: 1px solid rgba(220, 38, 38, 0.15);
    }
    .ps-logo {
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .ps-logo-text {
        font-family: 'DM Sans', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }
    .ps-ai {
        color: #DC2626;
        font-weight: 700;
    }
    .ps-subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 500;
        color: #DC2626;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    /* ═══ STOPPED PANEL ═══ */
    .ps-stopped {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 60vh;
        padding: 2rem 1rem;
    }
    .ps-status {
        text-align: center;
        color: #94A3B8 !important;
        font-size: 1rem;
    }
    .ps-status p { color: #94A3B8; }
    .ps-status strong { color: #F8FAFC; }
    .ps-start-btn {
        margin-top: 1.5rem !important;
        min-width: 280px !important;
        padding: 0.9rem 2rem !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 20px rgba(220, 38, 38, 0.2) !important;
        transition: all 0.25s ease !important;
    }
    .ps-start-btn:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(220, 38, 38, 0.3) !important;
    }
    .ps-loading { text-align: center; margin-top: 1rem; }
    .ps-loading p { color: #94A3B8; }

    /* ═══ INFO BAR ═══ */
    .ps-info-bar {
        padding: 0.35rem 0.5rem;
        border-radius: 8px;
        margin-bottom: 0;
    }
    .ps-info-bar p {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #94A3B8;
    }
    .ps-info-bar strong { color: #DC2626; }

    /* ═══ CHATBOT ═══ */
    .ps-chatbot {
        border: 1px solid rgba(148, 163, 184, 0.1) !important;
        border-radius: 12px !important;
    }
    .ps-chatbot .message-bubble-border {
        border-color: rgba(148, 163, 184, 0.08) !important;
    }
    .ps-chatbot .bot {
        background: rgba(30, 41, 59, 0.8) !important;
    }
    .ps-chatbot .user {
        background: rgba(220, 38, 38, 0.12) !important;
        border: 1px solid rgba(220, 38, 38, 0.2) !important;
    }

    /* ═══ INPUT ═══ */
    .ps-input textarea {
        background: #1E293B !important;
        border: 1px solid rgba(148, 163, 184, 0.15) !important;
        color: #F8FAFC !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    .ps-input textarea:focus {
        border-color: rgba(220, 38, 38, 0.5) !important;
        box-shadow: 0 0 0 2px rgba(220, 38, 38, 0.1) !important;
    }
    .ps-input textarea::placeholder {
        color: #64748B !important;
    }

    /* ═══ SEND BUTTON ═══ */
    .ps-send-btn {
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    /* ═══ ACCORDION ═══ */
    .ps-accordion {
        border: 1px solid rgba(148, 163, 184, 0.1) !important;
        border-radius: 12px !important;
        background: #1E293B !important;
    }
    .ps-accordion .label-wrap {
        color: #94A3B8 !important;
    }

    /* ═══ SOURCES ═══ */
    .ps-sources {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.8em !important;
    }
    .ps-sources code {
        background: rgba(220, 38, 38, 0.1) !important;
        color: #FCA5A5 !important;
        border: 1px solid rgba(220, 38, 38, 0.2) !important;
        border-radius: 4px;
        padding: 0.1em 0.4em;
    }

    /* ═══ SIDEBAR ═══ */
    .ps-sidebar {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(148, 163, 184, 0.08) !important;
        border-radius: 12px !important;
        padding: 0.75rem !important;
    }
    .ps-sidebar .block {
        padding: 0.4rem 0 !important;
        border: none !important;
        background: transparent !important;
    }
    .ps-sidebar h3 {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
        color: #DC2626 !important;
        margin-bottom: 0.5rem !important;
    }
    .ps-sidebar .wrap label span {
        color: #94A3B8 !important;
        font-size: 0.8rem !important;
    }

    /* ═══ DIVIDER ═══ */
    .ps-divider {
        height: 1px;
        background: rgba(220, 38, 38, 0.15);
        margin: 0.75rem 0;
    }

    /* ═══ CLEAR / STOP BUTTONS ═══ */
    .ps-clear-btn {
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        color: #94A3B8 !important;
        background: transparent !important;
        border-radius: 8px !important;
    }
    .ps-clear-btn:hover {
        border-color: #F8FAFC !important;
        color: #F8FAFC !important;
        background: rgba(255, 255, 255, 0.05) !important;
    }
    .ps-stop-btn {
        background: transparent !important;
        border: 1px solid rgba(220, 38, 38, 0.4) !important;
        color: #DC2626 !important;
        border-radius: 8px !important;
    }
    .ps-stop-btn:hover {
        background: rgba(220, 38, 38, 0.1) !important;
        border-color: #DC2626 !important;
    }

    /* ═══ SLIDERS ═══ */
    input[type="range"] {
        accent-color: #DC2626 !important;
    }

    /* ═══ TIGHTEN HTML WRAPPER (header/divider) ═══ */
    .gradio-html {
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
        background: transparent !important;
    }

    /* ═══ HIDE GRADIO FOOTER ═══ */
    footer { display: none !important; }

    /* ═══ SCROLLBAR ═══ */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0F172A; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #475569; }
    """

    demo.launch(
        server_name=_cli_args.host,
        server_port=_cli_args.port,
        share=False,
        theme=ps_theme,
        css=ps_css,
    )


if __name__ == "__main__":
    main()
