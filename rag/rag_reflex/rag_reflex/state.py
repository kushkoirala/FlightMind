"""
Per-session Reflex state.

All vars here are serializable (str, int, float, bool, list).
Heavy ML objects live in backend.py as module-level singletons.
"""

from __future__ import annotations

import dataclasses

import reflex as rx

from . import backend


@dataclasses.dataclass
class Message:
    """A single chat message."""

    role: str = ""       # "user" or "assistant"
    content: str = ""


class State(rx.State):
    """Session-scoped state for the RAG chat UI."""

    # ---- UI mode ----
    backend_status: str = "stopped"  # stopped | loading | ready
    status_message: str = (
        "Backend is stopped. Click **Start** to load the model and index."
    )
    chunk_count: int = 0

    # ---- Chat ----
    messages: list[Message] = []
    current_input: str = ""
    is_generating: bool = False
    sources_md: str = "*Sources will appear here after a question.*"

    # ---- Settings ----
    top_k: int = 8
    max_context_chars: int = 1400
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 0.9
    repeat_penalty: float = 1.15
    allow_general_knowledge: bool = True
    fallback_threshold: float = 0.72

    # ---- Computed vars ----
    @rx.var
    def is_stopped(self) -> bool:
        return self.backend_status == "stopped"

    @rx.var
    def is_loading(self) -> bool:
        return self.backend_status == "loading"

    @rx.var
    def is_ready(self) -> bool:
        return self.backend_status == "ready"

    @rx.var
    def show_stopped_panel(self) -> bool:
        return self.backend_status != "ready"

    @rx.var
    def info_bar_text(self) -> str:
        if self.backend_status == "ready":
            return f"Qwen3-8B over **{self.chunk_count:,}** indexed chunks | Ready"
        return ""

    # ---- Slider setters ----
    def set_top_k_val(self, value: list):
        self.top_k = int(value[0]) if isinstance(value, list) else int(value)

    def set_max_context_chars_val(self, value: list):
        self.max_context_chars = (
            int(value[0]) if isinstance(value, list) else int(value)
        )

    def set_max_tokens_val(self, value: list):
        self.max_tokens = int(value[0]) if isinstance(value, list) else int(value)

    def set_temperature_val(self, value: list):
        self.temperature = (
            round(float(value[0]), 2) if isinstance(value, list) else float(value)
        )

    def set_top_p_val(self, value: list):
        self.top_p = (
            round(float(value[0]), 2) if isinstance(value, list) else float(value)
        )

    def set_repeat_penalty_val(self, value: list):
        self.repeat_penalty = (
            round(float(value[0]), 2) if isinstance(value, list) else float(value)
        )

    def set_fallback_threshold_val(self, value: list):
        self.fallback_threshold = (
            round(float(value[0]), 2) if isinstance(value, list) else float(value)
        )

    # ---- Explicit setters (avoid auto-setter deprecation) ----
    def set_current_input(self, value: str):
        self.current_input = value

    def set_allow_general_knowledge(self, value: bool):
        self.allow_general_knowledge = value

    # ---- Chat actions ----
    def clear_chat(self):
        self.messages = []
        self.current_input = ""
        self.sources_md = "*Sources will appear here after a question.*"

    def handle_key_down(self, key: str):
        if key == "Enter" and not self.is_generating:
            return State.send_message

    # ---- Backend lifecycle ----
    @rx.event(background=True)
    async def start_backend(self):
        """Background event: load index + embedder + LLM."""
        async with self:
            self.backend_status = "loading"
            self.status_message = "**Loading...** This takes about 90 seconds."

        # Heavy work runs OUTSIDE the state lock
        backend.do_load()

        async with self:
            self.backend_status = backend.get_status()
            self.chunk_count = backend.get_chunk_count()
            if self.backend_status == "ready":
                self.status_message = "Backend is running."
            else:
                self.status_message = (
                    backend.get_status_msg() or "Load failed. Check console."
                )

    def stop_backend(self):
        backend.do_unload()
        self.backend_status = "stopped"
        self.chunk_count = 0
        self.status_message = (
            "Backend stopped. GPU memory freed. Click **Start** to reload."
        )
        self.messages = []
        self.sources_md = "*Sources will appear here after a question.*"

    # ---- Send message + stream response ----
    @rx.event(background=True)
    async def send_message(self):
        """Background event: retrieve + stream LLM response token by token."""
        # Read inputs and set up under lock
        async with self:
            question = self.current_input.strip()
            if not question:
                return

            if not backend.is_ready():
                self.messages = self.messages + [
                    Message(role="user", content=question),
                    Message(
                        role="assistant",
                        content="Backend is not running. Please click **Start** first.",
                    ),
                ]
                self.current_input = ""
                return

            # Add user message + empty assistant placeholder
            self.messages = self.messages + [
                Message(role="user", content=question),
                Message(role="assistant", content=""),
            ]
            self.current_input = ""
            self.is_generating = True

            # Capture settings for use outside lock
            _top_k = self.top_k
            _max_tokens = self.max_tokens
            _temperature = self.temperature
            _top_p = self.top_p
            _repeat_penalty = self.repeat_penalty
            _max_context_chars = self.max_context_chars
            _allow_general = self.allow_general_knowledge
            _fallback_threshold = self.fallback_threshold

        # Stream tokens OUTSIDE the state lock
        accumulated = ""
        final_sources = ""

        for token, is_done, sources_md in backend.answer_question_streaming(
            question=question,
            top_k=_top_k,
            max_tokens=_max_tokens,
            temperature=_temperature,
            top_p=_top_p,
            repeat_penalty=_repeat_penalty,
            max_context_chars=_max_context_chars,
            allow_general=_allow_general,
            fallback_threshold=_fallback_threshold,
        ):
            accumulated += token
            final_sources = sources_md

            # Update the assistant message with accumulated text
            async with self:
                updated = list(self.messages)
                if updated:
                    updated[-1] = Message(role="assistant", content=accumulated)
                    self.messages = updated
                self.sources_md = sources_md

        async with self:
            self.is_generating = False
