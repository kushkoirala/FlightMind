"""Settings sidebar with sliders, checkbox, and action buttons."""

import reflex as rx

from ..state import State


def _labeled_slider(
    label: str,
    value,
    on_change,
    min_val: float,
    max_val: float,
    step: float,
) -> rx.Component:
    """A slider with label and current value display."""
    return rx.vstack(
        rx.hstack(
            rx.text(label, color="#94A3B8", font_size="0.8rem"),
            rx.spacer(),
            rx.text(
                value,
                color="#F8FAFC",
                font_size="0.8rem",
                font_family="JetBrains Mono, monospace",
            ),
            width="100%",
        ),
        rx.slider(
            default_value=[min_val],
            value=[value],
            on_change=on_change,
            min=min_val,
            max=max_val,
            step=step,
            color_scheme="red",
            width="100%",
        ),
        spacing="1",
        width="100%",
    )


def settings_sidebar() -> rx.Component:
    """Right sidebar: settings sliders, checkbox, clear/stop buttons."""
    return rx.vstack(
        rx.text(
            "Settings",
            font_weight="600",
            font_size="1rem",
            color="#F8FAFC",
        ),
        rx.separator(color_scheme="gray", opacity=0.3),
        # Sliders
        _labeled_slider(
            "Top-K Chunks",
            State.top_k,
            State.set_top_k_val,
            1, 20, 1,
        ),
        _labeled_slider(
            "Max Context Chars",
            State.max_context_chars,
            State.set_max_context_chars_val,
            400, 3000, 100,
        ),
        _labeled_slider(
            "Max Tokens",
            State.max_tokens,
            State.set_max_tokens_val,
            64, 1024, 64,
        ),
        _labeled_slider(
            "Temperature",
            State.temperature,
            State.set_temperature_val,
            0.0, 1.0, 0.05,
        ),
        _labeled_slider(
            "Top-P",
            State.top_p,
            State.set_top_p_val,
            0.1, 1.0, 0.05,
        ),
        _labeled_slider(
            "Repeat Penalty",
            State.repeat_penalty,
            State.set_repeat_penalty_val,
            1.0, 1.5, 0.05,
        ),
        _labeled_slider(
            "Fallback Threshold",
            State.fallback_threshold,
            State.set_fallback_threshold_val,
            0.0, 1.0, 0.02,
        ),
        # Allow general knowledge checkbox
        rx.hstack(
            rx.checkbox(
                "Allow General Knowledge",
                checked=State.allow_general_knowledge,
                on_change=State.set_allow_general_knowledge,
                color_scheme="red",
            ),
            width="100%",
        ),
        rx.separator(color_scheme="gray", opacity=0.3),
        # Action buttons
        rx.button(
            "Clear Chat",
            on_click=State.clear_chat,
            variant="outline",
            color_scheme="gray",
            width="100%",
            cursor="pointer",
        ),
        rx.button(
            "Stop Backend",
            on_click=State.stop_backend,
            variant="outline",
            color_scheme="red",
            width="100%",
            cursor="pointer",
        ),
        spacing="4",
        padding="1rem",
        background="#1E293B",
        border_radius="12px",
        border="1px solid rgba(148, 163, 184, 0.1)",
        width="260px",
        min_width="260px",
        height="fit-content",
        overflow_y="auto",
    )
