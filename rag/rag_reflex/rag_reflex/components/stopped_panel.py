"""Stopped/loading panel — shown when backend is not ready."""

import reflex as rx

from ..state import State


def stopped_panel() -> rx.Component:
    """Centered panel with status text and Start button."""
    return rx.center(
        rx.vstack(
            # Status icon
            rx.icon(
                "server-off",
                size=48,
                color="#94A3B8",
            ),
            # Status message (supports markdown)
            rx.markdown(
                State.status_message,
                color="#CBD5E1",
                text_align="center",
            ),
            # Start button (hidden while loading)
            rx.cond(
                State.is_stopped,
                rx.button(
                    "Start Backend",
                    on_click=State.start_backend,
                    size="4",
                    color_scheme="red",
                    cursor="pointer",
                ),
                # Loading state: spinner + text
                rx.vstack(
                    rx.spinner(size="3", color="#DC2626"),
                    rx.text(
                        "Please wait...",
                        color="#94A3B8",
                        font_size="0.85rem",
                    ),
                    align="center",
                    spacing="3",
                ),
            ),
            align="center",
            spacing="5",
            padding="3rem",
            border_radius="16px",
            background="#1E293B",
            border="1px solid rgba(148, 163, 184, 0.1)",
            max_width="500px",
            width="100%",
        ),
        width="100%",
        min_height="70vh",
    )
