"""Running panel — composes chat area, sources, and settings sidebar."""

import reflex as rx

from ..state import State
from .chat_area import chat_area
from .sources_panel import sources_panel
from .settings_sidebar import settings_sidebar


def running_panel() -> rx.Component:
    """Main layout when backend is ready: chat + sources on the left, settings on the right."""
    return rx.vstack(
        # Info bar
        rx.cond(
            State.info_bar_text != "",
            rx.box(
                rx.markdown(
                    State.info_bar_text,
                    color="#94A3B8",
                    font_size="0.85rem",
                ),
                width="100%",
                padding_x="1.5rem",
                padding_y="0.5rem",
                background="rgba(30, 41, 59, 0.5)",
                border_bottom="1px solid rgba(148, 163, 184, 0.08)",
            ),
        ),
        # Main content row
        rx.hstack(
            # Left: chat + sources
            rx.vstack(
                chat_area(),
                sources_panel(),
                flex="1",
                spacing="3",
                height="100%",
                min_width="0",
            ),
            # Right: settings sidebar
            settings_sidebar(),
            width="100%",
            spacing="4",
            align="start",
            padding="1rem 1.5rem",
            flex="1",
            min_height="0",
        ),
        width="100%",
        height="calc(100vh - 57px)",
        spacing="0",
    )
