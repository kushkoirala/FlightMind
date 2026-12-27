"""Retrieved sources accordion panel."""

import reflex as rx

from ..state import State


def sources_panel() -> rx.Component:
    """Collapsible accordion showing retrieval sources."""
    return rx.accordion.root(
        rx.accordion.item(
            header=rx.text("Retrieved Sources", color="#94A3B8", font_size="0.9rem"),
            content=rx.box(
                rx.markdown(
                    State.sources_md,
                    class_name="sources-markdown",
                    color="#CBD5E1",
                    font_size="0.85rem",
                ),
                padding="0.5rem",
            ),
        ),
        type="multiple",
        width="100%",
        variant="ghost",
        color_scheme="gray",
    )
