"""
PackScale AI — RAG Knowledge Assistant

Main Reflex app: theme configuration, page layout, and app registration.
"""

import reflex as rx

from .state import State
from .components import (
    header,
    stopped_panel,
    running_panel,
)


def index() -> rx.Component:
    """Main page — switches between stopped/loading and running views."""
    return rx.vstack(
        header(),
        rx.cond(
            State.show_stopped_panel,
            stopped_panel(),
            running_panel(),
        ),
        width="100%",
        min_height="100vh",
        spacing="0",
        background="#0F172A",
    )


# -- App configuration --
app = rx.App(
    theme=rx.theme(
        appearance="dark",
        accent_color="red",
        gray_color="slate",
    ),
    style={
        "font_family": "'DM Sans', sans-serif",
        "background": "#0F172A",
        "color": "#F8FAFC",
    },
    stylesheets=[
        "https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500&display=swap",
    ],
)
app.add_page(index, title="PackScale AI — RAG Assistant")
