"""PackScale AI header bar with SVG logo."""

import reflex as rx


def header() -> rx.Component:
    """Top header bar — logo + brand text + subtitle."""
    return rx.hstack(
        # Logo + brand name
        rx.hstack(
            rx.html(
                """<svg width="32" height="28" viewBox="0 0 44 40" fill="none">
                  <rect x="2" y="6" width="16" height="16" rx="2" fill="#DC2626" opacity="0.9"/>
                  <rect x="20" y="18" width="18" height="18" rx="2" fill="#DC2626" opacity="0.45"/>
                  <polygon points="18,9 27,18 9,18" fill="#FFFFFF"/>
                </svg>"""
            ),
            rx.hstack(
                rx.text(
                    "PACKSCALE",
                    font_weight="700",
                    font_size="1.25rem",
                    color="#F8FAFC",
                    letter_spacing="0.05em",
                ),
                rx.text(
                    "AI",
                    font_weight="700",
                    font_size="1.25rem",
                    color="#DC2626",
                    letter_spacing="0.05em",
                ),
                spacing="1",
            ),
            align="center",
            spacing="3",
        ),
        # Subtitle
        rx.text(
            "RAG Knowledge Assistant",
            color="#94A3B8",
            font_size="0.9rem",
            font_weight="400",
        ),
        justify="between",
        align="center",
        width="100%",
        padding_x="1.5rem",
        padding_y="0.75rem",
        border_bottom="1px solid rgba(148, 163, 184, 0.1)",
        background="#0F172A",
    )
