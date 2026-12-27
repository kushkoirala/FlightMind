"""Chat message area with input box."""

import reflex as rx

from ..state import Message, State


def _message_bubble(msg: Message) -> rx.Component:
    """Render a single chat message bubble."""
    is_user = msg.role == "user"

    return rx.box(
        rx.cond(
            is_user,
            # User message — right-aligned, red accent
            rx.box(
                rx.markdown(
                    msg.content,
                    class_name="chat-markdown",
                    color="#F8FAFC",
                ),
                background="rgba(220, 38, 38, 0.15)",
                border="1px solid rgba(220, 38, 38, 0.25)",
                border_radius="12px 12px 4px 12px",
                padding="0.75rem 1rem",
                max_width="80%",
                margin_left="auto",
            ),
            # Assistant message — left-aligned, slate
            rx.box(
                rx.markdown(
                    msg.content,
                    class_name="chat-markdown",
                    color="#F8FAFC",
                ),
                background="#1E293B",
                border="1px solid rgba(148, 163, 184, 0.1)",
                border_radius="12px 12px 12px 4px",
                padding="0.75rem 1rem",
                max_width="80%",
            ),
        ),
        width="100%",
        padding_y="0.25rem",
    )


def chat_area() -> rx.Component:
    """Chat message list + input row."""
    return rx.vstack(
        # Scrollable message area
        rx.box(
            rx.cond(
                State.messages.length() > 0,
                rx.foreach(State.messages, _message_bubble),
                rx.center(
                    rx.text(
                        "Ask any aviation question...",
                        color="#64748B",
                        font_size="0.95rem",
                        font_style="italic",
                    ),
                    height="100%",
                ),
            ),
            flex="1",
            width="100%",
            overflow_y="auto",
            padding="1rem",
        ),
        # Input row
        rx.hstack(
            rx.input(
                placeholder="Type your question here...",
                value=State.current_input,
                on_change=State.set_current_input,
                on_key_down=State.handle_key_down,
                disabled=State.is_generating,
                size="3",
                width="100%",
                background="#1E293B",
                border_color="rgba(148, 163, 184, 0.15)",
                color="#F8FAFC",
                _focus={
                    "border_color": "rgba(220, 38, 38, 0.5)",
                    "box_shadow": "0 0 0 1px rgba(220, 38, 38, 0.2)",
                },
            ),
            rx.button(
                rx.cond(
                    State.is_generating,
                    rx.spinner(size="2"),
                    rx.text("Send"),
                ),
                on_click=State.send_message,
                disabled=State.is_generating,
                size="3",
                color_scheme="red",
                cursor="pointer",
                min_width="80px",
            ),
            width="100%",
            spacing="3",
            padding_x="1rem",
            padding_bottom="1rem",
        ),
        width="100%",
        height="100%",
        spacing="0",
        background="#0F172A",
        border_radius="12px",
        border="1px solid rgba(148, 163, 184, 0.1)",
    )
