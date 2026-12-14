"""Streamlit chat client for the AG-UI agent's Server-Sent Events endpoint."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import requests
import streamlit as st


DEFAULT_AGENT_URL = os.environ.get("AGENT_URL", "http://localhost:8000/agent")


def iter_ag_ui_events(response: requests.Response) -> Iterator[dict[str, Any]]:
    """Decode JSON AG-UI events carried in Server-Sent Events frames."""
    data_lines: list[str] = []

    def decode_frame(lines: list[str]) -> dict[str, Any] | None:
        if not lines:
            return None
        raw_data = "\n".join(lines)
        if not raw_data or raw_data == "[DONE]":
            return None
        try:
            event = json.loads(raw_data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid AG-UI event data: {raw_data}") from exc
        if not isinstance(event, dict):
            raise ValueError("AG-UI event must be a JSON object")
        return event

    for raw_line in response.iter_lines(decode_unicode=True):
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if not line:
            event = decode_frame(data_lines)
            data_lines = []
            if event is not None:
                yield event
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))

    event = decode_frame(data_lines)
    if event is not None:
        yield event


def event_value(event: dict[str, Any], snake_case: str, camel_case: str) -> Any:
    return event.get(snake_case, event.get(camel_case))


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def send_message(prompt: str, agent_url: str) -> None:
    st.session_state.last_error = None
    user_message = {
        "id": f"msg_{uuid.uuid4().hex}",
        "role": "user",
        "content": prompt,
    }
    st.session_state.messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(prompt)

    assistant_text = ""
    agent_error: str | None = None
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        status = st.status("Thinking…", expanded=False)

        payload = {
            "thread_id": st.session_state.thread_id,
            "run_id": f"run_{uuid.uuid4().hex}",
            "state": {},
            "messages": [
                {key: message[key] for key in ("id", "role", "content")}
                for message in st.session_state.messages
            ],
            "tools": [],
            "context": [],
            "forwarded_props": {},
        }

        try:
            with requests.post(
                agent_url,
                json=payload,
                headers={
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json",
                },
                stream=True,
                timeout=(10, None),
            ) as response:
                response.raise_for_status()
                for event in iter_ag_ui_events(response):
                    event_type = event.get("type", "")
                    if event_type == "TEXT_MESSAGE_CONTENT":
                        assistant_text += event.get("delta", "") or ""
                        response_placeholder.markdown(assistant_text)
                        status.update(label="Receiving response…")
                    elif event_type == "RUN_ERROR":
                        agent_error = event.get("message") or "The agent reported an error."

            if not assistant_text and not agent_error:
                assistant_text = "The agent finished without a text response."
                response_placeholder.markdown(assistant_text)
        except requests.RequestException as exc:
            agent_error = f"Could not reach the agent at {agent_url}: {exc}"
        except (ValueError, TypeError) as exc:
            agent_error = f"Could not read the agent response: {exc}"

        status.update(
            label="Request failed" if agent_error else "Response complete",
            state="error" if agent_error else "complete",
            expanded=bool(agent_error),
        )

    if assistant_text:
        st.session_state.messages.append(
            {
                "id": f"msg_{uuid.uuid4().hex}",
                "role": "assistant",
                "content": assistant_text,
            }
        )
    if agent_error:
        st.session_state.last_error = agent_error
        st.error(agent_error)


st.set_page_config(page_title="AG-UI Agent", page_icon="💬")
st.title("AG-UI + OpenAI Agent")
st.caption("Chat with the same AG-UI agent used by the Angular web app.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread_{uuid.uuid4().hex}"
if "last_error" not in st.session_state:
    st.session_state.last_error = None

with st.sidebar:
    st.subheader("Connection")
    agent_url = st.text_input("Agent endpoint", value=DEFAULT_AGENT_URL)
    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = f"thread_{uuid.uuid4().hex}"
        st.session_state.last_error = None
        st.rerun()

render_history()

if st.session_state.last_error:
    st.error(st.session_state.last_error)

prompt = st.chat_input("Ask the agent anything…")
if prompt:
    if not agent_url.strip():
        st.error("Enter the agent endpoint in the sidebar.")
    else:
        send_message(prompt, agent_url.strip())
