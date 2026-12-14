import json
import uuid
import copy
from typing import Dict, Any, Generator, List, Optional

import httpx
import jsonpatch
import streamlit as st

PROTOCOL_VERSION = "1.0"

st.set_page_config(
    page_title="AG-UI Universal Client",
    page_icon="🤖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session():
    defaults = {
        "thread_id": str(uuid.uuid4()),
        "messages": [],          # AG-UI format: [{id, role, content, ...}]
        "agent_state": {},       # Synchronized via STATE_SNAPSHOT / STATE_DELTA
        "event_log": [],         # Raw SSE events for debugging
        "activities": {},        # Tracked via ACTIVITY_SNAPSHOT / ACTIVITY_DELTA
        "tools_json": "[]",      # Optional frontend-defined tools
        "context_json": "[]",    # Optional context items
        "headers_json": "{}",    # Optional Auth / custom headers
        "agent_url": "http://localhost:8000/",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session()


# ---------------------------------------------------------------------------
# AG-UI SSE Client & Parser
# ---------------------------------------------------------------------------
def parse_sse_stream(response: httpx.Response) -> Generator[Dict[str, Any], None, None]:
    """Yields decoded JSON event objects from an AG-UI SSE stream."""
    event_data_lines: List[str] = []

    for line in response.iter_lines():
        if line == "":
            # Empty line dispatches the buffered SSE event
            if event_data_lines:
                raw_payload = "\n".join(event_data_lines).strip()
                event_data_lines.clear()
                if raw_payload == "[DONE]":
                    return
                try:
                    yield json.loads(raw_payload)
                except json.JSONDecodeError:
                    yield {"type": "RAW", "event": raw_payload}
            continue

        if line.startswith(":"):
            # SSE comment / keep-alive heartbeat
            continue

        if line.startswith("data:"):
            event_data_lines.append(line[5:].lstrip())


def run_ag_ui_agent(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
) -> Generator[Dict[str, Any], None, None]:
    """POSTs RunAgentInput to the AG-UI endpoint and streams typed events."""
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        **headers,
    }
    with httpx.stream("POST", url, json=payload, headers=req_headers, timeout=120.0) as resp:
        if resp.status_code >= 400:
            error_body = resp.read().decode("utf-8", errors="replace")
            yield {
                "type": "RUN_ERROR",
                "message": f"HTTP {resp.status_code}: {error_body}",
                "code": str(resp.status_code),
            }
            return
        yield from parse_sse_stream(resp)


def apply_json_patch(target: Any, patch_ops: List[Dict[str, Any]]) -> Any:
    """Safely applies RFC 6902 JSON Patch operations."""
    try:
        patch = jsonpatch.JsonPatch(patch_ops)
        return patch.apply(copy.deepcopy(target))
    except Exception as exc:
        st.warning(f"Failed to apply state delta: {exc}")
        return target


# ---------------------------------------------------------------------------
# Sidebar Configuration & Inspector
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("AG-UI Client")
    st.caption(f"Protocol v{PROTOCOL_VERSION} • Thread: `{st.session_state.thread_id[:8]}`")

    tab_conn, tab_state, tab_events = st.tabs(["Connection", "State", "Events"])

    with tab_conn:
        st.session_state.agent_url = st.text_input(
            "Agent Endpoint URL",
            value=st.session_state.agent_url,
            placeholder="http://localhost:8000/",
        )
        st.session_state.headers_json = st.text_area(
            "Custom Headers (JSON)",
            value=st.session_state.headers_json,
            height=90,
            help='Example: {"Authorization": "Bearer YOUR_TOKEN"}',
        )
        st.session_state.tools_json = st.text_area(
            "Client Tools (JSON Array)",
            value=st.session_state.tools_json,
            height=110,
            help="Optional frontend-defined tools passed in RunAgentInput.tools",
        )
        st.session_state.context_json = st.text_area(
            "Context (JSON Array)",
            value=st.session_state.context_json,
            height=90,
            help='Example: [{"description": "User timezone", "value": "IST"}]',
        )

        col1, col2 = st.columns(2)
        if col1.button("New Thread", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.session_state.agent_state = {}
            st.session_state.event_log = []
            st.session_state.activities = {}
            st.rerun()

        if col2.button("Clear Events", use_container_width=True):
            st.session_state.event_log = []
            st.rerun()

    with tab_state:
        st.subheader("Shared Agent State")
        st.json(st.session_state.agent_state)
        if st.session_state.activities:
            st.subheader("Activities")
            st.json(st.session_state.activities)

    with tab_events:
        st.subheader(f"Event Log ({len(st.session_state.event_log)})")
        for ev in reversed(st.session_state.event_log[-30:]):
            ev_type = ev.get("type", "UNKNOWN")
            with st.expander(ev_type, expanded=False):
                st.json(ev)


# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------
st.header("AG-UI Compatible Agent Chat")

# Render existing conversation history
for msg in st.session_state.messages:
    role = msg.get("role", "assistant")
    if role == "tool":
        with st.chat_message("assistant", avatar="🛠️"):
            st.code(msg.get("content", ""), language="json")
        continue

    with st.chat_message(role):
        if msg.get("reasoning"):
            with st.expander("Reasoning", expanded=False):
                st.markdown(msg["reasoning"])
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                with st.expander(f"Tool Call: `{fn.get('name', 'tool')}`", expanded=False):
                    st.code(fn.get("arguments", "{}"), language="json")
        if msg.get("content"):
            st.markdown(msg["content"])

# Handle new user message
if prompt := st.chat_input("Message the AG-UI agent..."):
    # Validate sidebar JSON configs
    try:
        custom_headers = json.loads(st.session_state.headers_json or "{}")
        tools_payload = json.loads(st.session_state.tools_json or "[]")
        context_payload = json.loads(st.session_state.context_json or "[]")
    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON in sidebar configuration: {e}")
        st.stop()

    user_msg = {
        "id": str(uuid.uuid4()),
        "role": "user",
        "content": prompt,
    }
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepare AG-UI 1.0 RunAgentInput (strip UI-only fields from messages)
    wire_messages = []
    for m in st.session_state.messages:
        wm = {"id": m["id"], "role": m["role"], "content": m.get("content", "")}
        if m.get("tool_calls"):
            wm["toolCalls"] = m["tool_calls"]
        if m.get("toolCallId"):
            wm["toolCallId"] = m["toolCallId"]
        wire_messages.append(wm)

    run_id = str(uuid.uuid4())
    run_input: Dict[str, Any] = {
        "threadId": st.session_state.thread_id,
        "runId": run_id,
        "protocolVersion": PROTOCOL_VERSION,
        "messages": wire_messages,
        "tools": tools_payload,
        "context": context_payload,
        "state": st.session_state.agent_state,
        "forwardedProps": {},
    }

    # Stream response & render events live
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        reasoning_box = st.empty()
        tools_container = st.container()
        text_placeholder = st.empty()
        error_placeholder = st.empty()

        active_text_buffers: Dict[str, str] = {}
        active_reasoning_buffers: Dict[str, str] = {}
        active_tool_calls: Dict[str, Dict[str, Any]] = {}
        tool_placeholders: Dict[str, Any] = {}

        final_assistant_text = ""
        final_reasoning_text = ""
        final_tool_calls: List[Dict[str, Any]] = []
        current_step: Optional[str] = None
        last_msg_id: Optional[str] = None

        try:
            for event in run_ag_ui_agent(st.session_state.agent_url, run_input, custom_headers):
                st.session_state.event_log.append(event)
                etype = event.get("type", "")

                # --- Lifecycle Events ---
                if etype == "RUN_STARTED":
                    proto = event.get("protocolVersion", "0.x")
                    status_placeholder.caption(f"⚡ Run started (`{run_id[:8]}`, AG-UI {proto})")

                elif etype == "STEP_STARTED":
                    current_step = event.get("stepName", "step")
                    status_placeholder.caption(f"🔄 Running step: **{current_step}**...")

                elif etype == "STEP_FINISHED":
                    status_placeholder.caption(f"✅ Completed step: **{event.get('stepName', current_step)}**")

                elif etype == "RUN_ERROR":
                    err_msg = event.get("message", "Unknown agent error")
                    error_placeholder.error(f"**Run Error:** {err_msg}")
                    break

                elif etype == "RUN_FINISHED":
                    status_placeholder.empty()
                    if event.get("interrupt"):
                        st.info("⏸️ **Agent Interrupted:** Waiting for human input/resume.")

                # --- Text Message Events ---
                elif etype == "TEXT_MESSAGE_START":
                    mid = event.get("messageId", str(uuid.uuid4()))
                    last_msg_id = mid
                    active_text_buffers.setdefault(mid, "")

                elif etype in ("TEXT_MESSAGE_CONTENT", "TEXT_MESSAGE_CHUNK"):
                    mid = event.get("messageId") or last_msg_id or "default"
                    last_msg_id = mid
                    delta = event.get("delta", "")
                    active_text_buffers[mid] = active_text_buffers.get(mid, "") + delta
                    final_assistant_text = "\n\n".join(active_text_buffers.values())
                    text_placeholder.markdown(final_assistant_text + "▌")

                elif etype == "TEXT_MESSAGE_END":
                    final_assistant_text = "\n\n".join(active_text_buffers.values())
                    text_placeholder.markdown(final_assistant_text)

                # --- Reasoning Events ---
                elif etype in ("REASONING_MESSAGE_CONTENT", "REASONING_MESSAGE_CHUNK"):
                    rid = event.get("messageId", "reasoning")
                    active_reasoning_buffers[rid] = active_reasoning_buffers.get(rid, "") + event.get("delta", "")
                    final_reasoning_text = "\n".join(active_reasoning_buffers.values())
                    with reasoning_box.expander("💭 Reasoning", expanded=True):
                        st.markdown(final_reasoning_text)

                elif etype == "REASONING_END":
                    if final_reasoning_text:
                        with reasoning_box.expander("💭 Reasoning", expanded=False):
                            st.markdown(final_reasoning_text)

                # --- Tool Call Events ---
                elif etype == "TOOL_CALL_START":
                    tc_id = event.get("toolCallId", str(uuid.uuid4()))
                    tc_name = event.get("toolCallName", "unknown_tool")
                    active_tool_calls[tc_id] = {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": tc_name, "arguments": ""},
                    }
                    tool_placeholders[tc_id] = tools_container.empty()
                    with tool_placeholders[tc_id].expander(f"🛠️ Calling `{tc_name}`...", expanded=True):
                        st.caption("Streaming arguments...")

                elif etype in ("TOOL_CALL_ARGS", "TOOL_CALL_CHUNK"):
                    tc_id = event.get("toolCallId", "")
                    if tc_id in active_tool_calls:
                        active_tool_calls[tc_id]["function"]["arguments"] += event.get("delta", "")
                        fn = active_tool_calls[tc_id]["function"]
                        with tool_placeholders[tc_id].expander(f"🛠️ `{fn['name']}`", expanded=True):
                            st.code(fn["arguments"], language="json")

                elif etype == "TOOL_CALL_END":
                    tc_id = event.get("toolCallId", "")
                    if tc_id in active_tool_calls:
                        tc = active_tool_calls[tc_id]
                        final_tool_calls.append(tc)
                        with tool_placeholders[tc_id].expander(f"🛠️ `{tc['function']['name']}`", expanded=False):
                            st.code(tc["function"]["arguments"] or "{}", language="json")

                elif etype == "TOOL_CALL_RESULT":
                    tc_id = event.get("toolCallId", "")
                    result_content = event.get("content", "")
                    st.session_state.messages.append({
                        "id": event.get("messageId", str(uuid.uuid4())),
                        "role": "tool",
                        "toolCallId": tc_id,
                        "content": result_content,
                    })
                    with tools_container.expander(f"📥 Tool Result (`{tc_id[:8]}`)", expanded=False):
                        st.code(result_content, language="json")

                # --- State & Snapshot Events ---
                elif etype == "STATE_SNAPSHOT":
                    st.session_state.agent_state = event.get("snapshot", {})

                elif etype == "STATE_DELTA":
                    ops = event.get("delta", [])
                    st.session_state.agent_state = apply_json_patch(st.session_state.agent_state, ops)

                elif etype == "MESSAGES_SNAPSHOT":
                    snapshot_msgs = event.get("messages")
                    if isinstance(snapshot_msgs, list):
                        st.session_state.messages = snapshot_msgs

                # --- Activity Events ---
                elif etype == "ACTIVITY_SNAPSHOT":
                    mid = event.get("messageId", "default")
                    st.session_state.activities[mid] = {
                        "activityType": event.get("activityType"),
                        "content": event.get("content", {}),
                    }

                elif etype == "ACTIVITY_DELTA":
                    mid = event.get("messageId", "default")
                    existing = st.session_state.activities.get(mid, {}).get("content", {})
                    st.session_state.activities.setdefault(mid, {})["content"] = apply_json_patch(
                        existing, event.get("patch", [])
                    )

                # --- Subagent Events ---
                elif etype == "SUBAGENT_STARTED":
                    status_placeholder.caption(f"🤖 Subagent started: **{event.get('subagentName', 'subagent')}**")

                elif etype == "SUBAGENT_ERROR":
                    error_placeholder.warning(f"Subagent error: {event.get('message', '')}")

            # Finalize rendered assistant message cleanly
            if final_assistant_text:
                text_placeholder.markdown(final_assistant_text)

            if final_assistant_text or final_tool_calls:
                st.session_state.messages.append({
                    "id": last_msg_id or str(uuid.uuid4()),
                    "role": "assistant",
                    "content": final_assistant_text,
                    "reasoning": final_reasoning_text or None,
                    "tool_calls": final_tool_calls or None,
                })

        except httpx.ConnectError:
            status_placeholder.empty()
            error_placeholder.error(
                f"Could not connect to `{st.session_state.agent_url}`. Ensure your AG-UI server is running."
            )
        except Exception as e:
            status_placeholder.empty()
            error_placeholder.error(f"Stream error: {e}")