import os
import json
import re
import shlex
import uuid
from contextlib import AsyncExitStack
from typing import Any

from ag_ui.core import (
    EventType,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from fastapi.middleware.cors import CORSMiddleware



app = FastAPI(title="Simple AG-UI OpenAI Agent")
openai_client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
MODEL_NAME = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
MAX_TOOL_TURNS = int(os.environ.get("MAX_TOOL_TURNS", "5"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def to_openai_messages(input_data: RunAgentInput) -> list[dict[str, Any]]:
    """Convert AG-UI RunAgentInput messages into OpenAI chat message dicts."""
    formatted: list[dict[str, Any]] = []
    for msg in input_data.messages:
        role = getattr(msg, "role", "user")
        content = getattr(msg, "content", "")
        if isinstance(content, str) and content:
            formatted.append({"role": role, "content": content})
    return formatted


def mcp_server_parameters():
    """Read the stdio MCP server configuration from the environment."""
    command = os.environ.get("MCP_SERVER_COMMAND")
    if not command:
        return None

    raw_args = os.environ.get("MCP_SERVER_ARGS", "[]")
    try:
        args = json.loads(raw_args)
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("MCP_SERVER_ARGS must be a JSON array of strings")
    except json.JSONDecodeError:
        # Convenient for simple commands; use JSON when any argument contains spaces.
        args = shlex.split(raw_args)

    from mcp.client.stdio import StdioServerParameters

    return StdioServerParameters(command=command, args=args)


def to_openai_tools(mcp_tools: list[Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert MCP tool declarations to OpenAI function tools."""
    openai_tools = []
    tool_by_name = {}
    for tool in mcp_tools:
        mcp_name = tool.name
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", mcp_name)[:64].strip("_")
        if not name:
            name = "mcp_tool"
        base_name = name
        suffix = 2
        while name in tool_by_name:
            suffix_text = f"_{suffix}"
            name = f"{base_name[:64 - len(suffix_text)]}{suffix_text}"
            suffix += 1
        schema = getattr(tool, "inputSchema", None) or {
            "type": "object",
            "properties": {},
        }
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": getattr(tool, "description", None) or name,
                    "parameters": schema,
                },
            }
        )
        tool_by_name[name] = tool
    return openai_tools, tool_by_name


def mcp_result_to_text(result: Any) -> str:
    """Turn MCP content blocks into a tool message the model can read."""
    if getattr(result, "structuredContent", None) is not None:
        return json.dumps(result.structuredContent, ensure_ascii=False, default=str)

    parts = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(json.dumps(block.model_dump(exclude_none=True), default=str))
    if getattr(result, "isError", False):
        parts.insert(0, "MCP tool returned an error:")
    return "\n".join(parts) or "(MCP tool returned no content)"


@app.post("/agent")
async def ag_ui_agent(input_data: RunAgentInput, request: Request) -> StreamingResponse:
    encoder = EventEncoder(accept=request.headers.get("accept"))
    thread_id = input_data.thread_id
    run_id = input_data.run_id or str(uuid.uuid4())
    message_id = f"msg_{uuid.uuid4().hex}"

    async def event_stream():
        try:
            # 1. Signal run start
            yield encoder.encode(
                RunStartedEvent(
                    type=EventType.RUN_STARTED,
                    thread_id=thread_id,
                    run_id=run_id,
                )
            )

            # 2. Signal assistant message start
            yield encoder.encode(
                TextMessageStartEvent(
                    type=EventType.TEXT_MESSAGE_START,
                    message_id=message_id,
                    role="assistant",
                )
            )

            messages = to_openai_messages(input_data)
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. Use available tools when they can "
                        "help answer the user. After receiving tool results, use them to "
                        "give a concise final answer. Do not reveal private reasoning."
                    ),
                },
            )

            # MCP is optional: the agent remains usable for ordinary chat when
            # no server is configured, and discovers tools when one is present.
            async with AsyncExitStack() as stack:
                session = None
                server_params = mcp_server_parameters()
                openai_tools = []
                tool_by_name = {}
                if server_params is not None:
                    from mcp.client.session import ClientSession
                    from mcp.client.stdio import stdio_client

                    read, write = await stack.enter_async_context(
                        stdio_client(server_params)
                    )
                    session = await stack.enter_async_context(
                        ClientSession(read, write)
                    )
                    await session.initialize()
                    mcp_response = await session.list_tools()
                    openai_tools, tool_by_name = to_openai_tools(mcp_response.tools)

                final_text = ""
                for _ in range(MAX_TOOL_TURNS + 1):
                    completion_args: dict[str, Any] = {
                        "model": MODEL_NAME,
                        "messages": messages,
                    }
                    if openai_tools:
                        completion_args["tools"] = openai_tools
                        completion_args["tool_choice"] = "auto"

                    completion = await openai_client.chat.completions.create(
                        **completion_args
                    )
                    assistant_message = completion.choices[0].message
                    if not assistant_message.tool_calls:
                        final_text = assistant_message.content or ""
                        break

                    messages.append(assistant_message.model_dump(exclude_none=True))
                    for tool_call in assistant_message.tool_calls:
                        tool_name = tool_call.function.name
                        tool = tool_by_name.get(tool_name)
                        if tool is None or session is None:
                            tool_output = f"Unknown MCP tool: {tool_name}"
                        else:
                            try:
                                arguments = json.loads(tool_call.function.arguments or "{}")
                                result = await session.call_tool(
                                    tool.name, arguments=arguments
                                )
                                tool_output = mcp_result_to_text(result)
                            except Exception as tool_error:
                                # Return tool failures to the model so it can recover.
                                tool_output = f"Tool call failed: {tool_error}"
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": tool_output,
                            }
                        )

                if not final_text:
                    final_text = "I couldn't complete the request within the tool-call limit."

            if final_text:
                yield encoder.encode(
                    TextMessageContentEvent(
                        type=EventType.TEXT_MESSAGE_CONTENT,
                        message_id=message_id,
                        delta=final_text,
                    )
                )

            # 4. Close assistant message and finish the run
            yield encoder.encode(
                TextMessageEndEvent(
                    type=EventType.TEXT_MESSAGE_END,
                    message_id=message_id,
                )
            )
            yield encoder.encode(
                RunFinishedEvent(
                    type=EventType.RUN_FINISHED,
                    thread_id=thread_id,
                    run_id=run_id,
                )
            )

        except Exception as exc:
            yield encoder.encode(
                RunErrorEvent(
                    type=EventType.RUN_ERROR,
                    message=str(exc),
                    code="AGENT_ERROR",
                )
            )

    return StreamingResponse(event_stream(), media_type=encoder.get_content_type())

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    reload_enabled = os.environ.get("RELOAD", "false").lower() == "true"

    uvicorn.run(
        "agent:app",
        host=host,
        port=port,
        reload=reload_enabled,
    )
