import asyncio
import json
import socket
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import AliasChoices, BaseModel, Field

from config import (
    API_HOST,
    API_PORT,
    LANGSMITH_PROJECT,
    LANGSMITH_TRACING,
    MCP_SERVER_HOST,
    MCP_SERVER_PORT,
    MCP_SERVER_STARTUP_TIMEOUT,
)
from checkpoint import delete_thread, get_checkpointer
from graph import build_graph
from state import empty_user_profile

app_checkpointer = None
app_graph = None
app_mcp_process: asyncio.subprocess.Process | None = None
EMPTY_RESPONSE_FALLBACK = (
    "I couldn't complete that step cleanly. Please send your message once more."
)


def _graph_config(thread_id: str, *, route_name: str) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": route_name,
        "tags": ["money-mentor", route_name],
        "metadata": {
            "thread_id": thread_id,
            "route": route_name,
            "langsmith_project": LANGSMITH_PROJECT,
        },
    }


def _is_mcp_server_running(host: str = MCP_SERVER_HOST, port: int = MCP_SERVER_PORT) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


async def _wait_for_mcp_server(
    host: str = MCP_SERVER_HOST,
    port: int = MCP_SERVER_PORT,
    timeout: float = MCP_SERVER_STARTUP_TIMEOUT,
) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout

    while asyncio.get_running_loop().time() < deadline:
        if _is_mcp_server_running(host, port):
            return True
        await asyncio.sleep(0.2)

    return False


async def _ensure_mcp_server() -> None:
    global app_mcp_process

    if _is_mcp_server_running():
        return

    backend_root = Path(__file__).resolve().parent
    app_mcp_process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(backend_root / "server.py"),
        cwd=str(backend_root),
    )

    if await _wait_for_mcp_server():
        return

    if app_mcp_process.returncode is None:
        app_mcp_process.terminate()
        try:
            await asyncio.wait_for(app_mcp_process.wait(), timeout=5)
        except asyncio.TimeoutError:
            app_mcp_process.kill()
            await app_mcp_process.wait()

    raise RuntimeError(
        f"Finance MCP server failed to start on {MCP_SERVER_HOST}:{MCP_SERVER_PORT}"
    )


async def _shutdown_mcp_server() -> None:
    global app_mcp_process

    if app_mcp_process is None:
        return

    if app_mcp_process.returncode is None:
        app_mcp_process.terminate()
        try:
            await asyncio.wait_for(app_mcp_process.wait(), timeout=5)
        except asyncio.TimeoutError:
            app_mcp_process.kill()
            await app_mcp_process.wait()

    app_mcp_process = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global app_checkpointer, app_graph

    await _ensure_mcp_server()
    async with get_checkpointer() as app_checkpointer:
        app_graph = build_graph(checkpointer=app_checkpointer)
        if LANGSMITH_TRACING:
            print(f"LangSmith tracing enabled for project: {LANGSMITH_PROJECT}")
        try:
            yield
        finally:
            await _shutdown_mcp_server()


app = FastAPI(
    title="Finance AI Agent",
    description="Multi-agent personal finance assistant powered by LangGraph + MCP",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    thread_id: str = Field(
        validation_alias=AliasChoices("thread_id", "threadId", "user_id", "userId")
    )
    message: str = Field(validation_alias=AliasChoices("message", "msg", "text"))


class ResumeRequest(BaseModel):
    thread_id: str = Field(
        validation_alias=AliasChoices("thread_id", "threadId", "user_id", "userId")
    )
    answer: str = Field(validation_alias=AliasChoices("answer", "message", "msg", "text"))


class ResumeAnswerRequest(BaseModel):
    answer: str = Field(validation_alias=AliasChoices("answer", "message", "msg", "text"))


class ChatResponse(BaseModel):
    thread_id: str
    response: Optional[str] = None
    interrupted: bool = False
    question: Optional[str] = None
    field: Optional[str] = None
    progress: Optional[str] = None


def _build_interrupt_response(thread_id: str, payload: dict) -> ChatResponse:
    question = payload.get("question", "")
    field = payload.get("collecting_field", "")
    fields_remaining = payload.get("fields_remaining", 0)
    fields_done = payload.get("fields_done", 0)
    total = fields_done + fields_remaining

    return ChatResponse(
        thread_id=thread_id,
        response=question,
        interrupted=True,
        question=question,
        field=field,
        progress=f"{fields_done} of {total} fields collected",
    )


def _interrupt_payload(snapshot) -> Optional[dict]:
    tasks = getattr(snapshot, "tasks", None) or []

    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or []
        if not interrupts:
            continue

        payload = interrupts[0].value
        if isinstance(payload, dict):
            return payload

    return None


async def _interrupt_response(thread_id: str, config: dict) -> Optional[ChatResponse]:
    snapshot = await app_graph.aget_state(config)
    payload = _interrupt_payload(snapshot)
    if payload is None:
        return None
    return _build_interrupt_response(thread_id, payload)


async def run_graph(config: dict, input_data) -> ChatResponse:
    thread_id = config["configurable"]["thread_id"]

    try:
        result = await app_graph.ainvoke(input_data, config)

        # LangGraph may surface interrupts as part of the returned payload
        # instead of raising GraphInterrupt, depending on runtime/version.
        if isinstance(result, dict) and result.get("__interrupt__"):
            interrupt_response = await _interrupt_response(thread_id, config)
            if interrupt_response is not None:
                return interrupt_response

        interrupt_response = await _interrupt_response(thread_id, config)
        if interrupt_response is not None and not result.get("agent_response"):
            return interrupt_response

        return ChatResponse(
            thread_id=thread_id,
            response=result.get("agent_response") or EMPTY_RESPONSE_FALLBACK,
            interrupted=False,
        )
    except Exception as exc:
        if "GraphInterrupt" in type(exc).__name__:
            interrupt_response = await _interrupt_response(thread_id, config)
            if interrupt_response is not None:
                return interrupt_response

        raise HTTPException(status_code=500, detail=str(exc))


async def _chat_with_thread(thread_id: str, message: str) -> ChatResponse:
    config = _graph_config(thread_id, route_name="chat")
    snapshot = await app_graph.aget_state(config)
    values = snapshot.values or {}

    input_data = {"messages": [{"role": "user", "content": message}]}
    if not values:
        input_data = {
            "messages": [{"role": "user", "content": message}],
            "active_intent": None,
            "is_followup": False,
            "user_profile": empty_user_profile(),
            "required_fields": [],
            "missing_fields": [],
            "data_ready": False,
            "agent_response": None,
        }

    return await run_graph(config, input_data)


async def _resume_with_thread(thread_id: str, answer: str) -> ChatResponse:
    config = _graph_config(thread_id, route_name="resume")

    try:
        result = await app_graph.ainvoke(Command(resume=answer), config)

        if isinstance(result, dict) and result.get("__interrupt__"):
            interrupt_response = await _interrupt_response(thread_id, config)
            if interrupt_response is not None:
                return interrupt_response

        interrupt_response = await _interrupt_response(thread_id, config)
        if interrupt_response is not None and not result.get("agent_response"):
            return interrupt_response

        return ChatResponse(
            thread_id=thread_id,
            response=result.get("agent_response") or EMPTY_RESPONSE_FALLBACK,
            interrupted=False,
        )
    except Exception as exc:
        if "GraphInterrupt" in type(exc).__name__:
            interrupt_response = await _interrupt_response(thread_id, config)
            if interrupt_response is not None:
                return interrupt_response

        raise HTTPException(status_code=500, detail=str(exc))


async def _chat_or_resume_with_thread(thread_id: str, message: str) -> ChatResponse:
    config = _graph_config(thread_id, route_name="chat")
    snapshot = await app_graph.aget_state(config)

    if _interrupt_payload(snapshot) is not None:
        return await _resume_with_thread(thread_id, message)

    return await _chat_with_thread(thread_id, message)


async def _extract_message_text(request: Request) -> str:
    message_text = ""
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        try:
            form = await request.form()
        except Exception:
            form = None

        if form is not None:
            message_text = str(form.get("message") or form.get("text") or "").strip()

    raw_text = (await request.body()).decode("utf-8", errors="ignore").strip()

    if raw_text and not message_text:
        try:
            parsed_body = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed_body = None

        if isinstance(parsed_body, dict):
            message_text = str(parsed_body.get("message") or parsed_body.get("text") or "").strip()
        elif isinstance(parsed_body, str):
            message_text = parsed_body.strip()

        if not message_text:
            form_fields = parse_qs(raw_text, keep_blank_values=True)
            message_text = str(
                (form_fields.get("message") or form_fields.get("text") or [""])[0]
            ).strip()

        if not message_text:
            message_text = raw_text

    return message_text


def _sse_response(payload: dict) -> StreamingResponse:
    async def event_stream():
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    return await _chat_or_resume_with_thread(request.thread_id, request.message)


@app.post("/chat/{thread_id}", include_in_schema=False)
async def chat_stream(thread_id: str, request: Request):
    message_text = await _extract_message_text(request)
    config = _graph_config(thread_id, route_name="chat_stream")

    if not message_text:
        pending_interrupt = await _interrupt_response(thread_id, config)
        if pending_interrupt is not None:
            return _sse_response(
                {
                    "type": "response",
                    "thread_id": thread_id,
                    "text": pending_interrupt.question or "",
                    "interrupted": True,
                    "question": pending_interrupt.question,
                    "field": pending_interrupt.field,
                    "progress": pending_interrupt.progress,
                }
            )

        return _sse_response(
            {
                "type": "response",
                "thread_id": thread_id,
                "text": "Please send a message in the request body.",
            }
        )

    async def event_stream():
        try:
            response = await _chat_or_resume_with_thread(thread_id, message_text)
            text = response.question if response.interrupted else (response.response or "")
            payload = {
                "type": "response",
                "thread_id": thread_id,
                "text": text,
            }
            if response.interrupted:
                payload["interrupted"] = True
                payload["question"] = response.question
                payload["field"] = response.field
                payload["progress"] = response.progress

            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
            yield f"data: {json.dumps({'type': 'response', 'thread_id': thread_id, 'text': detail}, ensure_ascii=False)}\n\n"
        except Exception:
            traceback.print_exc()
            error_text = (
                "I hit a backend hiccup while putting your answer together. "
                "Please send that once more and I will keep it practical."
            )
            yield f"data: {json.dumps({'type': 'response', 'thread_id': thread_id, 'text': error_text}, ensure_ascii=False)}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/resume", response_model=ChatResponse, include_in_schema=False)
async def resume(request: ResumeRequest):
    return await _resume_with_thread(request.thread_id, request.answer)


@app.post("/resume/{thread_id}", response_model=ChatResponse, include_in_schema=False)
async def resume_with_path_thread(thread_id: str, request: ResumeAnswerRequest):
    return await _resume_with_thread(thread_id, request.answer)


@app.get("/profile/{thread_id}")
async def get_profile(thread_id: str):
    config = _graph_config(thread_id, route_name="get_profile")
    snapshot = await app_graph.aget_state(config)
    values = snapshot.values or {}
    profile = values.get("user_profile", empty_user_profile())
    return {
        "thread_id": thread_id,
        "user_id": thread_id,
        "profile": profile,
        "user_profile": profile,
        "active_intent": values.get("active_intent"),
    }


@app.delete("/profile/{thread_id}")
async def reset_profile(thread_id: str):
    deleted = await delete_thread(app_checkpointer, thread_id)
    return {
        "status": "reset" if deleted else "reset-not-supported-by-checkpointer",
        "thread_id": thread_id,
        "user_id": thread_id,
    }


@app.delete("/reset/{thread_id}")
async def reset_conversation(thread_id: str):
    return await reset_profile(thread_id)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "Finance AI Agent",
        "mcp_server_running": _is_mcp_server_running(),
        "langsmith_tracing": LANGSMITH_TRACING,
        "langsmith_project": LANGSMITH_PROJECT if LANGSMITH_TRACING else None,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
