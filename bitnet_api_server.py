#!/usr/bin/env python3
"""
BitNet API Server - OpenAI- and Anthropic-compatible API for Microsoft's BitNet.

Runs BitNet's own `llama-server` once, keeps the model loaded, and adds
conversations plus optional routing to hosted providers ("anthropic/<model>",
"openai/<model>", ...).

Copyright (c) 2024 BitNet API Server Contributors
Released under MIT License
"""

import argparse
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

# OpenAI-compatible providers: name -> (base URL, API key variable).
# <NAME>_BASE_URL overrides the URL. "anthropic" is handled by its own SDK.
OPENAI_COMPATIBLE = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "together": ("https://api.together.ai/v1", "TOGETHER_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "ollama": ("http://127.0.0.1:11434/v1", None),
}
PROVIDERS = ["anthropic", *OPENAI_COMPATIBLE]

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
LOCAL_ORIGINS = r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?"
MAX_CONVERSATIONS = 1000
TIMEOUT = httpx.Timeout(600, connect=10)

# Set by main()
model_path: str | None = None
local_url: str | None = None  # llama-server root, e.g. http://127.0.0.1:51234
local_key = secrets.token_hex(16)  # so only this process can use llama-server
local_process: subprocess.Popen | None = None
enabled_providers: set[str] = set()
anthropic_client: Any = None

conversations: dict[str, list[dict]] = {}


class ChatCompletionRequest(BaseModel):
    """Extra fields (tools, seed, repeat_penalty, ...) are passed on unchanged."""

    model_config = ConfigDict(extra="allow")
    model: str = "bitnet"
    messages: list[dict[str, Any]]
    stream: bool = False


class MessagesRequest(ChatCompletionRequest):
    max_tokens: int


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    prompt: str
    stream: bool = False


class EmbeddingsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "bitnet"
    input: Any


# --- App, auth and errors ---------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The local client ignores HTTP_PROXY and friends.
    async with httpx.AsyncClient(timeout=TIMEOUT, trust_env=False) as local:
        async with httpx.AsyncClient(timeout=TIMEOUT) as remote:
            app.state.local, app.state.remote = local, remote
            yield


def guard(request: Request):
    """Check BITNET_API_KEY, and refuse bodies a web page could send without CORS."""
    expected = os.environ.get("BITNET_API_KEY")
    if expected:
        given = request.headers.get("x-api-key") or request.headers.get(
            "authorization", ""
        ).removeprefix("Bearer ")
        if not secrets.compare_digest(given.encode(), expected.encode()):
            raise HTTPException(401, "Missing or wrong API key")

    has_body = (
        request.headers.get("content-length", "0") != "0"
        or "transfer-encoding" in request.headers
    )
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if has_body and content_type != "application/json":
        raise HTTPException(415, "Content-Type must be application/json")


app = FastAPI(title="BitNet API Server", lifespan=lifespan, dependencies=[Depends(guard)])


class UpstreamError(Exception):
    """An error from llama-server or a provider, passed on with its own status."""

    def __init__(self, status: int, payload: Any):
        self.status = status
        self.payload = payload


def error_body(message: str, kind: str = "invalid_request_error") -> dict:
    # This shape is read correctly by both the OpenAI and the Anthropic SDKs.
    return {"type": "error", "error": {"type": kind, "message": message}}


@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException):
    kind = "authentication_error" if exc.status_code == 401 else "invalid_request_error"
    return JSONResponse(error_body(str(exc.detail), kind), exc.status_code)


@app.exception_handler(UpstreamError)
async def upstream_error(_: Request, exc: UpstreamError):
    return JSONResponse(exc.payload, exc.status)


# --- Routing and forwarding -------------------------------------------------


def route(model: str) -> tuple[str, str]:
    """Split "provider/model". Anything without a known provider is the local model."""
    provider, _, name = model.partition("/")
    if name and provider in PROVIDERS:
        if provider not in enabled_providers:
            raise HTTPException(
                400, f"Provider '{provider}' is off. Start the server with --providers {provider}"
            )
        return provider, name
    if not local_url:
        raise HTTPException(400, "No local model is loaded. Use a model like 'anthropic/<model>'")
    return "local", model


async def forward(provider: str, path: str, body: dict):
    """POST to llama-server or an OpenAI-compatible provider.

    Returns the parsed JSON, or an async iterator of raw SSE bytes if streaming.
    """
    if provider == "local":
        client, url, key = app.state.local, local_url, local_key
    else:
        default_url, key_variable = OPENAI_COMPATIBLE[provider]
        client = app.state.remote
        url = os.environ.get(f"{provider.upper()}_BASE_URL", default_url).rstrip("/")
        key = os.environ[key_variable] if key_variable else None

    headers = {"Authorization": f"Bearer {key}"} if key else {}
    request = client.build_request("POST", url + path, json=body, headers=headers)
    try:
        response = await client.send(request, stream=True)
        if response.status_code == 200 and body.get("stream"):
            return stream_response(response)
        try:
            await response.aread()
        finally:
            await response.aclose()
    except httpx.HTTPError as exc:
        raise UpstreamError(502, error_body(unreachable(provider, exc), "api_error")) from exc

    try:
        payload = response.json()
    except ValueError:
        payload = error_body(response.text[:500] or f"Empty reply from {provider}", "api_error")
        raise UpstreamError(502 if response.is_success else response.status_code, payload)
    if not response.is_success:
        raise UpstreamError(response.status_code, payload)
    return payload


async def stream_response(response: httpx.Response):
    # Closing the response on disconnect also makes llama-server stop generating.
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    except httpx.HTTPError as exc:
        yield sse(error_body(f"Stream interrupted: {type(exc).__name__}", "api_error"))
    finally:
        await response.aclose()


def unreachable(provider: str, exc: Exception) -> str:
    if provider == "local" and local_process and local_process.poll() is not None:
        return f"llama-server stopped (exit code {local_process.returncode}). Restart the server."
    return f"Could not reach {provider}: {type(exc).__name__}"


def sse(data: Any) -> bytes:
    return f"data: {json.dumps(data)}\n\n".encode()


def parse_sse(data: bytes) -> tuple[list, bytes]:
    """Split received bytes into complete events and the unfinished rest."""
    *lines, rest = data.split(b"\n")
    values = [line.strip()[6:] for line in lines if line.startswith(b"data: ")]
    return ["[DONE]" if value == b"[DONE]" else json.loads(value) for value in values], rest


def delta_text(event) -> str:
    """The text in one OpenAI chat.completion.chunk."""
    choices = event.get("choices") if isinstance(event, dict) else None
    return "".join((choice.get("delta") or {}).get("content") or "" for choice in choices or [])


def reply(result):
    """Turn a forward()/chat() result into an HTTP response."""
    if isinstance(result, dict):
        return result
    return StreamingResponse(result, media_type="text/event-stream")


async def chat(body: dict):
    """Run an OpenAI-format chat request on whichever backend its model names."""
    provider, model = route(body.get("model", "bitnet"))
    body = {**body, "model": model}
    if provider == "anthropic":
        return await anthropic_chat(body)
    return await forward(provider, "/v1/chat/completions" if provider == "local" else "/chat/completions", body)


# --- Anthropic --------------------------------------------------------------

FINISH_REASONS = {
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}


def to_anthropic(body: dict) -> dict:
    """Translate an OpenAI-format chat request to Messages API parameters.

    temperature, top_p and top_k are left out: current Claude models reject them.
    """
    response_format = (body.get("response_format") or {}).get("type", "text")
    if body.get("tools") or body.get("functions") or response_format != "text" or (body.get("n") or 1) > 1:
        raise HTTPException(
            400,
            "tools, response_format and n are not translated for anthropic/ models. "
            "Use POST /v1/messages, which supports every Anthropic feature.",
        )

    system, messages = [], []
    for message in body["messages"]:
        role, content = message.get("role"), message.get("content") or ""
        if role in ("system", "developer"):
            system.append(content if isinstance(content, str) else "".join(p.get("text", "") for p in content))
        elif role in ("user", "assistant"):
            if not isinstance(content, str):
                content = [to_anthropic_block(part) for part in content]
            messages.append({"role": role, "content": content})
        else:
            raise HTTPException(400, f"Role '{role}' is not supported for anthropic/ models here")

    params = {
        "model": body["model"],
        "messages": messages,
        "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens") or 16000,
    }
    if system:
        params["system"] = "\n\n".join(system)
    if stop := body.get("stop"):
        params["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    if effort := body.get("reasoning_effort"):
        params["output_config"] = {"effort": {"none": "low", "minimal": "low"}.get(effort, effort)}
    return params


def to_anthropic_block(part: dict) -> dict:
    if part.get("type") == "text":
        return {"type": "text", "text": part["text"]}
    if part.get("type") == "image_url":
        url = part["image_url"]["url"]
        if url.startswith("data:"):
            media_type, _, data = url.removeprefix("data:").partition(";base64,")
            return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
        return {"type": "image", "source": {"type": "url", "url": url}}
    raise HTTPException(400, f"Content type '{part.get('type')}' is not supported for anthropic/ models here")


def anthropic_failure(exc: Exception) -> UpstreamError:
    import anthropic

    if isinstance(exc, anthropic.APIStatusError):
        body = exc.body if isinstance(exc.body, dict) else error_body(exc.message, "api_error")
        return UpstreamError(exc.status_code, body)
    if isinstance(exc, anthropic.APIConnectionError):
        return UpstreamError(502, error_body("Could not reach Anthropic", "api_error"))
    return UpstreamError(500, error_body(f"Anthropic request failed: {exc}", "api_error"))


async def anthropic_chat(body: dict):
    import anthropic

    params = to_anthropic(body)
    try:
        # Always stream from Anthropic so long replies don't hit HTTP timeouts.
        stream = await anthropic_client.messages.stream(**params).__aenter__()
    except anthropic.AnthropicError as exc:
        raise anthropic_failure(exc) from exc

    if body.get("stream"):
        include_usage = (body.get("stream_options") or {}).get("include_usage", False)
        return anthropic_chunks(stream, params["model"], include_usage)

    try:
        message = await stream.get_final_message()
    except anthropic.AnthropicError as exc:
        raise anthropic_failure(exc) from exc
    finally:
        await stream.close()
    return {
        "id": message.id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": message.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(b.text for b in message.content if b.type == "text"),
                },
                "finish_reason": FINISH_REASONS.get(message.stop_reason, "stop"),
            }
        ],
        "usage": openai_usage(message.usage),
    }


async def anthropic_chunks(stream, model: str, include_usage: bool):
    """Re-emit an Anthropic stream as OpenAI chat.completion.chunk events."""
    import anthropic

    base = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
    }

    def chunk(delta: dict, finish: str | None = None) -> bytes:
        return sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    try:
        yield chunk({"role": "assistant", "content": ""})
        async for text in stream.text_stream:
            yield chunk({"content": text})
        message = await stream.get_final_message()
        yield chunk({}, FINISH_REASONS.get(message.stop_reason, "stop"))
        if include_usage:
            yield sse({**base, "choices": [], "usage": openai_usage(message.usage)})
        yield b"data: [DONE]\n\n"
    except anthropic.AnthropicError as exc:
        yield sse(anthropic_failure(exc).payload)
    finally:
        await stream.close()


def openai_usage(usage) -> dict:
    prompt = (
        usage.input_tokens
        + (usage.cache_read_input_tokens or 0)
        + (usage.cache_creation_input_tokens or 0)
    )
    return {
        "prompt_tokens": prompt,
        "completion_tokens": usage.output_tokens,
        "total_tokens": prompt + usage.output_tokens,
    }


async def anthropic_messages(body: dict, headers: dict):
    """Pass a native Messages request through untouched, and its reply back untouched."""
    import anthropic

    known = {key: body.pop(key) for key in ("model", "messages", "max_tokens")}
    streaming = body.pop("stream", False)
    try:
        response = await anthropic_client.messages.with_streaming_response.create(
            **known, stream=streaming, extra_body=body, extra_headers=headers, timeout=600
        ).__aenter__()
        if not streaming:
            try:
                return json.loads(await response.read())
            finally:
                await response.close()
    except anthropic.AnthropicError as exc:
        raise anthropic_failure(exc) from exc

    async def raw():
        try:
            async for chunk in response.iter_bytes():
                yield chunk
        finally:
            await response.close()

    return raw()


# --- Messages API for the local model ----------------------------------------
# Translated here because only newer BitNet versions have it built in.

STOP_REASONS = {"length": "max_tokens", "content_filter": "refusal"}


def from_anthropic(body: dict) -> dict:
    """Translate a Messages API request to an OpenAI-format chat request."""
    if body.get("tools"):
        raise HTTPException(400, "tools are not supported on /v1/messages with the local model")

    def text_of(content) -> str:
        if isinstance(content, str):
            return content
        if unsupported := [b.get("type") for b in content if b.get("type") not in ("text", "thinking")]:
            raise HTTPException(400, f"Content type '{unsupported[0]}' is not supported by the local model")
        return "".join(b["text"] for b in content if b["type"] == "text")

    messages = [{"role": m["role"], "content": text_of(m["content"])} for m in body["messages"]]
    if system := body.get("system"):
        messages.insert(0, {"role": "system", "content": text_of(system)})
    request = {"model": body["model"], "messages": messages, "max_tokens": body["max_tokens"]}
    request |= {key: body[key] for key in ("temperature", "top_p", "top_k") if key in body}
    if stop := body.get("stop_sequences"):
        request["stop"] = stop
    if body.get("stream"):
        request |= {"stream": True, "stream_options": {"include_usage": True}}
    return request


async def local_messages(body: dict):
    result = await forward("local", "/v1/chat/completions", from_anthropic(body))
    message = {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    if not isinstance(result, dict):
        return local_message_events(result, message)
    choice = result["choices"][0]
    return {
        **message,
        "content": [{"type": "text", "text": choice["message"].get("content") or ""}],
        "stop_reason": STOP_REASONS.get(choice.get("finish_reason"), "end_turn"),
        "usage": anthropic_usage(result.get("usage")),
    }


def anthropic_usage(usage: dict | None) -> dict:
    usage = usage or {}
    return {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)}


async def local_message_events(stream, message: dict):
    """Re-emit an OpenAI chat stream as Messages API events."""

    def event(kind: str, **data) -> bytes:
        return f"event: {kind}\n".encode() + sse({"type": kind, **data})

    yield event("message_start", message=message)
    yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
    pending, stop_reason, usage = b"", "end_turn", None
    async for data in stream:
        chunks, pending = parse_sse(pending + data)
        for chunk in chunks:
            if chunk == "[DONE]":
                continue
            if "error" in chunk:
                yield event("error", error=chunk["error"])
                return
            if text := delta_text(chunk):
                yield event("content_block_delta", index=0, delta={"type": "text_delta", "text": text})
            for choice in chunk.get("choices") or []:
                if reason := choice.get("finish_reason"):
                    stop_reason = STOP_REASONS.get(reason, "end_turn")
            usage = chunk.get("usage") or usage
    yield event("content_block_stop", index=0)
    delta = {"stop_reason": stop_reason, "stop_sequence": None}
    yield event("message_delta", delta=delta, usage=anthropic_usage(usage))
    yield event("message_stop")


# --- Endpoints --------------------------------------------------------------


@app.get("/")
async def root():
    return {
        "message": "BitNet API Server is running",
        "model": os.path.basename(model_path) if model_path else None,
        "providers": sorted(enabled_providers),
    }


@app.get("/v1/models")
async def models():
    """The local model. Provider models are addressed as "provider/model"."""
    data = []
    if model_path:
        data.append({"id": os.path.basename(model_path), "object": "model", "created": 0, "owned_by": "bitnet"})
    return {"object": "list", "data": data}


@app.post("/completion")
async def completion(request: CompletionRequest):
    """Raw text completion on the local model (llama-server's native format)."""
    route("")  # fails if there is no local model
    return reply(await forward("local", "/completion", request.model_dump(exclude_unset=True)))


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat, for the local model and every enabled provider."""
    return reply(await chat(request.model_dump(exclude_unset=True)))


@app.post("/v1/messages")
async def messages(request: MessagesRequest, http_request: Request):
    """Anthropic-compatible Messages API, for the local model and anthropic/ models."""
    body = request.model_dump(exclude_unset=True)
    provider, body["model"] = route(request.model)
    if provider == "local":
        return reply(await local_messages(body))
    if provider != "anthropic":
        raise HTTPException(400, f"'{provider}' has no Messages API here. Use /v1/chat/completions")
    headers = {
        name: http_request.headers[name]
        for name in ("anthropic-version", "anthropic-beta")
        if name in http_request.headers
    }
    return reply(await anthropic_messages(body, headers))


@app.post("/v1/embeddings")
async def embeddings(request: EmbeddingsRequest):
    """Embeddings. Locally this needs an embedding model and --embeddings."""
    body = request.model_dump(exclude_unset=True)
    provider, body["model"] = route(request.model)
    if provider == "anthropic":
        raise HTTPException(400, "Anthropic has no embeddings API")
    return await forward(provider, "/v1/embeddings" if provider == "local" else "/embeddings", body)


@app.post("/v1/conversations")
async def create_conversation():
    """Create a conversation. Conversations live in memory until the server stops."""
    conversation_id = f"conv_{uuid.uuid4().hex}"
    get_or_create(conversation_id)
    return {"conversation_id": conversation_id}


def get_or_create(conversation_id: str) -> list[dict]:
    if conversation_id not in conversations and len(conversations) >= MAX_CONVERSATIONS:
        conversations.pop(next(iter(conversations)))  # drop the oldest
    return conversations.setdefault(conversation_id, [])


@app.get("/v1/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    if conversation_id not in conversations:
        raise HTTPException(404, "Conversation not found")
    return {"conversation_id": conversation_id, "messages": conversations[conversation_id]}


@app.post("/v1/conversations/{conversation_id}/chat")
async def conversation_chat(conversation_id: str, request: ChatCompletionRequest):
    """Send the last user message with the stored history in front of it.

    A system message is used when it comes with the first message.
    """
    history = get_or_create(conversation_id)
    new = [m for m in request.messages if m.get("role") == "user"][-1:]
    if not new:
        raise HTTPException(400, "messages needs a user message")
    if not history:
        new = [m for m in request.messages if m.get("role") == "system"] + new

    body = request.model_dump(exclude_unset=True)
    result = await chat({**body, "messages": history + new})
    if not isinstance(result, dict):
        return reply(remember(result, history, new))

    # Saved only once the model has answered, so a failed request leaves no trace.
    answer = result["choices"][0]["message"].get("content") or ""
    history.extend([*new, {"role": "assistant", "content": answer}])
    return {**result, "conversation_id": conversation_id}


async def remember(stream, history: list[dict], new: list[dict]):
    """Pass a chat stream through and save the full answer when it completes."""
    pending, answer, failed = b"", "", False
    async for data in stream:
        yield data
        events, pending = parse_sse(pending + data)
        for event in events:
            answer += delta_text(event)
            failed = failed or (isinstance(event, dict) and "error" in event)
    if answer and not failed:
        history.extend([*new, {"role": "assistant", "content": answer}])


# --- Startup ----------------------------------------------------------------


def find_llama_server(bitnet_dir: str) -> str | None:
    bin_dir = os.path.join(bitnet_dir, "build", "bin")
    names = ["llama-server"]
    if platform.system() == "Windows":
        names = [os.path.join("Release", "llama-server.exe"), "llama-server.exe"]
    paths = [os.path.join(bin_dir, name) for name in names]
    return next((path for path in paths if os.path.isfile(path)), None)


def start_llama_server(executable: str, args: argparse.Namespace) -> None:
    """Start llama-server on a free local port and wait until the model is loaded."""
    global local_process, local_url

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        executable,
        "-m", args.model,
        "-c", str(args.ctx_size),
        "-t", str(args.threads),
        "-n", str(args.n_predict),
        "-np", str(args.parallel),
        "-ngl", "0",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]  # fmt: skip
    if args.embeddings:
        command.append("--embeddings")

    # Its output goes straight to this terminal. Never use subprocess.PIPE here
    # without reading it: some models log more than a pipe holds, and
    # llama-server would then block forever (issue #1).
    local_process = subprocess.Popen(command, env={**os.environ, "LLAMA_API_KEY": local_key})
    url = f"http://127.0.0.1:{port}"
    with httpx.Client(trust_env=False, timeout=5) as client:
        while True:
            if local_process.poll() is not None:
                raise RuntimeError(f"llama-server failed to start (exit code {local_process.returncode})")
            try:
                if client.get(f"{url}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
    local_url = url


def stop_llama_server() -> None:
    if local_process and local_process.poll() is None:
        local_process.terminate()
        try:
            local_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            local_process.kill()


def enable_providers(names: list[str]) -> str | None:
    """Turn providers on. Returns an error message if one can't be used."""
    global anthropic_client

    for name in names:
        if name not in PROVIDERS:
            return f"Unknown provider '{name}'. Choose from: {', '.join(PROVIDERS)}"
        if name == "anthropic":
            try:
                import anthropic
            except ImportError:
                return "The anthropic provider needs its SDK: pip install anthropic"
            # Finds ANTHROPIC_API_KEY or an `ant auth login` profile by itself.
            client = anthropic.AsyncAnthropic()
            if not (client.api_key or client.auth_token or client.credentials):
                return "Provider 'anthropic' needs ANTHROPIC_API_KEY to be set"
            anthropic_client = client
        else:
            key_variable = OPENAI_COMPATIBLE[name][1]
            if key_variable and not os.environ.get(key_variable):
                return f"Provider '{name}' needs {key_variable} to be set"
        enabled_providers.add(name)
    return None


def main() -> int:
    global model_path

    parser = argparse.ArgumentParser(description="BitNet API Server")
    parser.add_argument("-m", "--model", help="Path to the GGUF model file")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    parser.add_argument("--bitnet-dir", default=".", help="Folder of the built Microsoft BitNet repository")
    parser.add_argument("-t", "--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("-c", "--ctx-size", type=int, default=2048, help="Context size, shared by parallel requests")
    parser.add_argument("-n", "--n-predict", type=int, default=512, help="Max new tokens if a request sets none")
    parser.add_argument("--parallel", type=int, default=1, help="Requests the model handles at once")
    parser.add_argument("--embeddings", action="store_true", help="The model is an embedding model")
    parser.add_argument("--providers", default="", help=f"Comma-separated, from: {', '.join(PROVIDERS)}")
    parser.add_argument("--cors-origin", action="append", default=[], help="Extra web origin to allow ('*' for any)")
    args = parser.parse_args()

    names = [name.strip().lower() for name in args.providers.split(",") if name.strip()]
    if not args.model and not names:
        parser.error("give a model with -m, or --providers, or both")
    if problem := enable_providers(names):
        print(f"Error: {problem}", file=sys.stderr)
        return 1
    if names and args.host not in LOOPBACK_HOSTS and not os.environ.get("BITNET_API_KEY"):
        print(
            f"Error: --host {args.host} would let anyone on the network spend your provider "
            "credits. Set BITNET_API_KEY first.",
            file=sys.stderr,
        )
        return 1

    app.add_middleware(
        CORSMiddleware,
        allow_origins=args.cors_origin,
        allow_origin_regex=LOCAL_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        if args.model:
            executable = find_llama_server(args.bitnet_dir)
            if not os.path.isfile(args.model):
                print(f"Error: Model file not found: {args.model}", file=sys.stderr)
                return 1
            if not executable:
                print(
                    f"Error: llama-server not found under {os.path.join(args.bitnet_dir, 'build', 'bin')}. "
                    "Build Microsoft BitNet first, or point --bitnet-dir at it.",
                    file=sys.stderr,
                )
                return 1
            model_path = args.model
            print(f"Loading {model_path} ...", flush=True)
            start_llama_server(executable, args)
        print(f"BitNet API Server: http://{args.host}:{args.port}", flush=True)
        # Without the timeout, a request that is still running would block shutdown.
        uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=3)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        stop_llama_server()
    return 0


if __name__ == "__main__":
    sys.exit(main())
