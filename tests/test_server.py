"""Runs the real server process against tests/fake_backend.py. No model or API key needed.

    pip install -r requirements.txt pytest
    pytest
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).parent.parent
FAKE = ROOT / "tests" / "fake_backend.py"
USER = [{"role": "user", "content": "hello"}]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(url: str, process: subprocess.Popen):
    deadline = time.time() + 60  # the first run also compiles the Anthropic SDK
    while time.time() < deadline:
        assert process.poll() is None, "process exited early"
        try:
            return requests.get(url, timeout=1)
        except requests.ConnectionError:
            time.sleep(0.05)
    raise TimeoutError(url)


@pytest.fixture(scope="session")
def bitnet_dir(tmp_path_factory) -> Path:
    """Looks like a built BitNet checkout, with the stand-in as llama-server."""
    path = tmp_path_factory.mktemp("bitnet")
    binary = path / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    binary.chmod(0o755)
    (path / "model.gguf").write_text("x")
    (path / "BAD.gguf").write_text("x")
    return path


@pytest.fixture(scope="session")
def provider():
    """One fake service that plays both OpenAI and Anthropic."""
    port = free_port()
    process = subprocess.Popen([sys.executable, str(FAKE), "--port", str(port)], stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    wait_for(f"{url}/health", process)
    yield url
    process.kill()


def command(bitnet_dir: Path, *args: str) -> list[str]:
    return [sys.executable, str(ROOT / "bitnet_api_server.py"), "--bitnet-dir", str(bitnet_dir), *args]


def environment(provider: str = "", **extra: str) -> dict:
    # Built from scratch so real keys in your shell are never used.
    return {
        "PATH": os.environ["PATH"],
        "OPENAI_API_KEY": "openai-key",
        "OPENAI_BASE_URL": f"{provider}/v1",
        "ANTHROPIC_API_KEY": "anthropic-key",
        "ANTHROPIC_BASE_URL": provider,
        **extra,
    }


@pytest.fixture(scope="session")
def server(bitnet_dir, provider):
    port = free_port()
    args = ["-m", str(bitnet_dir / "model.gguf"), "--port", str(port), "--providers", "anthropic,openai"]
    process = subprocess.Popen(
        command(bitnet_dir, *args), env=environment(provider), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    url = f"http://127.0.0.1:{port}"
    wait_for(url, process)
    yield url
    process.terminate()
    process.wait(timeout=10)


def chat(server: str, path: str = "/v1/chat/completions", **body) -> requests.Response:
    return requests.post(server + path, json={"model": "bitnet", "messages": USER, **body}, timeout=20)


def content(response: requests.Response) -> str:
    assert response.status_code == 200, response.text
    return response.json()["choices"][0]["message"]["content"]


def events(response: requests.Response) -> list[dict]:
    lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


def streamed_text(response: requests.Response) -> str:
    return "".join(c["delta"].get("content", "") for e in events(response) for c in e["choices"])


# --- Local model ---


def test_issue_1_model_with_a_long_load_log(server):
    """The exact request from issue #1. Used to hang forever."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a short poem about AI."},
    ]
    response = chat(server, model="bitnet.cpp", messages=messages, temperature=0.7, max_tokens=100, stream=True)
    assert streamed_text(response) == "saw 2 messages"


def test_chat(server):
    assert content(chat(server)) == "saw 1 messages"


def test_model_is_optional(server):
    response = requests.post(f"{server}/v1/chat/completions", json={"messages": USER}, timeout=20)
    assert response.json()["model"] == "bitnet"


def test_completion(server):
    response = requests.post(f"{server}/completion", json={"prompt": "hi"}, timeout=20)
    assert response.json()["content"] == "echo hi"


def test_embeddings(server):
    response = requests.post(f"{server}/v1/embeddings", json={"input": "hi"}, timeout=20)
    assert response.json()["data"][0]["embedding"] == [0.1, 0.2]


def test_messages_on_the_local_model(server):
    body = {"system": [{"type": "text", "text": "Be brief."}], "max_tokens": 50}
    message = chat(server, "/v1/messages", **body).json()
    assert message["content"] == [{"type": "text", "text": "saw 2 messages"}]
    assert message["stop_reason"] == "end_turn"
    assert message["usage"] == {"input_tokens": 5, "output_tokens": 3}


def test_messages_on_the_local_model_with_the_anthropic_sdk(server):
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(base_url=server, api_key="unused", max_retries=0)
    with client.messages.stream(model="bitnet", max_tokens=50, messages=USER) as stream:
        assert "".join(stream.text_stream) == "saw 1 messages"
        final = stream.get_final_message()
    assert (final.stop_reason, final.usage.output_tokens) == ("end_turn", 3)

    with pytest.raises(anthropic.RateLimitError, match="backend said no"):
        client.messages.create(model="bitnet", max_tokens=50, messages=[{"role": "user", "content": "FAIL"}])
    with pytest.raises(anthropic.BadRequestError, match="tools are not supported"):
        tool = {"name": "t", "input_schema": {"type": "object"}}
        client.messages.create(model="bitnet", max_tokens=50, messages=USER, tools=[tool])


def test_backend_errors_keep_their_status_and_message(server):
    response = chat(server, messages=[{"role": "user", "content": "FAIL"}])
    assert response.status_code == 429
    assert response.json()["error"]["message"] == "backend said no"


def test_server_stays_responsive_during_a_slow_request(server):
    slow = threading.Thread(target=chat, args=(server,), kwargs={"messages": [{"role": "user", "content": "SLOW"}]})
    slow.start()
    time.sleep(0.3)
    started = time.time()
    requests.get(server, timeout=5)
    assert time.time() - started < 1
    slow.join()


# --- Conversations ---


@pytest.fixture
def conversation(server) -> str:
    conversation_id = requests.post(f"{server}/v1/conversations", timeout=5).json()["conversation_id"]
    return f"/v1/conversations/{conversation_id}"


def history(server: str, conversation: str) -> list[dict]:
    return requests.get(server + conversation, timeout=5).json()["messages"]


def test_conversation_sends_history_and_returns_only_the_new_answer(server, conversation):
    answers = [content(chat(server, f"{conversation}/chat")) for _ in range(3)]
    assert answers == ["saw 1 messages", "saw 3 messages", "saw 5 messages"]
    assert len(history(server, conversation)) == 6


def test_streamed_answers_are_saved_in_the_conversation(server, conversation):
    assert streamed_text(chat(server, f"{conversation}/chat", stream=True)) == "saw 1 messages"
    assert history(server, conversation)[-1] == {"role": "assistant", "content": "saw 1 messages"}


def test_failed_requests_leave_no_trace_in_the_conversation(server, conversation):
    chat(server, f"{conversation}/chat", messages=[{"role": "user", "content": "FAIL"}])
    assert history(server, conversation) == []


def test_plain_chat_is_not_stored(server):
    chat(server, model="bitnet")
    assert requests.get(f"{server}/v1/conversations/bitnet", timeout=5).status_code == 404


# --- Providers ---


def last_request(provider: str) -> dict:
    return requests.get(f"{provider}/last", timeout=5).json()


def test_openai_provider(server, provider):
    assert content(chat(server, model="openai/some-model", seed=1)) == "saw 1 messages"
    sent = last_request(provider)
    assert sent["path"] == "/v1/chat/completions"
    assert sent["headers"]["authorization"] == "Bearer openai-key"
    assert sent["body"] == {"model": "some-model", "messages": USER, "seed": 1}


def test_anthropic_provider_translates_openai_requests(server, provider):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "hi"}, image]},
    ]
    response = chat(
        server, model="anthropic/claude-opus-5-6", messages=messages, temperature=0.7, max_tokens=99, stop="END"
    )
    assert content(response) == "saw 1 messages"
    assert response.json()["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

    sent = last_request(provider)
    assert sent["path"] == "/v1/messages"
    key = sent["headers"].get("x-api-key") or sent["headers"]["authorization"]
    assert key.removeprefix("Bearer ") == "anthropic-key"
    assert sent["body"] == {
        "model": "claude-opus-5-6",
        "system": "Be brief.",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
                ],
            }
        ],
        "max_tokens": 99,
        "stop_sequences": ["END"],
        "stream": True,
    }


def test_anthropic_provider_streams_openai_chunks(server):
    options = {"include_usage": True}
    response = chat(server, model="anthropic/claude-opus-5-6", stream=True, stream_options=options)
    assert streamed_text(response) == "saw 1 messages"
    assert events(response)[-2]["choices"][0]["finish_reason"] == "stop"
    assert events(response)[-1]["usage"]["total_tokens"] == 10


def test_anthropic_refusal_is_reported(server):
    response = chat(server, model="anthropic/claude-opus-5-6", messages=[{"role": "user", "content": "REFUSE"}])
    assert response.json()["choices"][0]["finish_reason"] == "content_filter"


def test_anthropic_provider_rejects_what_it_would_have_to_drop(server):
    response = chat(server, model="anthropic/claude-opus-5-6", tools=[{"type": "function"}])
    assert response.status_code == 400
    assert "/v1/messages" in response.json()["error"]["message"]


def test_native_messages_pass_through_unchanged(server, provider):
    body = {"model": "anthropic/claude-opus-5-6", "messages": USER, "max_tokens": 9, "tools": [{"name": "t"}]}
    headers = {"anthropic-version": "2023-06-01", "anthropic-beta": "some-beta"}
    response = requests.post(f"{server}/v1/messages", json=body, headers=headers, timeout=20)
    assert response.json()["content"] == [{"type": "text", "text": "saw 1 messages"}]
    sent = last_request(provider)
    assert sent["body"]["tools"] == [{"name": "t"}]
    assert sent["headers"]["anthropic-version"] == "2023-06-01"
    assert sent["headers"]["anthropic-beta"] == "some-beta"

    streamed = requests.post(f"{server}/v1/messages", json={**body, "stream": True}, timeout=20)
    assert "event: message_stop" in streamed.text


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_anthropic_errors_keep_their_status(server, path):
    failing = [{"role": "user", "content": "FAIL"}]
    response = chat(server, path, model="anthropic/claude-opus-5-6", messages=failing, max_tokens=9)
    assert response.status_code == 429
    assert response.json()["error"]["message"] == "backend said no"


def test_conversation_with_a_provider(server, conversation):
    first = chat(server, f"{conversation}/chat", model="anthropic/claude-opus-5-6", stream=True)
    assert streamed_text(first) == "saw 1 messages"
    assert content(chat(server, f"{conversation}/chat", model="openai/x")) == "saw 3 messages"


def test_provider_that_is_off(server):
    response = chat(server, model="groq/some-model")
    assert response.status_code == 400
    assert "--providers groq" in response.json()["error"]["message"]


def test_disconnecting_stops_generation(server, provider):
    before = last_request(provider)["stopped_early"]
    slow = [{"role": "user", "content": "SLOW"}]
    body = {"model": "openai/x", "messages": slow, "stream": True}
    with requests.post(f"{server}/v1/chat/completions", json=body, stream=True, timeout=5) as response:
        next(response.iter_lines())
    deadline = time.time() + 5
    while last_request(provider)["stopped_early"] == before and time.time() < deadline:
        time.sleep(0.1)
    assert last_request(provider)["stopped_early"] == before + 1


# --- Safety ---


def test_other_websites_cannot_call_the_server(server):
    def allowed(origin):
        headers = {"Origin": origin, "Access-Control-Request-Method": "POST"}
        response = requests.options(f"{server}/v1/chat/completions", headers=headers, timeout=5)
        return response.headers.get("access-control-allow-origin")

    assert allowed("https://evil.example") is None
    assert allowed("http://localhost:3000") == "http://localhost:3000"

    # A form-style request needs no CORS permission, so it must be refused too.
    data = json.dumps({"messages": USER})
    for headers in ({"Content-Type": "text/plain"}, {}):
        assert requests.post(f"{server}/v1/chat/completions", data=data, headers=headers, timeout=5).status_code == 415


def test_api_key(bitnet_dir, provider):
    port = free_port()
    process = subprocess.Popen(
        command(bitnet_dir, "--port", str(port), "--providers", "openai"),
        env=environment(provider, BITNET_API_KEY="secret"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        assert wait_for(url, process).status_code == 401
        assert requests.get(url, headers={"x-api-key": "wrong"}, timeout=5).status_code == 401
        assert requests.get(url, headers={"x-api-key": "secret"}, timeout=5).status_code == 200
        assert requests.get(url, headers={"Authorization": "Bearer secret"}, timeout=5).status_code == 200
        # Started without -m, so there is no local model to fall back to.
        response = requests.post(
            f"{url}/v1/chat/completions", json={"messages": USER}, headers={"x-api-key": "secret"}, timeout=5
        )
        assert "No local model" in response.json()["error"]["message"]
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.mark.parametrize(
    "args, message",
    [
        (["-m", "missing.gguf"], "Model file not found"),
        (["-m", "{dir}/BAD.gguf"], "llama-server failed to start"),
        (["--providers", "nope"], "Unknown provider"),
        (["--providers", "groq"], "GROQ_API_KEY"),
        (["--providers", "anthropic"], "ANTHROPIC_API_KEY"),
        (["--providers", "openai", "--host", "0.0.0.0"], "BITNET_API_KEY"),
    ],
)
def test_startup_errors(bitnet_dir, tmp_path, args, message):
    args = [arg.format(dir=bitnet_dir) for arg in args]
    env = environment(HOME=str(tmp_path), ANTHROPIC_API_KEY="")
    result = subprocess.run(command(bitnet_dir, *args), env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1
    assert message in result.stderr


def test_stopping_the_server_stops_llama_server(bitnet_dir):
    """Even while a request is running."""
    port = free_port()
    process = subprocess.Popen(
        command(bitnet_dir, "-m", str(bitnet_dir / "model.gguf"), "--port", str(port)),
        env=environment(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wait_for(f"http://127.0.0.1:{port}", process)
    children = subprocess.run(["pgrep", "-P", str(process.pid)], capture_output=True, text=True).stdout.split()
    assert children
    slow = {"messages": [{"role": "user", "content": "STUCK"}]}
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    with pytest.raises(requests.ReadTimeout):
        requests.post(url, json=slow, timeout=0.5)
    process.terminate()
    process.wait(timeout=10)
    for child in children:
        with pytest.raises(ProcessLookupError):
            os.kill(int(child), 0)
