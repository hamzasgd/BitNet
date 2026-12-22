#!/usr/bin/env python3
"""Stand-in for llama-server, and for the OpenAI and Anthropic APIs.

Echoes how many messages it saw, and serves the last request at GET /last.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

last = {}
stopped_early = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_events(self, events, delay=0.0):
        global stopped_early
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for event in events:
                name = f"event: {event['type']}\n" if isinstance(event, dict) and "type" in event else ""
                data = event if isinstance(event, str) else json.dumps(event)
                self.wfile.write(f"{name}data: {data}\n\n".encode())
                self.wfile.flush()
                time.sleep(delay)
        except OSError:
            stopped_early += 1

    def do_GET(self):
        if self.path == "/health":
            self.send({"status": "ok"})
        elif self.path == "/last":
            self.send({**last, "stopped_early": stopped_early})
        else:
            self.send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last.clear()
        last.update(path=self.path, body=body, headers={k.lower(): v for k, v in self.headers.items()})

        required = os.environ.get("LLAMA_API_KEY")
        if required and self.headers.get("Authorization") != f"Bearer {required}":
            return self.send({"error": {"message": "Invalid API Key"}}, 401)

        text = json.dumps(body)
        if "SLOW" in text and not body.get("stream"):
            time.sleep(2)
        if "STUCK" in text:
            time.sleep(60)
        if "FAIL" in text:
            return self.send({"error": {"type": "overloaded_error", "message": "backend said no"}}, 429)

        if self.path == "/completion":
            return self.send({"content": f"echo {body['prompt']}", "stop": True})
        if self.path.endswith("/embeddings"):
            return self.send({"object": "list", "data": [{"index": 0, "embedding": [0.1, 0.2]}]})
        words = ["saw ", str(len(body["messages"])), " messages"]
        if self.path.endswith("/messages"):
            return self.anthropic(body, words)
        self.openai(body, words)

    def openai(self, body, words):
        usage = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        if body.get("stream"):
            repeat, delay = (200, 0.05) if "SLOW" in json.dumps(body) else (1, 0)
            chunks = [{"choices": [{"index": 0, "delta": {"content": w}}]} for w in words * repeat]
            end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            return self.send_events([*chunks, end, {"choices": [], "usage": usage}, "[DONE]"], delay)
        message = {"role": "assistant", "content": "".join(words)}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        self.send({"object": "chat.completion", "model": body["model"], "choices": [choice], "usage": usage})

    def anthropic(self, body, words):
        usage = {"input_tokens": 7, "output_tokens": 3}
        message = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                   "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}  # fmt: skip
        stop = "refusal" if "REFUSE" in json.dumps(body) else "end_turn"
        if not body.get("stream"):
            content = [{"type": "text", "text": "".join(words)}]
            return self.send({**message, "content": content, "stop_reason": stop})
        text = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
        deltas = [
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": w}} for w in words
        ]
        self.send_events([
            {"type": "message_start", "message": message}, text, *deltas,
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": usage},
            {"type": "message_stop"},
        ])  # fmt: skip


if __name__ == "__main__":
    if any("BAD" in arg for arg in sys.argv):
        sys.exit("error: unable to load model")
    # Falcon3-10B logs one line for each of its 2,022 special tokens while
    # loading: about 150 KB, more than a 64 KB pipe holds (issue #1).
    for i in range(2022):
        print(f"llm_load_vocab: control token: {i:6d} '>>UNUSED_{i}<<' is not marked as EOG", file=sys.stderr)
    port = int(sys.argv[sys.argv.index("--port") + 1])
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
