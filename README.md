# BitNet API Server

An API server for [Microsoft's BitNet](https://github.com/microsoft/BitNet) 1-bit LLMs. It speaks both the OpenAI and the Anthropic API format, keeps conversations, and can also send requests to hosted providers such as Anthropic and OpenAI.

## Features

- OpenAI-compatible chat (`/v1/chat/completions`) and embeddings (`/v1/embeddings`)
- Anthropic-compatible messages (`/v1/messages`)
- Streaming everywhere
- Conversation management
- One API for local BitNet and hosted models: Anthropic, OpenAI, OpenRouter, Groq, Mistral, DeepSeek, Gemini, Together, xAI and Ollama

The model is loaded once and stays in memory. The server runs BitNet's own `llama-server`, so each model's built-in chat template is used.

## Requirements

- Python 3.10+
- A built copy of [Microsoft BitNet](https://github.com/microsoft/BitNet) and a model, unless you only use hosted providers

## Installation

1. Get Microsoft BitNet and a model. You need `git`, CMake and Clang (on a Mac: `xcode-select --install` and `brew install cmake`).

```bash
git clone https://github.com/microsoft/BitNet.git
cd BitNet
git checkout 404980e
git submodule update --init --recursive

curl -L --create-dirs -o models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
  https://huggingface.co/microsoft/BitNet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf
```

Then build it. On a Mac with Apple Silicon this takes under a minute:

```bash
python3 utils/codegen_tl1.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 64,128,64 --bm 32,64,32
cmake -B build -DBITNET_ARM_TL1=OFF -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
cmake --build build --config Release --target llama-server -j 8
```

On other machines, use Microsoft's `setup_env.py` as their README describes. We have only tested Apple Silicon.

**Why `404980e`?** It is the newest version we found that gives correct answers on Apple Silicon. Microsoft's versions from March 2026 (`01eb415`) and July 2026 (`0b341e5`) print only `!!!!` or `@@@@` there ([microsoft/BitNet#585](https://github.com/microsoft/BitNet/issues/585), [microsoft/BitNet#641](https://github.com/microsoft/BitNet/issues/641)). This server is written to work with newer versions too, so you can switch once those are fixed.

2. Install this server's requirements, from this repository's folder:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python bitnet_api_server.py --bitnet-dir /path/to/BitNet -m /path/to/BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf
```

The server is then at http://127.0.0.1:8080, with interactive docs at `/docs`.

| Option | Description | Default |
|--------|-------------|---------|
| `-m`, `--model` | GGUF model file. Optional if you use `--providers` | |
| `--bitnet-dir` | Folder of the built Microsoft BitNet repository | current folder |
| `--host`, `--port` | Address to listen on | `127.0.0.1`, `8080` |
| `-t`, `--threads` | CPU threads | 4 |
| `-c`, `--ctx-size` | Context size in tokens | 2048 |
| `-n`, `--n-predict` | Max new tokens when a request sets none | 512 |
| `--parallel` | Requests the model handles at once. They share the context size | 1 |
| `--embeddings` | The model is an embedding model | off |
| `--providers` | Hosted providers to turn on, comma-separated | none |
| `--cors-origin` | Extra website allowed to call the server from a browser. Repeatable, `*` for any | localhost only |

Set the `BITNET_API_KEY` environment variable to require that key on every request, as `Authorization: Bearer <key>` or `x-api-key: <key>`.

## Endpoints

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | OpenAI-compatible chat |
| `POST /v1/messages` | Anthropic-compatible messages |
| `POST /v1/embeddings` | Embeddings (needs an embedding model) |
| `POST /completion` | Raw text completion on the local model |
| `GET /v1/models` | The local model |
| `POST /v1/conversations` | Create a conversation |
| `GET /v1/conversations/{id}` | Get its messages |
| `POST /v1/conversations/{id}/chat` | Send a message in it |

See [BitNet_API_Guide.md](BitNet_API_Guide.md) for examples of each.

### Use it with the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
response = client.chat.completions.create(
    model="bitnet",
    messages=[{"role": "user", "content": "Write a short poem about AI."}],
)
print(response.choices[0].message.content)
```

### Use it with the Anthropic SDK

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8080", api_key="unused")
message = client.messages.create(
    model="bitnet",
    max_tokens=200,
    messages=[{"role": "user", "content": "Write a short poem about AI."}],
)
print(message.content[0].text)
```

## Hosted providers

Turn on the ones you want with `--providers`, and set their keys:

```bash
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
python bitnet_api_server.py --providers anthropic,openai
```

For Anthropic you can sign in with `ant auth login` instead of setting a key ([install the `ant` CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)).

Then put the provider in front of the model name. Any other model name means the local BitNet model.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "anthropic/claude-opus-5-6", "messages": [{"role": "user", "content": "Hello!"}]}'
```

| Provider | Key variable |
|----------|--------------|
| `anthropic` | `ANTHROPIC_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `groq` | `GROQ_API_KEY` |
| `mistral` | `MISTRAL_API_KEY` |
| `deepseek` | `DEEPSEEK_API_KEY` |
| `gemini` | `GEMINI_API_KEY` |
| `together` | `TOGETHER_API_KEY` |
| `xai` | `XAI_API_KEY` |
| `ollama` | none |

For any other OpenAI-compatible service (vLLM, LM Studio, ...), set `OPENAI_BASE_URL`. Every provider has a matching `<NAME>_BASE_URL`.

Notes on `anthropic/` models:

- `/v1/messages` supports every Anthropic feature. (On the local model it supports text and streaming, but not tools.) `/v1/chat/completions` translates text, images, streaming, `stop` and `reasoning_effort`. It refuses `tools` and `response_format` instead of ignoring them.
- `temperature`, `top_p` and `top_k` are left out on `/v1/chat/completions`, because current Claude models reject them.
- Thinking counts towards `max_tokens`, so a very low limit can give an empty answer.

**Requests to hosted providers cost money.** Anyone who can reach the server can spend your credits, so the server won't listen on a network address with providers on unless `BITNET_API_KEY` is set.

## Tests

```bash
pip install pytest
pytest
```

The tests use a stand-in for BitNet and the providers, so they need no model or API key. To check a running server, use `python api_test.py`.

## License

MIT License

```
Copyright (c) 2024 BitNet API Server Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Acknowledgements

This project serves as an API wrapper for [Microsoft's BitNet framework](https://github.com/microsoft/BitNet). All credit for the underlying BitNet implementation goes to Microsoft and the BitNet contributors.

## Related Projects

- [Microsoft BitNet](https://github.com/microsoft/BitNet) - Official inference framework for 1-bit LLMs
- [BitNet Models](https://huggingface.co/microsoft/BitNet-b1.58-2B-4T-gguf) - Official BitNet models on Hugging Face

## Disclaimer

This is not an official Microsoft product. This project is a community contribution to make BitNet more accessible through a standard API interface. 