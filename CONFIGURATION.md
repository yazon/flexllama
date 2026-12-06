# FlexLLama Configuration Guide

This guide covers all configuration options available in FlexLLama's `config.json` file.

## Basic Structure

Edit `config.json` to configure your runners and models:

```json
{
    "auto_start_runners": true,
    "api": {
        "host": "0.0.0.0",
        "port": 8080,
        "health_endpoint": "/health"
    },
    "runner1": {
        "type": "llama-server",
        "path": "/path/to/llama-server",
        "host": "127.0.0.1",
        "port": 8085,
        "inherit_env": true,
        "env": {}
    },
    "models": [
        {
            "runner": "runner1",
            "model": "/path/to/model.gguf",
            "model_alias": "my-model",
            "n_ctx": 4096,
            "n_gpu_layers": 99,
            "main_gpu": 0
        }
    ]
}
```

## Multi-GPU Setup

```json
{
    "runner_gpu0": {
        "path": "/path/to/llama-server",
        "port": 8085,
        "inherit_env": true,
        "env": {}
    },
    "runner_gpu1": {
        "path": "/path/to/llama-server", 
        "port": 8086,
        "inherit_env": true,
        "env": {}
    },
    "models": [
        {
            "runner": "runner_gpu0",
            "model": "/path/to/chat-model.gguf",
            "model_alias": "chat-model",
            "main_gpu": 0,
            "n_gpu_layers": 99
        },
        {
            "runner": "runner_gpu1",
            "model": "/path/to/embedding-model.gguf",
            "model_alias": "embedding-model",
            "embedding": true,
            "main_gpu": 1,
            "n_gpu_layers": 99
        }
    ]
}
```

## Auto-unload Configuration

FlexLLama supports automatic model unloading to free up RAM when models are idle. This is useful for managing memory usage when running multiple models.

```json
{
    "runner_memory_saver": {
        "path": "/path/to/llama-server",
        "port": 8085,
        "auto_unload_timeout_seconds": 300
    },
    "runner_always_on": {
        "path": "/path/to/llama-server",
        "port": 8086,
        "auto_unload_timeout_seconds": 0
    },
    "models": [
        {
            "runner": "runner_memory_saver",
            "model": "/path/to/large-model.gguf",
            "model_alias": "large-model"
        },
        {
            "runner": "runner_always_on",
            "model": "/path/to/small-model.gguf",
            "model_alias": "small-model"
        }
    ]
}
```

**Auto-unload Behavior:**
- `auto_unload_timeout_seconds: 0` - Disables auto-unload (default)
- `auto_unload_timeout_seconds: 300` - Unloads model after 5 minutes of inactivity
- Models are considered "active" while processing requests (including streaming)
- The timeout is measured from the last request completion
- A model that is still loading is never unloaded; the idle time starts once it has finished loading
- Auto-unload frees RAM by stopping the runner process entirely
- Models will be automatically reloaded when the next request arrives

## Environment Variables

FlexLLama supports setting environment variables for runners and individual models. This is useful for configuring GPU devices, library paths, or other runtime settings.

```json
{
    "runner_vulkan": {
        "type": "llama-server",
        "path": "/path/to/llama-server",
        "port": 8085,
        "inherit_env": true,
        "env": {
            "GGML_VULKAN_DEVICE": "1",
            "RUNNER_SPECIFIC_VAR": "value"
        }
    },
    "models": [
        {
            "runner": "runner_vulkan",
            "model": "/path/to/model.gguf",
            "model_alias": "my-model",
            "env": {
                "MODEL_SPECIFIC_VAR": "override"
            }
        }
    ]
}
```

## Timeout Configuration

FlexLLama supports configurable timeouts for long-running requests:

```json
{
    "request_timeout_seconds": 1800,
    "streaming_timeout_seconds": 0
}
```

- `request_timeout_seconds`: Timeout for non-streaming requests (default: 1800 = 30 minutes)
- `streaming_timeout_seconds`: Timeout for streaming requests (default: 3600 = 1 hour; set `0` to disable the timeout)

**Note:** The server keepalive timeout is set to 60 minutes by default to support long-running model inference.

## CORS Configuration

By default FlexLLama does **not** emit CORS headers, so browser-based clients
loaded from a different origin cannot call the API. This is the safe default:
allowing cross-origin access means any website a user visits can script
requests against their FlexLLama instance (which has no authentication).

To opt in, set `api.cors_allow_origins` to a list of origins:

```json
{
    "api": {
        "host": "0.0.0.0",
        "port": 8080,
        "cors_allow_origins": ["http://localhost:5173", "https://my-chat-ui.example"]
    }
}
```

- `[]` (default): CORS disabled. Recommended when FlexLLama is only called
  from same-origin pages or from non-browser clients.
- `["*"]`: Allow any origin (non-credentialed). Convenient for local dev;
  understand that any page in any browser on your network can then call
  the API.
- Explicit list: The request `Origin` header must match exactly; the server
  reflects it and sets `Vary: Origin`. Preferred for production.

`Access-Control-Allow-Credentials` is never set, so browser cookies are not
forwarded cross-origin regardless of this setting.

## GPU Metrics Configuration

FlexLLama can collect real-time GPU telemetry and display it in the dashboard.
The feature supports both NVIDIA and AMD tools when present:

- `nvidia-smi` for NVIDIA GPUs (Linux and Windows)
- `amd-smi` for AMD GPUs (Linux)

```json
{
    "metrics": {
        "gpu": {
            "enabled": true,
            "vendors": ["nvidia", "amd"],
            "poll_interval_seconds": 2,
            "history_points": 60,
            "command_timeout_seconds": 3,
            "rate_limit_requests_per_minute": 120
        }
    }
}
```

**GPU Metrics Options:**

- `enabled`: Enable or disable GPU metrics collection (default: `true`). When disabled, the dashboard shows "GPU metrics unavailable".
- `vendors`: Which collectors to try (default: `["nvidia", "amd"]`). Supported values: `"nvidia"`, `"amd"`.
- `poll_interval_seconds`: How often to poll vendor tools for new metrics (default: `2`).
- `history_points`: Number of historical data points to retain per metric for sparkline rendering (default: `60`).
- `command_timeout_seconds`: Subprocess timeout for telemetry commands in seconds (default: `3`).
- `rate_limit_requests_per_minute`: Per-IP rate limit for the `/v1/metrics/gpus` endpoint (default: `120`).

**Platform Support:**

| Platform | GPU Metrics Support |
|----------|-------------------|
| Linux with `nvidia-smi` and/or `amd-smi` | Fully supported |
| Windows with `nvidia-smi` | Supported (NVIDIA) |
| Windows without `nvidia-smi` | Unavailable (tool not found) |
| macOS | Unavailable (unsupported platform) |
| Docker without GPU visibility | Unavailable (no visible GPUs) |

**Requirements:**

- For NVIDIA metrics: `nvidia-smi` installed and available in `PATH`
- For AMD metrics: `amd-smi` installed and available in `PATH` (part of ROCm)
- GPU devices accessible to the FlexLLama process

**Important Notes:**

- GPU metrics collection never blocks server startup or request handling.
- If no supported vendor tool is installed or visible, the dashboard displays a clear "GPU metrics unavailable" message.
- Runner-to-GPU associations are based on model configuration (`main_gpu`, `tensor_split`) and are labeled as advisory.
- The `/v1/metrics/gpus` endpoint is rate-limited to prevent abuse.

## Throughput Metrics Configuration

FlexLLama records per-model token throughput (generation and prompt tokens/sec) from the `timings` and `usage` data llama-server returns, and shows it in the dashboard. It is event-driven (nothing is polled) and enabled by default.

```json
{
    "metrics": {
        "throughput": {
            "enabled": true,
            "history_points": 60,
            "rate_limit_requests_per_minute": 120
        }
    }
}
```

- `enabled`: Enable or disable throughput tracking (default: `true`).
- `history_points`: Number of recent completed-request samples kept per model (default: `60`).
- `rate_limit_requests_per_minute`: Per-IP rate limit for the `/v1/metrics/throughput` endpoint (default: `120`).

For models that use speculative decoding (MTP or a draft model), FlexLLama also records the share of drafted tokens that were accepted (`timings.draft_n` / `draft_n_accepted`). The dashboard shows it as a **Draft** chip on the model's throughput card and highlights it below 30%: most drafts are then thrown away, so a lower `--spec-draft-n-max` is usually faster. The `/v1/metrics/throughput` snapshot has it per model as `last_draft_acceptance`, `draft_acceptance_total` and `draft_tokens_total` (all `null` for models that don't draft).

## MCP Proxy Configuration (Experimental)

> **Experimental:** upstream `llama-server` does not currently serve an MCP endpoint. It only acts as an MCP *client* for its built-in web UI (`--mcp-servers-config`). The proxy is useful when the `mcp`-tagged model's runner is a server that does serve MCP at `upstream_path`; against a stock `llama-server` the upstream returns 404. FlexLLama logs a warning at startup when the proxy is enabled.

FlexLLama can expose a single Model Context Protocol (MCP) endpoint that forwards requests to one of your models. It is **off by default** — when the `mcp` block is absent or `enabled` is `false`, nothing changes.

To turn it on, add an `mcp` block and tag the model(s) it should use with `"mcp": true`:

```json
{
    "mcp": {
        "enabled": true
    },
    "models": [
        {
            "runner": "runner1",
            "model": "/path/to/model.gguf",
            "model_alias": "model1",
            "mcp": true
        }
    ]
}
```

**Options:**

- `enabled`: Turn the MCP endpoint on or off (default: `false`).
- `endpoint`: The path FlexLLama listens on (default: `/v1/mcp`).
- `upstream_path`: The path on the model's llama-server that requests are forwarded to (default: `/mcp`).
- `rate_limit_requests_per_minute`: Per-IP rate limit for the MCP endpoint (default: `120`).

Once enabled, send your MCP (JSON-RPC) requests to `POST http://localhost:8080/v1/mcp`. If you tag more than one model, include a `"model"` field in the request to pick one; otherwise the first `mcp`-tagged model is used.

> **Tip:** give the MCP model its own runner/port so an MCP request doesn't unload another model sharing that runner.
>
> **Note:** If the runner doesn't serve the MCP path, FlexLLama simply passes the upstream response back (it won't crash), and you can point `upstream_path` at wherever your server serves it.

## Configuration Options Reference

### Runner Options

- `path`: Path to llama-server binary
- `host`/`port`: Where to run this instance
- `inherit_env`: Whether to inherit parent environment variables (default: `true`)
- `env`: Dictionary of environment variables to set for all models on this runner
- `extra_args`: Additional arguments for llama-server (applied to all models using this runner)
- `auto_unload_timeout_seconds`: Automatically unload model after this many seconds of inactivity (0 disables, default: 0)

### Model Options

#### Core Settings

- `runner`: Which runner to use for this model
- `model`: Path to .gguf model file. For a model split into several files (`name-00001-of-00003.gguf`, ...) give the **first** part; llama-server loads the other parts from the same folder. The config check warns when `model` points at a later part or when a part is missing.
- `shards`: Extra GGUF files for the model, as a path or a list of paths (each passed as `--shard`). Use it when the other parts of a split model live in another folder, or to swap in a different per-layer embedding (PLE / engram) table, e.g. a higher-precision one (`--ple` is llama-server's alias for `--shard`).
- `model_alias`: Name to use in API calls
- `inherit_env`: Override runner's inherit_env setting for this model (optional)
- `env`: Dictionary of environment variables specific to this model (overrides runner env)

#### Model Types

- `embedding`: Set to `true` for embedding models
- `reranking`: Set to `true` for reranking models
- `mmproj`: Path to multimodal projection file (for vision models)
- `type`: Model type, `"text"` (default) or `"audio"`. Optional; when omitted the model is treated as text, so existing configs are unaffected.
- `audio_encoder`: Path to the audio multimodal projector gguf (passed to llama-server as `--mmproj`). Use for speech-input models like Voxtral, Ultravox, Qwen2-Audio, and Qwen3-ASR. If both `mmproj` and `audio_encoder` are set, `mmproj` wins and `audio_encoder` is ignored (llama-server rejects a duplicate `--mmproj`).
- `talker_model`: Path to a talker gguf (passed as `--talker-model`). For text-to-speech runners.
- `code2wav_model`: Path to a code2wav (talker code detokenizer) gguf (passed as `--code2wav-model`). For text-to-speech runners.
- `model_vocoder`: Path to a vocoder gguf (passed as `--model-vocoder`). For text-to-speech runners.

  > **Custom TTS runners only:** upstream `llama-server` does not accept these three flags (`--model-vocoder` was removed in August 2026), so a `llama-server` runner would refuse to start. Current `llama-server` builds do text-to-speech without them (see [Audio Endpoints](#audio-endpoints)). Use these options only with a custom TTS server as the runner, and give that runner a `type` other than `"llama-server"` (for example `"tts-server"`). The server must accept llama-server-style arguments (`--model`, `--host`, `--port`, ...), because FlexLLama passes the same core arguments to every runner.
- `mcp`: Set to `true` to tag a model as a target for the unified `/v1/mcp` endpoint. Pure metadata (it is never passed to llama-server); see [MCP Proxy Configuration](#mcp-proxy-configuration).

#### Performance & Memory

- `n_ctx`: Context window size (e.g., 4096, 8192, 32768), or `"auto"`: llama-server (`--fit`) then picks the largest context that fits in the VRAM that is free when the model loads. See [Automatic context size](#automatic-context-size-n_ctx-auto).
- `fit_target_mib`: VRAM (MiB) `--fit` leaves free on each GPU (passed as `--fit-target`; upstream default 1024). A number, or a list with one value per GPU.
- `fit_min_ctx`: Smallest context `--fit` may pick (passed as `--fit-ctx`; upstream default 4096). Only applies with `n_ctx: "auto"` (or unset).
- `n_batch`: Batch size for processing (e.g., 256, 512)
- `u_batch`: Physical batch size for prompt processing (e.g., 64, 128)
- `n_threads`: Number of CPU threads to use
- `n_parallel`: Number of parallel request slots (`--parallel`). When unset, current llama-server uses 4 slots sharing one KV cache, so a single request can use the whole `n_ctx`; `1` saves memory for models with sliding-window attention (see [Memory defaults](#memory-defaults-in-newer-llamacpp-builds)). A value above 1 splits `n_ctx` evenly between the slots (each request gets `n_ctx / n_parallel` tokens) unless you also add `"args": "--kv-unified"`
- `main_gpu`: Which GPU to use (0, 1, 2...)
- `n_gpu_layers`: How many layers to offload to GPU: a number (99 for all layers), `"auto"` (let llama-server fit layers to free VRAM; the upstream default) or `"all"`. `"auto"`/`"all"` need a llama.cpp build from late 2025 or newer.
- `tensor_split`: Array defining how to split model across GPUs (e.g., [1.0, 0.0])
- `offload_kqv`: Whether to offload key-value cache to GPU (`true`/`false`)
- `load_mode`: How llama-server loads the model file (passed as `--load-mode`): `"auto"` (upstream default: mmap unless a device doesn't support it), `"none"` (read without mmap), `"mmap"`, `"mmap+mlock"` (mmap and keep the model's CPU-resident tensors in RAM, no swapping; weights offloaded to the GPU are not locked, so this is cheap for fully offloaded models), `"mlock"` (read **without** mmap and keep it in RAM), or `"dio"` (DirectIO).
- `use_mlock`: **Deprecated** — use `load_mode` instead. llama-server removed `--mlock` in September 2026; `use_mlock: true` is converted to `load_mode: "mmap+mlock"`, which is what the old `--mlock` did (it locked the default mmapped model). If both are set, `load_mode` wins.

#### Optimization

- `flash_attn`: Flash attention mode - `"on"`, `"off"`, or `"auto"` (case-sensitive). Boolean values (`true`/`false`) are deprecated but still supported for backwards compatibility.
- `split_mode`: How to split the model across GPUs: `"none"`, `"layer"` (upstream default), `"row"`, or `"tensor"` (tensor parallelism, experimental, recent builds only). **`"row"` was removed from the CUDA backend in July 2026** and is not implemented by ROCm, Vulkan or Metal either; there the model fails to load with `does not support split buffers`. Use `"layer"` or `"tensor"`.
- `cache-type-k`: Key cache quantization type (e.g., "q8_0")
- `cache-type-v`: Value cache quantization type (e.g., "q8_0")

#### Chat & Templates

- `chat_template`: Either a built-in template name (e.g. `"chatml"`, `"gemma"`, `"llama3"`, `"mistral-v7"`) or inline Jinja template source. Current llama-server treats this value as Jinja source whenever Jinja is enabled, so for a built-in name FlexLLama automatically passes `--no-jinja` (and ignores `jinja: true`, with a warning).
- `jinja`: `true` passes `--jinja`, `false` passes `--no-jinja`. Jinja is on by default in llama.cpp builds from late 2025 onward, so you normally don't need to set it.

#### Advanced Options

- `rope-scaling`: RoPE scaling method (e.g., "linear")
- `rope-scale`: RoPE scaling factor (e.g., 2)
- `yarn-orig-ctx`: Original context size for YaRN scaling
- `pooling`: Pooling method for embeddings (e.g., "cls")
- `args`: Additional custom arguments to pass directly to llama-server for this specific model (string, e.g., "--custom-flag --param value"). These are applied after all other model parameters and before runner `extra_args`.

Unknown model options are ignored with a warning, so check the log for typos.

## llama.cpp Version Compatibility

llama-server refuses to start when it gets a flag it doesn't recognise, and llama.cpp regularly renames or removes flags. To handle this, FlexLLama runs `llama-server --help` once per runner binary (runners of type `"llama-server"` only) and:

- Emits `--load-mode` on builds that have it, and falls back to `--mlock` / `--no-mmap` / `--direct-io` on older builds.
- Rewrites removed flags in `args` / `extra_args` (`--mlock`, `--mmap`, `--no-mmap`, `-dio`, `--direct-io`) to the equivalent `--load-mode` on current builds (for example `--mlock` becomes `--load-mode mmap+mlock`, and `--no-mmap --mlock` becomes `--load-mode mlock`), and logs a deprecation warning.
- Only passes `--no-jinja` to builds that support it.
- Logs a warning that names any flag the binary doesn't recognise, so an incompatible option is easy to spot when a runner fails to start.

If the probe fails, FlexLLama assumes a current llama-server build.

When a runner exits while starting, FlexLLama logs its exit code and the last lines of its runner log, which is where llama-server explains the failure (unknown flag, out of memory, ...).

If llama-server exits with an error while loading a model, FlexLLama does not retry it for that request: the request fails right away with the reason from the runner log (for example `llama-server failed to load the model (exit code 1): ... cudaMalloc failed: out of memory`). The next request tries again. When the reason is running out of memory, FlexLLama first stops other runners whose model is loaded but idle (they usually share the GPU) and retries once; they reload on their next request.

### Memory defaults in newer llama.cpp builds

If a model that used to load now runs out of GPU memory, check these upstream default changes:

- **Parallel slots:** llama-server now runs 4 parallel slots by default (sharing one KV cache). For models with sliding-window attention (Gemma, gpt-oss, ...) this makes the sliding-window part of the KV cache roughly 4× larger. Set `"n_parallel": 1` to get the old single-slot behavior.
- **Automatic fitting (`--fit`):** on by default; it reduces unset `n_ctx` / `n_gpu_layers` to fit free VRAM. Explicit `n_ctx` / `n_gpu_layers` values, or `--fit off`, disable that. `n_ctx: "auto"` asks for it explicitly (see below).
- **`n_gpu_layers: -1`** now means `"auto"`: with `--fit` on it is fitted to free VRAM (possibly fewer layers), with `--fit off` it offloads all layers. Use `"all"` or a number such as `99` to always request full offload.

At the default log level, current builds no longer write load details such as `offloaded 29/29 layers to GPU` or per-device buffer sizes to the runner log. To check where a model's layers went, add `"args": "-lv 4"` to that model and look in `<runner_name>.log`.

## Automatic context size (`n_ctx: "auto"`)

Models with very long native contexts (hundreds of thousands of tokens or more) rarely fit their full context in VRAM, and finding the largest `n_ctx` that does takes trial and error. With `"n_ctx": "auto"`, FlexLLama leaves `--ctx-size` out and passes `--fit on`, so llama-server works it out at load time:

```json
{
    "runner": "gpu-runner",
    "model": "/path/to/model.gguf",
    "model_alias": "big-context-model",
    "n_ctx": "auto",
    "fit_target_mib": 512,
    "fit_min_ctx": 131072,
    "n_gpu_layers": 99
}
```

- A runner-wide `--fit off` in `extra_args` is ignored for this model (logged at INFO). `--fit off` in the model's own `args` is a config error.
- `--fit` accounts for what the model allocates, including the KV cache type and the draft context of speculative decoding (MTP). In our tests on a 24 GB GPU it reached about 93% of the hand-tuned maximum with `fit_target_mib: 512`.
- Set `n_gpu_layers` to a number. With `"auto"` (or unset), `--fit` may also move layers to the CPU when VRAM is short, which makes the model much slower.
- When the model has loaded, FlexLLama reads the context llama-server chose from `/props`, logs it, shows it on the runner card in the dashboard and reports it in `/v1/models` (see below).

**Free VRAM is measured when the model loads.** If another runner holds GPU memory at that moment, the model gets a smaller context. It keeps that context until it is loaded again, even after the other runner unloads. FlexLLama logs a warning when a model gets less context than it did on an earlier load; restart its runner from the dashboard once the GPU is free to get the full context. Use `fit_min_ctx` for the context you actually need: if even that does not fit, the load fails for lack of memory, and FlexLLama then stops idle runners and tries once more (see [llama.cpp Version Compatibility](#llamacpp-version-compatibility)).

### Context length in `/v1/models`

Each entry in `/v1/models` has a `context_length` field (the OpenRouter convention many clients read) with the tokens one request can use:

- for a loaded model, the per-slot context llama-server reports;
- otherwise, a numeric `n_ctx`, divided by `n_parallel` when that is above 1 and `--kv-unified` is not in `args`.

The field is left out while the value is unknown (`n_ctx: "auto"` or unset, model not loaded).

## Large-context MoE models (example: Qwen4-35B-A3B)

Measured on one RTX 3090 (24 GB) with llama.cpp b12993 and Qwen4-35B-A3B UD-IQ4_XS from Unsloth. Use the numbers as a guide; they depend on GPU, build and quantization.

**Split GGUF and the engram table.** The model comes as two files; the second holds an 11 GB per-layer embedding ("engram") table. Point `model` at `...-00001-of-00002.gguf`. llama-server reads tensors over 4 GiB lazily from the memory-mapped file (`--lazy-mode auto`, the default), so the table stays on disk and in the page cache instead of in VRAM, without any `-ot` overrides. Only the rows a prompt uses are read (about 3% for a 30k-token prompt), and once they are cached it is as fast as keeping the table in RAM. To use a different precision of the table, list its file in `shards`. Unsloth publishes the table separately in the repo's `engram/` folder at IQ4_NL (the one bundled with the 4-bit quants), Q5_1, Q8_0 and BF16; those files end in `.gguf_file` and can be passed as they are. A higher-precision table costs disk space and page cache, not VRAM, so the context size does not change.

**`load_mode` and lazy loading.** `"mmap+mlock"` works with the default lazy mode: lazily read tensors are not locked. Do not combine it with `--lazy-mode off`, which turns the 11 GB table into a locked CPU tensor and can get the process killed for lack of RAM.

**KV cache.** Approximate VRAM per context token at `u_batch` 512 (plus a compute buffer of about 3.9 KiB per token that also grows with context):

| `cache-type-k` / `-v` | KiB per token | Perplexity at 32k |
|---|---|---|
| f16 | 25 | 2.8068 |
| q8_0 | 13.3 | 2.8128 |
| q4_0 | 7.0 | 2.8195 |

q4_0 is a good default for long contexts: half the memory of q8_0, with a negligible quality loss.

**Multi-token prediction (MTP).** The model has an MTP head that drafts tokens for itself:

```json
"args": "--spec-type draft-mtp --spec-draft-n-max 2 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 64"
```

| | Max context (24 GB) | Prompt t/s | Gen t/s, short | Gen t/s @131k | Gen t/s @300k |
|---|---|---|---|---|---|
| no MTP | 440k | 2600–3600 | 118 | 56 | 35 |
| MTP, `--spec-draft-n-max 2` | 304k | −18–26% | 141 | 89 | 63 |

MTP speeds up generation more the longer the context gets, but its draft context costs VRAM (about 2.2 KiB per token, even with `--spec-draft-n-ubatch 64`) and it slows prompt processing. `--spec-draft-n-max 3` was slower than 2: the third drafted token was accepted only 7% of the time. Check the dashboard's **Draft** chip when tuning. Two model entries with the same file, one with MTP and one without (for the largest context), work well.

**Keep all layers on the GPU.** Moving expert layers to the CPU (`--n-cpu-moe 8`) cut prompt speed from 3600 to 950 t/s and generation from 95 to 34 t/s. A smaller KV cache type or a smaller context is a much better trade.

**Reasoning.** `reasoning_effort` (`xhigh`, `high`, `low`, `off`) is passed through to the chat template unchanged. Allow a generous `max_tokens`: in our coding benchmark at `high` effort, answers used up to about 51k tokens, and one in 21 kept re-checking its answer past 64k.

## Audio Endpoints

FlexLLama can proxy OpenAI-style audio requests to a model that handles audio:

- `POST /v1/audio/transcriptions` — speech-to-text (send an audio file, get text back).
- `POST /v1/audio/speech` — text-to-speech (send text, get audio back; needs a TTS model).

To enable them, configure an audio model with `"type": "audio"` and point `audio_encoder` at the model's audio projector file. Give it its own runner so it doesn't compete with your chat models:

```json
{
    "runner": "audio-runner",
    "type": "audio",
    "model": "/path/to/voxtral.gguf",
    "audio_encoder": "/path/to/voxtral-mmproj.gguf",
    "model_alias": "voxtral-audio",
    "n_ctx": 8192,
    "n_gpu_layers": 99
}
```

Speech-to-text works with upstream `llama-server`: any model whose multimodal projector includes an audio encoder (Voxtral, Ultravox, Qwen2-Audio, Qwen2.5/3-Omni, Qwen3-ASR, Gemma 4 E2B/E4B, ...). llama-server decodes **WAV, MP3 and FLAC** only, and `/v1/audio/transcriptions` supports only `response_format: "json"`.

Text-to-speech (`/v1/audio/speech`) is served by `llama-server` b12238 or newer (llama.cpp v1.0.0 and later) for the TTS models listed in llama.cpp's [docs/multimodal/tts.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md) (Qwen3-TTS, Pocket TTS, Kokoro, ...). Configure such a model with `model` and, where the model needs one, `mmproj`; set a default language or voice with `"args": "--tts-lang en"` / `"--tts-voice NAME"`. Upstream differences from the OpenAI API: `response_format` is `wav` (the default) or `pcm` only, `voice` must be one of the voices the model lists in `GET /props` (OpenAI names such as `alloy` are rejected), and audio is returned at the model's own sample rate. A model that cannot generate audio answers `501` ("this server does not support audio generation"). For other TTS servers, see the custom TTS runner options above.

### Usage Examples

All examples call FlexLLama on `http://localhost:8080`; it routes each request to the runner hosting your audio model. Replace the aliases with your own.

**Speech-to-text (file upload):** the `/v1/audio/transcriptions` endpoint follows the OpenAI standard — it takes a `multipart/form-data` file upload, not JSON:

```bash
curl -sS http://localhost:8080/v1/audio/transcriptions \
  -F model=voxtral-audio \
  -F file=@/path/to/audio.wav \
  -F temperature=0 \
  -F 'prompt=Transcribe the audio verbatim. Output only the transcript, no commentary.'
```

**Speech-to-text (JSON):** to send audio in a JSON body (like the speech endpoint), use `/v1/chat/completions` with a base64-encoded `input_audio` part:

```bash
AUDIO_B64=$(base64 -w0 /path/to/audio.wav)
curl -sS http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "voxtral-audio",
    "temperature": 0,
    "messages": [
      {"role": "system", "content": "Transcribe the audio verbatim. Output only the transcript, no commentary."},
      {"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "'"$AUDIO_B64"'", "format": "wav"}}
      ]}
    ]
  }'
```

**Text-to-speech:**

```bash
curl -sS http://localhost:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-tts", "input": "Hello from FlexLLama.", "response_format": "wav"}' \
  --output speech.wav
```

## Validating Configuration

To validate your `config.json` file, run:

```bash
python backend/config.py config.json
```

A successful validation will print a confirmation message. If there are errors, they will be displayed with details on how to fix them.
