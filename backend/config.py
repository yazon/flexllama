"""
Configuration parser for FlexLLama.

This module handles loading, parsing, and validating configuration files for the FlexLLama.
It ensures that all required fields are present and that values are of the correct type.
"""

import json
import os
import re
import shlex
import logging

# Get logger for this module
logger = logging.getLogger(__name__)

# Valid values for llama-server's --load-mode (added upstream 2026-07-23; it
# replaced --mlock/--mmap/--no-mmap/--direct-io, which were removed 2026-09-09).
LOAD_MODES = ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio")

# Built-in template names are short identifiers ("gemma", "mistral-v7", "chatml");
# anything else is treated as inline Jinja source.
_BUILTIN_TEMPLATE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Values llama-server's --fit treats as "off" (common_arg_utils::is_falsey).
_FIT_OFF_VALUES = frozenset({"off", "disabled", "false", "0"})
_FIT_FLAGS = ("--fit", "-fit")

# Split GGUF part names: "<prefix>-00001-of-00003.gguf" (llama_split_path).
_SPLIT_GGUF_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<count>\d{5})\.gguf$"
)


def split_args(args: str) -> list[str]:
    """Split a model "args" string like a shell would, falling back to whitespace."""
    try:
        return shlex.split(args)
    except ValueError:
        return args.split()


def strip_fit_off(args: list[str]) -> tuple[list[str], bool]:
    """Remove "--fit off" (in any spelling llama-server accepts) from args.

    Returns:
        The remaining args, and whether anything was removed.
    """
    kept: list[str] = []
    removed = False
    i = 0
    while i < len(args):
        token = args[i]
        if token in _FIT_FLAGS and i + 1 < len(args) and args[i + 1] in _FIT_OFF_VALUES:
            removed = True
            i += 2
            continue
        name, sep, value = token.partition("=")
        if sep and name in _FIT_FLAGS and value in _FIT_OFF_VALUES:
            removed = True
            i += 1
            continue
        kept.append(token)
        i += 1
    return kept, removed


def has_extra_shard_args(args: list[str]) -> bool:
    """Whether args pass extra GGUF files with --shard / --ple."""
    return any(token.partition("=")[0] in ("--shard", "--ple") for token in args)


def is_builtin_chat_template_name(value) -> bool:
    """Return True if a chat_template value is a built-in template name.

    llama-server treats --chat-template as inline Jinja source whenever Jinja is
    enabled (the default since late 2025), so a built-in name such as "gemma"
    only works together with --no-jinja.
    """
    return isinstance(value, str) and bool(_BUILTIN_TEMPLATE_NAME_RE.match(value))


# Model options FlexLLama understands; anything else triggers a typo warning.
KNOWN_MODEL_KEYS = {
    "runner",
    "model",
    "model_alias",
    "type",
    "mmproj",
    "audio_encoder",
    "talker_model",
    "code2wav_model",
    "model_vocoder",
    "n_ctx",
    "fit_target_mib",
    "fit_min_ctx",
    "shards",
    "n_batch",
    "u_batch",
    "n_threads",
    "n_parallel",
    "main_gpu",
    "n_gpu_layers",
    "tensor_split",
    "split_mode",
    "offload_kqv",
    "load_mode",
    "use_mlock",
    "flash_attn",
    "cache-type-k",
    "cache-type-v",
    "chat_template",
    "jinja",
    "embedding",
    "reranking",
    "pooling",
    "rope-scaling",
    "rope-scale",
    "yarn-orig-ctx",
    "mcp",
    "env",
    "inherit_env",
    "args",
}

# Model options that only a custom TTS runner understands; upstream
# llama-server has no such flags (its own TTS loads the model with --model,
# plus --mmproj where the model needs one).
TTS_MODEL_KEYS = ("talker_model", "code2wav_model", "model_vocoder")


class ConfigManager:
    """Manager for FlexLLama configuration."""

    def __init__(self, config_path: str):
        """Initialize the configuration manager.

        Args:
            config_path: Path to the configuration file.
        """
        self.config_path = config_path
        self.config = self._load_config()
        self._validate_config()

    def _load_config(self):
        """Load the configuration from the file.

        Returns:
            The loaded configuration.

        Raises:
            FileNotFoundError: If the configuration file does not exist.
            json.JSONDecodeError: If the configuration file is not valid JSON.
        """
        logger.info(f"Loading configuration from {self.config_path}")

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        try:
            with open(self.config_path, "r") as f:
                config = json.load(f)

            return config

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse configuration file: {e}")
            raise

    def _validate_config(self):
        """Validate the configuration.

        Raises:
            ValueError: If the configuration is invalid.
        """
        required_fields = ["models"]
        for field in required_fields:
            if field not in self.config:
                raise ValueError(f"Missing required field: {field}")

        # Validate models
        if (
            not isinstance(self.config["models"], list)
            or len(self.config["models"]) == 0
        ):
            raise ValueError("Configuration must contain at least one model")

        # Collect all runner names
        runner_names = set()
        for key, value in self.config.items():
            if key not in [
                "models",
                "host",
                "port",
                "api",
                "auto_start_runners",
                "retry_config",
                "metrics",
                "mcp",
                "request_timeout_seconds",
                "streaming_timeout_seconds",
            ] and isinstance(value, dict):
                runner_names.add(key)

        # Validate models and their runner references
        for i, model in enumerate(self.config["models"]):
            self._validate_model_config(model, i, runner_names)

        # Validate API configuration
        self._validate_api_config()

        # Validate retry configuration
        self._validate_retry_config()

        # Validate metrics configuration
        self._validate_metrics_config()

        # Validate MCP proxy configuration
        self._validate_mcp_config()

        # Validate auto_start_runners if present
        if "auto_start_runners" in self.config:
            if not isinstance(self.config["auto_start_runners"], bool):
                raise ValueError("auto_start_runners must be a boolean")

        # Validate runner configurations
        used_ports = set()
        for runner_name in runner_names:
            self._validate_runner_config(
                self.config[runner_name], runner_name, used_ports
            )

        # Upstream llama-server has no --talker-model/--code2wav-model/
        # --model-vocoder flags and refuses to start with them. Builds b12238+
        # (llama.cpp v1.0.0) serve /v1/audio/speech for TTS models loaded the
        # usual way, so these options are only for a custom TTS runner.
        for i, model in enumerate(self.config["models"]):
            tts_keys = [key for key in TTS_MODEL_KEYS if key in model]
            runner_type = self.config[model["runner"]].get("type")
            if tts_keys and runner_type == "llama-server":
                logger.warning(
                    f"Model {i}: {', '.join(tts_keys)} set on runner "
                    f"'{model['runner']}' of type 'llama-server'. Upstream "
                    "llama-server does not support these options. Current "
                    "builds serve /v1/audio/speech for TTS models set up with "
                    "'model' (and 'mmproj' where needed); otherwise use a "
                    "custom TTS server as this runner and give it a different "
                    "'type'."
                )

        logger.info("Configuration validation successful")

    def _validate_api_config(self):
        """Validate API configuration."""
        # Check if new API section exists
        if "api" in self.config:
            api_config = self.config["api"]
            if not isinstance(api_config, dict):
                raise ValueError("API configuration must be a dictionary")

            if "host" not in api_config:
                raise ValueError("API configuration missing required field: host")
            if not isinstance(api_config["host"], str):
                raise ValueError("API host must be a string")

            if "port" not in api_config:
                raise ValueError("API configuration missing required field: port")
            if not isinstance(api_config["port"], int):
                raise ValueError("API port must be an integer")
            if "health_endpoint" in api_config and not isinstance(
                api_config["health_endpoint"], str
            ):
                raise ValueError("API health_endpoint must be a string")
        else:
            raise ValueError("API configuration missing required field: api")

    def _validate_retry_config(self):
        """Validate retry configuration with sensible defaults."""
        if "retry_config" not in self.config:
            # Set default retry configuration
            self.config["retry_config"] = {
                "max_retries": 5,
                "base_delay_seconds": 2,
                "max_delay_seconds": 30,
                "retry_on_model_loading": True,
            }
            return

        retry_config = self.config["retry_config"]
        if not isinstance(retry_config, dict):
            raise ValueError("retry_config must be a dictionary")

        # Validate individual fields with defaults
        if "max_retries" not in retry_config:
            retry_config["max_retries"] = 5
        elif (
            not isinstance(retry_config["max_retries"], int)
            or retry_config["max_retries"] < 0
        ):
            raise ValueError("max_retries must be a non-negative integer")

        if "base_delay_seconds" not in retry_config:
            retry_config["base_delay_seconds"] = 2
        elif (
            not isinstance(retry_config["base_delay_seconds"], (int, float))
            or retry_config["base_delay_seconds"] < 0
        ):
            raise ValueError("base_delay_seconds must be a non-negative number")

        if "max_delay_seconds" not in retry_config:
            retry_config["max_delay_seconds"] = 30
        elif (
            not isinstance(retry_config["max_delay_seconds"], (int, float))
            or retry_config["max_delay_seconds"] < 0
        ):
            raise ValueError("max_delay_seconds must be a non-negative number")

        if "retry_on_model_loading" not in retry_config:
            retry_config["retry_on_model_loading"] = True
        elif not isinstance(retry_config["retry_on_model_loading"], bool):
            raise ValueError("retry_on_model_loading must be a boolean")

        # Validate logical constraints
        if retry_config["max_delay_seconds"] < retry_config["base_delay_seconds"]:
            raise ValueError(
                "max_delay_seconds must be greater than or equal to base_delay_seconds"
            )

    def _validate_metrics_config(self):
        """Validate metrics configuration with sensible defaults.

        Seeds and validates both the ``gpu`` sub-block (polled GPU telemetry)
        and the ``throughput`` sub-block (event-driven token throughput). Both
        are optional: when ``metrics`` or either sub-block is absent, safe
        defaults are injected so behavior is identical to before.
        """
        if "metrics" not in self.config:
            self.config["metrics"] = {
                "gpu": {
                    "enabled": True,
                    "vendors": ["nvidia", "amd"],
                    "poll_interval_seconds": 2,
                    "history_points": 60,
                    "command_timeout_seconds": 3,
                    "rate_limit_requests_per_minute": 120,
                },
                "throughput": {
                    "enabled": True,
                    "history_points": 60,
                    "rate_limit_requests_per_minute": 120,
                },
            }
            return

        metrics = self.config["metrics"]
        if not isinstance(metrics, dict):
            raise ValueError("metrics must be a dictionary")

        if "gpu" not in metrics:
            metrics["gpu"] = {
                "enabled": True,
                "vendors": ["nvidia", "amd"],
                "poll_interval_seconds": 2,
                "history_points": 60,
                "command_timeout_seconds": 3,
                "rate_limit_requests_per_minute": 120,
            }
        else:
            self._validate_gpu_metrics_config(metrics["gpu"])

        self._validate_throughput_metrics_config(metrics)

    def _validate_gpu_metrics_config(self, gpu):
        """Validate the metrics.gpu sub-block with sensible defaults.

        Args:
            gpu: The metrics.gpu configuration dictionary.

        Raises:
            ValueError: If the GPU metrics configuration is invalid.
        """
        if not isinstance(gpu, dict):
            raise ValueError("metrics.gpu must be a dictionary")

        if "enabled" not in gpu:
            gpu["enabled"] = True
        elif not isinstance(gpu["enabled"], bool):
            raise ValueError("metrics.gpu.enabled must be a boolean")

        if "vendors" not in gpu:
            gpu["vendors"] = ["nvidia", "amd"]
        elif not isinstance(gpu["vendors"], list):
            raise ValueError("metrics.gpu.vendors must be a list")
        else:
            valid_vendors = {"nvidia", "amd"}
            normalized_vendors = []
            for vendor in gpu["vendors"]:
                if not isinstance(vendor, str):
                    raise ValueError("metrics.gpu.vendors must contain only strings")
                v = vendor.strip().lower()
                if v not in valid_vendors:
                    raise ValueError("metrics.gpu.vendors supports only: nvidia, amd")
                if v not in normalized_vendors:
                    normalized_vendors.append(v)
            gpu["vendors"] = normalized_vendors

        if "poll_interval_seconds" not in gpu:
            gpu["poll_interval_seconds"] = 2
        elif (
            not isinstance(gpu["poll_interval_seconds"], int)
            or gpu["poll_interval_seconds"] < 1
        ):
            raise ValueError(
                "metrics.gpu.poll_interval_seconds must be a positive integer"
            )

        if "history_points" not in gpu:
            gpu["history_points"] = 60
        elif not isinstance(gpu["history_points"], int) or gpu["history_points"] < 1:
            raise ValueError("metrics.gpu.history_points must be a positive integer")

        if "command_timeout_seconds" not in gpu:
            gpu["command_timeout_seconds"] = 3
        elif (
            not isinstance(gpu["command_timeout_seconds"], int)
            or gpu["command_timeout_seconds"] < 1
        ):
            raise ValueError(
                "metrics.gpu.command_timeout_seconds must be a positive integer"
            )

        if "rate_limit_requests_per_minute" not in gpu:
            gpu["rate_limit_requests_per_minute"] = 120
        elif (
            not isinstance(gpu["rate_limit_requests_per_minute"], int)
            or gpu["rate_limit_requests_per_minute"] < 1
        ):
            raise ValueError(
                "metrics.gpu.rate_limit_requests_per_minute must be a positive integer"
            )

    def _validate_throughput_metrics_config(self, metrics):
        """Validate the optional metrics.throughput sub-block with defaults.

        The throughput sub-block is a sibling of metrics.gpu and is entirely
        optional. When absent, safe defaults are injected so token throughput
        tracking is enabled with backward-compatible behavior. When present,
        each field is validated; throughput tracking is event-driven and never
        polls, so there is no poll interval or command timeout to configure.

        Args:
            metrics: The metrics configuration dictionary.

        Raises:
            ValueError: If the throughput metrics configuration is invalid.
        """
        if "throughput" not in metrics:
            metrics["throughput"] = {
                "enabled": True,
                "history_points": 60,
                "rate_limit_requests_per_minute": 120,
            }
            return

        throughput = metrics["throughput"]
        if not isinstance(throughput, dict):
            raise ValueError("metrics.throughput must be a dictionary")

        if "enabled" not in throughput:
            throughput["enabled"] = True
        elif not isinstance(throughput["enabled"], bool):
            raise ValueError("metrics.throughput.enabled must be a boolean")

        if "history_points" not in throughput:
            throughput["history_points"] = 60
        elif (
            not isinstance(throughput["history_points"], int)
            or throughput["history_points"] < 1
        ):
            raise ValueError(
                "metrics.throughput.history_points must be a positive integer"
            )

        if "rate_limit_requests_per_minute" not in throughput:
            throughput["rate_limit_requests_per_minute"] = 120
        elif (
            not isinstance(throughput["rate_limit_requests_per_minute"], int)
            or throughput["rate_limit_requests_per_minute"] < 1
        ):
            raise ValueError(
                "metrics.throughput.rate_limit_requests_per_minute must be a positive integer"
            )

    def _validate_mcp_config(self) -> None:
        """Validate the optional MCP proxy configuration block.

        The block is entirely optional. When absent, no defaults are written to
        self.config (get_mcp_config supplies them), so configs without an "mcp"
        key behave exactly as before. When present, it must be a dictionary with
        an optional boolean "enabled" (default False), a string "endpoint"
        (default "/v1/mcp", the public FlexLLama path) and a string
        "upstream_path" (default "/mcp", the path on the target llama-server the
        JSON-RPC request is forwarded to).

        Raises:
            ValueError: If the MCP configuration is present but invalid.
        """
        if "mcp" not in self.config:
            return

        mcp = self.config["mcp"]
        if not isinstance(mcp, dict):
            raise ValueError("mcp must be a dictionary")

        if "enabled" not in mcp:
            mcp["enabled"] = False
        elif not isinstance(mcp["enabled"], bool):
            raise ValueError("mcp.enabled must be a boolean")
        elif mcp["enabled"]:
            logger.warning(
                "The MCP proxy is EXPERIMENTAL. Upstream llama-server does not serve "
                "an MCP endpoint (it is only an MCP client for its web UI), so "
                "mcp-tagged models must run a server that serves 'mcp.upstream_path'."
            )

        if "endpoint" not in mcp:
            mcp["endpoint"] = "/v1/mcp"
        elif not isinstance(mcp["endpoint"], str):
            raise ValueError("mcp.endpoint must be a string")

        if "upstream_path" not in mcp:
            mcp["upstream_path"] = "/mcp"
        elif not isinstance(mcp["upstream_path"], str):
            raise ValueError("mcp.upstream_path must be a string")

        ep = mcp["endpoint"].strip()
        if not ep or not ep.startswith("/"):
            raise ValueError("mcp.endpoint must be a non-empty path starting with '/'")
        mcp["endpoint"] = ep

        up = mcp["upstream_path"].strip()
        if not up or not up.startswith("/"):
            raise ValueError(
                "mcp.upstream_path must be a non-empty path starting with '/'"
            )
        mcp["upstream_path"] = up

        if "rate_limit_requests_per_minute" not in mcp:
            mcp["rate_limit_requests_per_minute"] = 120
        elif (
            not isinstance(mcp["rate_limit_requests_per_minute"], int)
            or mcp["rate_limit_requests_per_minute"] < 1
        ):
            raise ValueError(
                "mcp.rate_limit_requests_per_minute must be a positive integer"
            )

    def _validate_fit_options(
        self, model: dict, index: int, model_args: list[str]
    ) -> None:
        """Validate fit_target_mib / fit_min_ctx and their interplay with n_ctx.

        Args:
            model: The model configuration.
            index: The index of the model in the configuration.
            model_args: The model's "args" split into tokens.

        Raises:
            ValueError: If an option has the wrong type or contradicts n_ctx "auto".
        """
        if "fit_target_mib" in model:
            target = model["fit_target_mib"]
            values = target if isinstance(target, list) else [target]
            if not values or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values
            ):
                raise ValueError(
                    f"Model {index}: fit_target_mib must be a non-negative integer "
                    "(MiB to leave free on each GPU) or a list with one value per GPU"
                )

        if "fit_min_ctx" in model:
            min_ctx = model["fit_min_ctx"]
            if isinstance(min_ctx, bool) or not isinstance(min_ctx, int) or min_ctx < 1:
                raise ValueError(
                    f"Model {index}: fit_min_ctx must be a positive integer"
                )
            if isinstance(model.get("n_ctx"), int):
                logger.warning(
                    f"Model {index}: fit_min_ctx only applies when n_ctx is 'auto' "
                    f"(or unset); it has no effect with n_ctx {model['n_ctx']}"
                )

        if model.get("n_ctx") == "auto" and strip_fit_off(model_args)[1]:
            raise ValueError(
                f"Model {index}: n_ctx 'auto' relies on llama-server's --fit, "
                "but 'args' turns it off with --fit off"
            )

    def _validate_shards(self, model: dict, index: int, model_args: list[str]) -> None:
        """Validate the shards option and point out broken split GGUF setups.

        A split model must be loaded from its first part, and llama-server
        looks for the other parts next to it unless they are given with
        --shard. Missing parts only fail when the model is first requested, so
        they are reported here as warnings.

        Args:
            model: The model configuration.
            index: The index of the model in the configuration.
            model_args: The model's "args" split into tokens.

        Raises:
            ValueError: If shards is not a path or a list of paths.
        """
        if "shards" in model:
            shards = model["shards"]
            paths = [shards] if isinstance(shards, str) else shards
            if (
                not isinstance(paths, list)
                or not paths
                or not all(isinstance(p, str) and p for p in paths)
            ):
                raise ValueError(
                    f"Model {index}: shards must be a file path or a list of file paths"
                )
            for path in paths:
                if not os.path.exists(path):
                    logger.warning(f"Model {index}: shards file not found: {path}")

        match = _SPLIT_GGUF_RE.match(model["model"])
        if not match:
            return
        part, count = int(match["idx"]), match["count"]
        if part != 1:
            first = f"{match['prefix']}-00001-of-{count}.gguf"
            logger.warning(
                f"Model {index}: 'model' points at part {part} of a split GGUF; "
                f"llama-server must be given the first part: {first}"
            )
            return
        if (
            not os.path.exists(model["model"])
            or "shards" in model
            or has_extra_shard_args(model_args)
        ):
            return
        missing = [
            path
            for path in (
                f"{match['prefix']}-{i:05d}-of-{count}.gguf"
                for i in range(2, int(count) + 1)
            )
            if not os.path.exists(path)
        ]
        if missing:
            logger.warning(
                f"Model {index}: split GGUF part(s) not found: {', '.join(missing)}. "
                "llama-server loads the other parts from the first part's folder; "
                "finish the download, or list the parts in 'shards' if they live elsewhere."
            )

    def _validate_model_config(self, model, index: int, runner_names: set):
        """Validate a model configuration.

        Args:
            model: The model configuration to validate.
            index: The index of the model in the configuration.
            runner_names: Set of valid runner names.

        Raises:
            ValueError: If the model configuration is invalid.
        """
        # Check required fields
        required_fields = ["model", "runner"]
        for field in required_fields:
            if field not in model:
                raise ValueError(f"Model {index}: Missing required field: {field}")

        # Validate model path
        if not isinstance(model["model"], str):
            raise ValueError(f"Model {index}: Model path must be a string")

        # A missing file only fails when the model is first requested, so
        # point it out now (paths may be valid only inside a container).
        for field in ("model", "mmproj", "audio_encoder"):
            path = model.get(field)
            if isinstance(path, str) and not os.path.exists(path):
                logger.warning(f"Model {index}: {field} file not found: {path}")

        # Validate runner reference
        if not isinstance(model["runner"], str):
            raise ValueError(f"Model {index}: Runner reference must be a string")

        if model["runner"] not in runner_names:
            raise ValueError(
                f"Model {index}: Referenced runner '{model['runner']}' not found in configuration"
            )

        # Validate optional fields
        if "model_alias" in model and not isinstance(model["model_alias"], str):
            raise ValueError(f"Model {index}: Model alias must be a string")

        # Validate optional model type (absent == "text" == today's behavior)
        if "type" in model:
            if not isinstance(model["type"], str):
                raise ValueError(f"Model {index}: type must be a string")
            if model["type"] not in ("text", "audio"):
                raise ValueError(f"Model {index}: type must be 'text' or 'audio'")
            # Non-fatal advisory: speech-input audio models usually need an
            # audio encoder / multimodal projector. TTS-only models that only
            # set talker_model are still valid, so this is a warning, not an error.
            if model["type"] == "audio" and not any(
                key in model for key in ("audio_encoder", "mmproj")
            ):
                logger.warning(
                    f"Model {index}: type is 'audio' but no 'audio_encoder' or "
                    "'mmproj' is set; speech-input audio models usually require one."
                )

        unknown_keys = sorted(set(model) - KNOWN_MODEL_KEYS)
        if unknown_keys:
            logger.warning(
                f"Model {index}: unknown option(s) {', '.join(unknown_keys)} will be "
                "ignored. Check for typos, or pass llama-server flags via 'args'."
            )

        int_fields = [
            "n_batch",
            "u_batch",
            "n_threads",
            "n_parallel",
            "main_gpu",
            "yarn-orig-ctx",
        ]
        for field in int_fields:
            if field in model and not isinstance(model[field], int):
                raise ValueError(f"Model {index}: {field} must be an integer")

        # n_ctx: a token count, or "auto" (llama-server's --fit sizes it to
        # the VRAM that is free when the model loads)
        if "n_ctx" in model:
            n_ctx = model["n_ctx"]
            if isinstance(n_ctx, bool) or not (
                isinstance(n_ctx, int) or n_ctx == "auto"
            ):
                raise ValueError(f"Model {index}: n_ctx must be an integer or 'auto'")

        # n_gpu_layers: an integer, or "auto"/"all" (llama.cpp builds from
        # late 2025 onward; "auto" is the upstream default)
        if "n_gpu_layers" in model:
            ngl = model["n_gpu_layers"]
            if isinstance(ngl, bool) or not (
                isinstance(ngl, int) or ngl in ("auto", "all")
            ):
                raise ValueError(
                    f"Model {index}: n_gpu_layers must be an integer, 'auto' or 'all'"
                )

        str_fields = [
            "mmproj",
            "chat_template",
            "split_mode",
            "pooling",
            "rope-scaling",
            "cache-type-k",
            "cache-type-v",
            "args",
            "audio_encoder",
            "talker_model",
            "code2wav_model",
            "model_vocoder",
        ]
        for field in str_fields:
            if field in model and not isinstance(model[field], str):
                raise ValueError(f"Model {index}: {field} must be a string")

        model_args = split_args(model.get("args", ""))
        self._validate_fit_options(model, index, model_args)
        self._validate_shards(model, index, model_args)

        num_fields = ["rope-scale"]
        for field in num_fields:
            if field in model and (
                isinstance(model[field], bool)
                or not isinstance(model[field], (int, float))
            ):
                raise ValueError(f"Model {index}: {field} must be a number")

        bool_fields = [
            "offload_kqv",
            "use_mlock",
            "jinja",
            "embedding",
            "reranking",
            "mcp",
        ]
        for field in bool_fields:
            if field in model and not isinstance(model[field], bool):
                raise ValueError(f"Model {index}: {field} must be a boolean")

        # load_mode replaces use_mlock (llama-server removed --mlock/--mmap)
        if "load_mode" in model and model["load_mode"] not in LOAD_MODES:
            raise ValueError(
                f"Model {index}: load_mode must be one of {', '.join(LOAD_MODES)}"
            )
        if "use_mlock" in model:
            if "load_mode" in model:
                logger.warning(
                    f"Model {index}: both 'use_mlock' and 'load_mode' are set; "
                    "'use_mlock' is deprecated and will be ignored."
                )
            elif model["use_mlock"]:
                logger.warning(
                    f"Model {index}: 'use_mlock' is deprecated; it is converted to "
                    "'load_mode: \"mmap+mlock\"' (llama-server --load-mode mmap+mlock), "
                    "which matches the old --mlock behavior. Please switch to "
                    "'load_mode'."
                )
            else:
                logger.warning(
                    f"Model {index}: 'use_mlock' is deprecated and has no effect "
                    "when false; please remove it or use 'load_mode'."
                )

        # llama.cpp removed row split from the CUDA backend (2026-07-06, #24216);
        # only a few backends (e.g. SYCL) still implement it.
        if model.get("split_mode") == "row":
            logger.warning(
                f"Model {index}: split_mode 'row' is no longer supported by the "
                "CUDA/ROCm, Vulkan and Metal backends of current llama.cpp builds "
                "(the model fails with 'does not support split buffers'). Use "
                "'layer' (the default) or 'tensor' instead."
            )

        # Built-in template names only work with Jinja off (see runner)
        if model.get("jinja") is True and is_builtin_chat_template_name(
            model.get("chat_template")
        ):
            logger.warning(
                f"Model {index}: chat_template '{model['chat_template']}' is a "
                "built-in template name, which llama-server only understands with "
                "Jinja disabled; 'jinja: true' is ignored for this model. To use a "
                "Jinja template, set chat_template to the template source or pass "
                "'--chat-template-file' via 'args'."
            )

        # Validate and normalize flash_attn (supports both boolean and string values)
        if "flash_attn" in model:
            flash_attn_value = model["flash_attn"]
            if isinstance(flash_attn_value, bool):
                # Deprecated: boolean values for flash_attn
                logger.warning(
                    f"Model {index}: Using boolean values for 'flash_attn' is deprecated. "
                    f"Please use 'on', 'off', or 'auto' instead. "
                    f"Converting {flash_attn_value} to '{'on' if flash_attn_value else 'off'}'."
                )
                model["flash_attn"] = "on" if flash_attn_value else "off"
            elif isinstance(flash_attn_value, str):
                if flash_attn_value not in ["on", "off", "auto"]:
                    raise ValueError(
                        f"Model {index}: flash_attn must be 'on', 'off', or 'auto' (case-sensitive)"
                    )
            else:
                raise ValueError(
                    f"Model {index}: flash_attn must be a boolean or string ('on', 'off', 'auto')"
                )

        if "tensor_split" in model:
            if not isinstance(model["tensor_split"], list):
                raise ValueError(f"Model {index}: tensor_split must be a list")
            for value in model["tensor_split"]:
                if not isinstance(value, (int, float)):
                    raise ValueError(
                        f"Model {index}: tensor_split values must be numbers"
                    )

        # Validate env field
        if "env" in model:
            if not isinstance(model["env"], dict):
                raise ValueError(
                    f"Model {index}: env must be a dictionary of string to string"
                )
            for k, v in model["env"].items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise ValueError(
                        f"Model {index}: env keys and values must be strings"
                    )

        # Validate inherit_env field
        if "inherit_env" in model and not isinstance(model["inherit_env"], bool):
            raise ValueError(f"Model {index}: inherit_env must be a boolean")

    def _validate_runner_config(self, runner, runner_name: str, used_ports: set):
        """Validate the runner configuration.

        Args:
            runner: The runner configuration to validate.
            runner_name: The name of the runner.
            used_ports: Set of already used ports for conflict detection.

        Raises:
            ValueError: If the runner configuration is invalid.
        """
        # Check type
        if "type" not in runner:
            raise ValueError(f"Runner {runner_name}: Missing required field: type")

        if not isinstance(runner["type"], str):
            raise ValueError(f"Runner {runner_name}: Type must be a string")

        # Check path
        if "path" not in runner:
            # Default to type if path not specified
            runner["path"] = runner["type"]
        elif not isinstance(runner["path"], str):
            raise ValueError(f"Runner {runner_name}: Path must be a string")

        # Check host (optional, will default if not provided)
        if "host" in runner and not isinstance(runner["host"], str):
            raise ValueError(f"Runner {runner_name}: Host must be a string")

        # Check port (optional, will auto-assign if not provided)
        if "port" in runner:
            if not isinstance(runner["port"], int):
                raise ValueError(f"Runner {runner_name}: Port must be an integer")

            # Check for port conflicts
            port = runner["port"]
            if port in used_ports:
                raise ValueError(f"Runner {runner_name}: Port {port} already in use")
            used_ports.add(port)

        # Check extra_args
        if "extra_args" not in runner:
            runner["extra_args"] = []
        elif not isinstance(runner["extra_args"], list):
            raise ValueError(f"Runner {runner_name}: extra_args must be a list")
        else:
            for arg in runner["extra_args"]:
                if not isinstance(arg, str):
                    raise ValueError(
                        f"Runner {runner_name}: extra_args must contain only strings"
                    )

        # Check env
        if "env" in runner:
            if not isinstance(runner["env"], dict):
                raise ValueError(
                    f"Runner {runner_name}: env must be a dictionary of string to string"
                )
            for k, v in runner["env"].items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise ValueError(
                        f"Runner {runner_name}: env keys and values must be strings"
                    )

        # Check inherit_env
        if "inherit_env" in runner and not isinstance(runner["inherit_env"], bool):
            raise ValueError(f"Runner {runner_name}: inherit_env must be a boolean")

        # Check auto_unload_timeout_seconds
        if "auto_unload_timeout_seconds" not in runner:
            runner["auto_unload_timeout_seconds"] = 0
        elif not isinstance(runner["auto_unload_timeout_seconds"], int):
            raise ValueError(
                f"Runner {runner_name}: auto_unload_timeout_seconds must be an integer"
            )
        elif runner["auto_unload_timeout_seconds"] < 0:
            raise ValueError(
                f"Runner {runner_name}: auto_unload_timeout_seconds must be non-negative"
            )

    def get_config(self):
        """Get the full configuration.

        Returns:
            The full configuration.
        """
        return self.config

    def get_model_config(self, model_alias=None):
        """Get a model configuration by alias.

        Args:
            model_alias: The alias of the model to get. If None, returns the first model.

        Returns:
            The model configuration.

        Raises:
            ValueError: If the model alias is not found.
        """
        if model_alias is None:
            return self.config["models"][0]

        for model in self.config["models"]:
            if model.get("model_alias") == model_alias:
                return model

        raise ValueError(f"Model alias not found: {model_alias}")

    def get_runner_config(self, runner_name: str):
        """Get a runner configuration by name.

        Args:
            runner_name: The name of the runner.

        Returns:
            The runner configuration.

        Raises:
            ValueError: If the runner name is not found.
        """
        if runner_name not in self.config:
            raise ValueError(f"Runner not found: {runner_name}")

        return self.config[runner_name]

    def get_runner_for_model(self, model_alias=None):
        """Get the runner configuration for a model.

        Args:
            model_alias: The alias of the model. If None, uses the first model.

        Returns:
            Tuple of (runner_name, runner_config).

        Raises:
            ValueError: If the model alias or referenced runner is not found.
        """
        model = self.get_model_config(model_alias)
        runner_name = model["runner"]
        runner_config = self.get_runner_config(runner_name)
        return runner_name, runner_config

    def get_host(self):
        """Get the API server host.

        This is an alias for get_api_host().

        Returns:
            The API server host.
        """
        return self.get_api_host()

    def get_port(self):
        """Get the API server port.

        This is an alias for get_api_port().

        Returns:
            The API server port.
        """
        return self.get_api_port()

    def get_model_aliases(self):
        """Get all model aliases.

        Returns:
            A list of all model aliases.
        """
        return [
            model.get("model_alias", os.path.basename(model["model"]))
            for model in self.config["models"]
        ]

    def get_runner_names(self):
        """Get all runner names.

        Returns:
            A list of all runner names.
        """
        return [
            key
            for key in self.config.keys()
            if key
            not in [
                "models",
                "host",
                "port",
                "api",
                "auto_start_runners",
                "retry_config",
                "metrics",
                "mcp",
                "request_timeout_seconds",
                "streaming_timeout_seconds",
            ]
            and isinstance(self.config[key], dict)
        ]

    def get_model_runner_map(self):
        """Get a mapping of model aliases to runner names.

        Returns:
            A dictionary mapping model aliases to runner names.
        """
        model_runner_map = {}
        for model in self.config["models"]:
            alias = model.get("model_alias", os.path.basename(model["model"]))
            model_runner_map[alias] = model["runner"]
        return model_runner_map

    def get_auto_start_runners(self):
        """Get the auto-start runners setting.

        Returns:
            True if runners should be auto-started, False otherwise. Defaults to True.
        """
        return self.config.get("auto_start_runners", True)

    def get_api_host(self):
        """Get the API server host.

        Returns:
            The API server host.
        """
        if "api" in self.config:
            return self.config["api"]["host"]
        else:
            raise ValueError("API configuration missing required field: api")

    def get_api_port(self):
        """Get the port for the API server.

        Returns:
            The port for the API server.
        """
        if "api" in self.config:
            return self.config.get("api", {}).get("port")
        else:
            raise ValueError("API configuration missing required field: api")

    def get_health_endpoint(self):
        """Get the health endpoint for the API server.

        Returns:
            The health endpoint for the API server.
        """
        return self.config.get("api", {}).get("health_endpoint", "/health")

    def get_cors_allow_origins(self):
        """Get the list of CORS allowed origins for the API server.

        Returns:
            A list of allowed origins. The special value ["*"] allows any origin
            (non-credentialed). An empty list disables CORS headers entirely.
            Defaults to [] (CORS off): operators must opt in explicitly because
            enabling CORS broadens the attack surface to any website loaded in
            a user's browser. Prior releases emitted Access-Control-Allow-Origin
            only on OPTIONS preflight, so cross-origin requests never actually
            worked in practice and this default preserves that effective state.
        """
        api_config = self.config.get("api", {})
        origins = api_config.get("cors_allow_origins", [])
        if isinstance(origins, str):
            origins = [origins]
        if not isinstance(origins, list):
            raise ValueError(
                "api.cors_allow_origins must be a list of strings or a single string"
            )
        return [str(o) for o in origins]

    def get_runner_host(self, runner_name: str):
        """Get the host for a specific runner.

        Args:
            runner_name: The name of the runner.

        Returns:
            The host for the runner, or API host if not specified.

        Raises:
            ValueError: If the runner name is not found.
        """
        if runner_name not in self.config:
            raise ValueError(f"Runner not found: {runner_name}")

        runner_config = self.config[runner_name]
        return runner_config.get("host", self.get_api_host())

    def get_runner_port(self, runner_name: str):
        """Get the port for a specific runner.

        Args:
            runner_name: The name of the runner.

        Returns:
            The configured port for the runner.

        Raises:
            ValueError: If the runner name is not found or the port is not configured.
        """
        if runner_name not in self.config:
            raise ValueError(f"Runner not found: {runner_name}")

        runner_config = self.config[runner_name]
        if "port" in runner_config:
            return runner_config["port"]
        else:
            raise ValueError(f"Runner {runner_name}: Port not configured")

    def get_retry_config(self):
        """Get the retry configuration.

        Returns:
            The retry configuration dictionary.
        """
        return self.config.get(
            "retry_config",
            {
                "max_retries": 5,
                "base_delay_seconds": 2,
                "max_delay_seconds": 30,
                "retry_on_model_loading": True,
            },
        )

    def get_max_retries(self):
        """Get the maximum number of retries for model loading.

        Returns:
            The maximum number of retries.
        """
        return self.get_retry_config().get("max_retries", 5)

    def get_base_delay_seconds(self):
        """Get the base delay in seconds between retries.

        Returns:
            The base delay in seconds.
        """
        return self.get_retry_config().get("base_delay_seconds", 2)

    def get_max_delay_seconds(self):
        """Get the maximum delay in seconds between retries.

        Returns:
            The maximum delay in seconds.
        """
        return self.get_retry_config().get("max_delay_seconds", 30)

    def get_retry_on_model_loading(self):
        """Get whether to retry on model loading errors.

        Returns:
            True if retries should be performed on model loading errors, False otherwise.
        """
        return self.get_retry_config().get("retry_on_model_loading", True)

    def get_request_timeout_seconds(self):
        """Get the request timeout in seconds for forwarding requests to runners.

        Returns:
            The request timeout in seconds. Defaults to 1800 (30 minutes) for long-running requests.
        """
        return self.config.get("request_timeout_seconds", 1800)

    def get_streaming_timeout_seconds(self):
        """Get the streaming request timeout in seconds.

        Returns:
            The streaming timeout in seconds. Defaults to 3600 (1 hour) for very long streaming requests.
            Set to 0 or None to disable timeout for streaming requests.
        """
        return self.config.get("streaming_timeout_seconds", 3600)

    def get_gpu_metrics_config(self):
        """Get the GPU metrics configuration.

        Returns:
            The GPU metrics configuration dictionary with defaults applied.
        """
        return self.config.get("metrics", {}).get(
            "gpu",
            {
                "enabled": True,
                "vendors": ["nvidia", "amd"],
                "poll_interval_seconds": 2,
                "history_points": 60,
                "command_timeout_seconds": 3,
                "rate_limit_requests_per_minute": 120,
            },
        )

    def get_throughput_metrics_config(self) -> dict:
        """Get the token throughput metrics configuration with defaults applied.

        Returns a dictionary with the keys "enabled" (bool, default True),
        "history_points" (positive int, default 60, a count of recent
        completed-request samples retained per model per field) and
        "rate_limit_requests_per_minute" (positive int, default 120, the per-IP
        limit for the throughput metrics endpoint). When the metrics block or
        the throughput sub-block is absent, the safe defaults are returned so
        the feature is additive and backward compatible.

        Returns:
            The throughput metrics configuration dictionary with defaults applied.
        """
        return self.config.get("metrics", {}).get(
            "throughput",
            {
                "enabled": True,
                "history_points": 60,
                "rate_limit_requests_per_minute": 120,
            },
        )

    def get_mcp_config(self) -> dict:
        """Get the MCP proxy configuration with defaults applied.

        Returns a dictionary with the keys "enabled" (bool, default False),
        "endpoint" (str, default "/v1/mcp", the public FlexLLama path) and
        "upstream_path" (str, default "/mcp", the path forwarded to on the
        target llama-server). Any keys present in the config override the
        defaults; absent keys fall back to the safe defaults so that a config
        without an "mcp" block disables the feature entirely.

        Returns:
            The MCP proxy configuration dictionary with defaults applied.
        """
        defaults = {
            "enabled": False,
            "endpoint": "/v1/mcp",
            "upstream_path": "/mcp",
            "rate_limit_requests_per_minute": 120,
        }
        mcp = self.config.get("mcp", {})
        if not isinstance(mcp, dict):
            return defaults
        return {**defaults, **mcp}


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <config_path>")
        sys.exit(1)

    try:
        config_manager = ConfigManager(sys.argv[1])
        print("Configuration loaded successfully")
        print(f"Models: {config_manager.get_model_aliases()}")
        print(f"Runners: {config_manager.get_runner_names()}")
        print(f"Model-Runner Map: {config_manager.get_model_runner_map()}")
        print(f"Host: {config_manager.get_host()}")
        print(f"Port: {config_manager.get_port()}")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
