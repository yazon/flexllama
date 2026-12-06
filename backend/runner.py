"""
Runner manager for FlexLLama.

This module handles the lifecycle of llama.cpp server processes, including
starting, stopping, and monitoring processes based on configuration.
It supports multiple concurrent runners for different models.
"""

import os
import re
import subprocess
import time
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import socket
import aiohttp
import json
import psutil
import shlex

try:
    from .config import is_builtin_chat_template_name, split_args, strip_fit_off
except ImportError:  # executed as a script: python backend/runner.py
    from config import is_builtin_chat_template_name, split_args, strip_fit_off

# Get logger for this module
logger = logging.getLogger(__name__)

# Legacy loading flags that may still appear in user-supplied args/extra_args.
# llama-server removed them in favor of --load-mode (2026-09-09).
_LEGACY_LOAD_FLAGS = (
    "--mlock",
    "--mmap",
    "--no-mmap",
    "-dio",
    "--direct-io",
    "-ndio",
    "--no-direct-io",
)

# load_mode -> flags understood by llama-server builds without --load-mode.
# Those builds mmap by default, so "mlock" (no mmap) needs an explicit --no-mmap.
_LEGACY_LOAD_MODE_ARGS = {
    "auto": [],
    "mmap": [],
    "none": ["--no-mmap"],
    "mlock": ["--no-mmap", "--mlock"],
    "mmap+mlock": ["--mlock"],
    "dio": ["--direct-io"],
}


def legacy_flags_to_load_mode(flags: list[str]) -> str | None:
    """Return the --load-mode equivalent of legacy --mlock/--mmap/--direct-io flags.

    Mirrors how older llama-server combined them: mmap was on by default and
    --mlock locked the (mmapped) model in RAM, so a bare --mlock is
    "mmap+mlock". Returns None when the flags amount to the default mode.
    """
    mmap = None
    mlock = False
    dio = False
    for flag in flags:
        if flag == "--mlock":
            mlock = True
        elif flag == "--mmap":
            mmap = True
        elif flag == "--no-mmap":
            mmap = False
        elif flag in ("-dio", "--direct-io"):
            dio = True
        elif flag in ("-ndio", "--no-direct-io"):
            dio = False

    if dio:
        return "dio"
    if mlock:
        return "mlock" if mmap is False else "mmap+mlock"
    if mmap is False:
        return "none"
    if mmap is True:
        return "mmap"
    return None


# Matches option names in `llama-server --help` output and in a command line.
_FLAG_RE = re.compile(r"(?<![\w-])(--?[A-Za-z][A-Za-z0-9-]*)")

# Supported-flag sets per (executable, initial args), probed once per process.
_SUPPORTED_FLAGS_CACHE: dict[tuple, frozenset | None] = {}


def probe_supported_flags(
    executable: str, initial_args: list[str], env: dict[str, str], timeout: float = 30
) -> frozenset | None:
    """Return the set of flags a llama-server binary accepts, or None if unknown.

    Runs `<executable> [initial_args] --help` once and caches the result. Any
    failure (missing binary, timeout, output that does not look like
    llama-server help) yields None so callers can fall back to defaults.
    """
    key = (executable, tuple(initial_args))
    if key in _SUPPORTED_FLAGS_CACHE:
        return _SUPPORTED_FLAGS_CACHE[key]

    flags = None
    try:
        result = subprocess.run(
            [executable, *initial_args, "--help"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        found = set(_FLAG_RE.findall(f"{result.stdout}\n{result.stderr}"))
        if "--model" in found and "--port" in found:
            flags = frozenset(found)
        else:
            logger.warning(
                f"'{executable} --help' did not look like llama-server help; "
                "skipping flag compatibility checks"
            )
    except Exception as e:
        logger.warning(
            f"Could not probe supported flags of '{executable}': {e}; "
            "assuming a current llama-server build"
        )

    _SUPPORTED_FLAGS_CACHE[key] = flags
    return flags


# Timestamp and level prefix of current llama-server log lines, e.g.
# "0.34.837.105 E ". Older builds log without it.
_LOG_PREFIX_RE = re.compile(r"^\d+(?:\.\d+)+ ([A-Z]) +")

# Words that mark a line explaining why llama-server failed to start.
_ERROR_WORDS_RE = re.compile(r"error|failed|out of memory", re.IGNORECASE)

# Log text of a failed memory allocation (CUDA, Vulkan, Metal, host RAM).
# A lost Vulkan device counts too: it is how the Vulkan backend on NVIDIA
# failed while another model held most of the GPU memory.
_OUT_OF_MEMORY_RE = re.compile(
    r"out of memory|outofdevicememory|outofhostmemory|failed to allocate"
    r"|unable to allocate|memory allocation of size \d+ failed|errordevicelost",
    re.IGNORECASE,
)


def summarize_load_error(log_lines: list[str], returncode: int | None) -> str:
    """Describe why llama-server exited while loading, from its log output.

    Picks the first error-level line (current builds tag lines with " E "),
    or else the first line mentioning an error or failure, so the message
    names the cause (out of memory, missing file, rejected flag) rather than
    the generic "exiting due to model loading error" that follows it.
    """
    reason = None
    for line in log_lines:
        match = _LOG_PREFIX_RE.match(line)
        if match and match.group(1) == "E":
            reason = line[match.end() :]
            break
    if reason is None:
        for line in log_lines:
            if _ERROR_WORDS_RE.search(line):
                reason = _LOG_PREFIX_RE.sub("", line)
                break
    # Avoid the word "loading": clients retry 503s that say the model is loading
    summary = f"llama-server failed to load the model (exit code {returncode})"
    return f"{summary}: {reason.strip()}" if reason else summary


def is_out_of_memory_error(message: str | None) -> bool:
    """Return True if a load error looks like the GPU ran out of memory."""
    return bool(message) and bool(_OUT_OF_MEMORY_RE.search(message))


# Health Status Constants
class HealthStatus:
    """Constants for health check status values."""

    OK = "ok"
    LOADING = "loading"
    ERROR = "error"
    NOT_RUNNING = "not_running"
    NOT_LOADED = "not_loaded"


# Health Messages
class HealthMessages:
    """Constants for health check messages."""

    READY = "Ready"
    MODEL_LOADING = "Model is still loading"
    RUNNER_NOT_RUNNING = "Runner not running"
    MODEL_NOT_LOADED = "Model not loaded in runner"
    NO_RUNNER_AVAILABLE = "No runner available"
    HEALTH_CHECK_TIMEOUT = "Health check timeout"
    CONNECTION_ERROR = "Connection error"
    HEALTH_CHECK_FAILED = "Health check failed"


class RunnerProcess:
    """Class representing a single FlexLLama process."""

    def __init__(self, runner_name, runner_config, host, port, session_log_dir=None):
        """Initialize a runner process.

        Args:
            runner_name: Name of the runner.
            runner_config: Configuration for the runner.
            host: Host to bind to.
            port: Port to bind to.
            session_log_dir: Session-specific log directory (optional).
        """
        self.runner_name = runner_name
        self.runner_config = runner_config
        self.host = host
        self.port = port
        self.session_log_dir = session_log_dir or "logs"
        self.process = None
        self.output_file = None
        self.models = []  # List of models this runner is responsible for
        self.current_model = None  # Track which model is currently loaded
        self.is_starting = False
        self.start_time = None
        self.log_file: str | None = None

        # llama-server opens its port before loading the model. model_loaded
        # becomes True once /health reports ready; until then the runner is
        # loading and must not be auto-unloaded or evicted.
        self.model_loaded = False
        self._reset_context_info()

        # Why the last start of load_error_alias failed: llama-server exited
        # with an error before the model finished loading. Cleared on start.
        self.load_error: str | None = None
        self.load_error_alias: str | None = None
        self.load_error_ts: float | None = None

        # Flags accepted by this runner's binary (None = unknown, assume current
        # llama-server). Populated before each start by _probe_flags().
        self.supported_flags: frozenset | None = None

        # Auto-unload state tracking
        self.auto_unload_timeout_seconds = runner_config.get(
            "auto_unload_timeout_seconds", 0
        )
        self.active_requests = 0
        self.last_activity_ts = None
        self._request_lock = asyncio.Lock()

    def _kill_process_tree(self, pid: int):
        """Terminate a process and all of its children, using an OS-specific method."""
        if os.name == "nt":
            try:
                # On Windows, taskkill is more reliable for killing process trees.
                result = subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode != 0 and result.returncode != 128:
                    logger.warning(
                        f"taskkill for PID {pid} returned exit code {result.returncode}."
                        f"\n  stdout: {result.stdout.strip()}"
                        f"\n  stderr: {result.stderr.strip()}"
                    )
            except FileNotFoundError:
                logger.warning("`taskkill` command not found. Falling back to psutil.")
                self._kill_with_psutil(pid)
        else:
            self._kill_with_psutil(pid)

    def _kill_with_psutil(self, pid: int):
        """Terminate a process and all of its children using psutil."""
        try:
            parent = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return

        children = parent.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                continue

        _, alive = psutil.wait_procs(children, timeout=3)
        for child in alive:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass

        try:
            parent.terminate()
        except psutil.NoSuchProcess:
            return

        try:
            parent.wait(timeout=3)
        except psutil.TimeoutExpired:
            try:
                parent.kill()
            except psutil.NoSuchProcess:
                pass

    def add_model(self, model_config):
        """Add a model to this runner.

        Args:
            model_config: Configuration for the model.
        """
        self.models.append(model_config)

    def get_model_by_alias(self, model_alias):
        """Get a model configuration by alias.

        Args:
            model_alias: The alias of the model to get.

        Returns:
            The model configuration, or None if not found.
        """
        for model in self.models:
            if (
                model.get("model_alias", os.path.basename(model["model"]))
                == model_alias
            ):
                return model
        return None

    def is_model_loaded(self, model_alias):
        """Check if a specific model is currently loaded.

        Args:
            model_alias: The alias of the model to check.

        Returns:
            True if the model is currently loaded, False otherwise.
        """
        if self.current_model is None:
            return False

        current_alias = self.current_model.get(
            "model_alias", os.path.basename(self.current_model["model"])
        )
        return current_alias == model_alias

    async def start_with_model(self, model_alias):
        """Start the runner with a specific model, handling model switching.

        If the runner is already running with a different model, it will be
        stopped and restarted with the new model.

        Args:
            model_alias: The alias of the model to start with.

        Returns:
            True if the process was started or switched successfully, False otherwise.
        """
        # Find the model configuration
        model_config = self.get_model_by_alias(model_alias)
        if model_config is None:
            logger.error(f"Model {model_alias} not found in runner {self.runner_name}")
            return False

        # Check if this model is already loaded
        if await self.is_running() and self.is_model_loaded(model_alias):
            logger.info(
                f"Model {model_alias} is already loaded in runner {self.runner_name}"
            )
            return True

        # If a different model is loaded, stop the runner first
        if await self.is_running() and not self.is_model_loaded(model_alias):
            current_alias = (
                self.current_model.get(
                    "model_alias", os.path.basename(self.current_model["model"])
                )
                if self.current_model
                else "unknown"
            )
            logger.info(
                f"Switching runner {self.runner_name} from model {current_alias} to {model_alias}"
            )
            await self.stop()

        # Start with the specified model
        return await self._start_with_specific_model(model_config)

    async def start(self):
        """Start the runner process with the first available model.

        Returns:
            True if the process was started successfully, False otherwise.
        """
        if not self.models:
            logger.error(f"Runner {self.runner_name} has no models")
            return False

        # Use the first model if no specific model is requested
        return await self._start_with_specific_model(self.models[0])

    async def _start_with_specific_model(self, model_config):
        """Internal method to start the runner process with a specific model.

        Args:
            model_config: Configuration for the model to start with.

        Returns:
            True if the process was started successfully, False otherwise.
        """
        if self.process is not None and self.process.poll() is None:
            logger.info(f"Runner {self.runner_name} is already running")
            return True

        if self.is_starting:
            logger.info(f"Runner {self.runner_name} is already starting")
            while self.is_starting:
                await asyncio.sleep(0.5)
            return self.process is not None and self.process.poll() is None

        self.is_starting = True
        self.start_time = time.time()
        self.model_loaded = False
        self._reset_context_info()
        self.load_error = None
        self.load_error_alias = None
        self.load_error_ts = None

        try:
            # Learn which flags the binary accepts (cached; off the event loop)
            await self._probe_flags(model_config)

            # Build command and parse environment variables
            cmd, env_from_path = self._build_command_and_env(model_config)

            # Compose the environment for the subprocess
            env_for_child = self._compose_environment(model_config, env_from_path)

            # Log deprecation warning if inline env vars were found in path
            if env_from_path:
                logger.warning(
                    f"Runner {self.runner_name}: inline env assignments in 'path' are deprecated; "
                    f"please use runner.env/model.env. Parsed vars: {', '.join(sorted(env_from_path.keys()))}"
                )

            # Log applied environment variables (names only, not values for security)
            runner_env_vars = list(self.runner_config.get("env", {}).keys())
            model_env_vars = list(model_config.get("env", {}).keys())
            all_env_vars = runner_env_vars + model_env_vars + list(env_from_path.keys())
            if all_env_vars:
                logger.info(
                    f"Runner {self.runner_name}: applying env vars {', '.join(sorted(set(all_env_vars)))}"
                )

            # Use session log directory
            log_dir = self.session_log_dir
            os.makedirs(log_dir, exist_ok=True)

            # Create log file in session directory
            log_file = os.path.join(log_dir, f"{self.runner_name}.log")
            self.log_file = log_file

            model_alias = model_config.get(
                "model_alias", os.path.basename(model_config["model"])
            )
            logger.info(f"Starting runner {self.runner_name} with model {model_alias}")
            logger.info(f"Command: {' '.join(cmd)}")
            logger.info(f"Log file: {log_file}")

            # Open log file
            self.output_file = open(
                log_file, "a"
            )  # Use append mode to preserve logs across restarts

            # Add a separator in the log file for model switches
            self.output_file.write(
                f"\n=== Starting with model {model_alias} at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
            )
            self.output_file.flush()

            # Start process
            try:
                popen_kwargs = {
                    "stdout": self.output_file,
                    "stderr": self.output_file,
                    "text": True,
                    "bufsize": 1,
                    "env": env_for_child,
                }
                if os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                elif os.name == "nt":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

                self.process = subprocess.Popen(cmd, **popen_kwargs)
                # Local handle: the auto-unload watchdog may reset self.process
                # when it notices the exit before this loop does.
                proc = self.process
            except Exception as e:
                logger.error(
                    f"Failed to create subprocess for runner {self.runner_name}: {e}"
                )
                self.process = None
                self.output_file.close()
                self.output_file = None
                self.current_model = None
                self.is_starting = False
                return False

            # Wait for server to start
            await asyncio.sleep(2)  # Initial wait

            # Check if process is still running
            if proc.poll() is not None:
                self._handle_exit_during_start(proc, log_file, model_alias)
                return False

            # Wait for server to be ready
            max_retries = 30
            retry_interval = 1
            for _ in range(max_retries):
                if await self._is_server_ready():
                    logger.info(
                        f"Runner {self.runner_name} started successfully with model {model_alias}"
                    )
                    self.current_model = model_config
                    self.last_activity_ts = time.time()
                    self.active_requests = 0
                    self.is_starting = False
                    return True

                # Check if process is still running
                if proc.poll() is not None:
                    self._handle_exit_during_start(proc, log_file, model_alias)
                    return False

                await asyncio.sleep(retry_interval)

            # Server did not start in time
            logger.error(f"Runner {self.runner_name} did not start in time")
            await self.stop()
            self.is_starting = False
            return False

        except Exception as e:
            logger.error(f"Failed to start runner {self.runner_name}: {e}")
            if self.process is not None:
                await self.stop()
            self.is_starting = False
            return False

    def _handle_exit_during_start(
        self, proc: subprocess.Popen, log_file: str, model_alias: str
    ) -> None:
        """Report a runner that exited while starting and reset its state.

        Logs the exit code and the tail of the runner's log (where llama-server
        prints why it failed, e.g. an unknown flag or out of memory) so the
        cause is visible in FlexLLama's own log, and records the failure in
        load_error so callers can stop retrying.
        """
        logger.error(
            f"Runner {self.runner_name} exited during startup with code: {proc.returncode}"
        )
        lines = self._read_start_log(log_file)
        tail = lines[-15:]
        if tail:
            logger.error(
                f"Last lines of {log_file}:\n"
                + "\n".join(f"    {line}" for line in tail)
            )
        self._record_exit(proc.returncode, model_alias, lines)
        if self.process is proc:
            self.process = None
        if self.output_file is not None:
            try:
                self.output_file.close()
            except Exception:
                pass
            self.output_file = None
        self.current_model = None
        self.is_starting = False

    def _record_exit(
        self,
        returncode: int | None,
        model_alias: str,
        log_lines: list[str] | None = None,
    ) -> None:
        """Remember why the process exited if it failed before the model loaded.

        Only positive exit codes count: llama-server exits with 0 when stopped
        by a signal, and negative codes mean it was killed (both by FlexLLama).
        log_lines defaults to the runner's log since its latest start.
        """
        if self.model_loaded or returncode is None or returncode <= 0:
            return
        if log_lines is None:
            log_lines = self._read_start_log(self.log_file)
        self.load_error = summarize_load_error(log_lines, returncode)
        self.load_error_alias = model_alias
        self.load_error_ts = time.time()

    @staticmethod
    def _read_start_log(log_file: str | None) -> list[str]:
        """Return the non-empty lines the runner logged since its latest start marker."""
        if not log_file:
            return []
        try:
            with open(log_file, "r", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            return []
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].startswith("=== Starting with model"):
                lines = lines[i + 1 :]
                break
        return [line for line in lines if line.strip()]

    async def stop(self):
        """Stop the runner process.

        Returns:
            True if the process was stopped successfully, False otherwise.
        """
        if self.process is None:
            logger.info(f"Runner {self.runner_name} is not running")
            return True

        try:
            current_alias = (
                self.current_model.get(
                    "model_alias", os.path.basename(self.current_model["model"])
                )
                if self.current_model
                else "unknown"
            )
            logger.info(
                f"Stopping runner {self.runner_name} (current model: {current_alias})"
            )

            pid = self.process.pid
            loop = asyncio.get_event_loop()

            # Run synchronous process killing in a thread to avoid blocking
            await loop.run_in_executor(None, self._kill_process_tree, pid)

            # Poll to update the return code
            if self.process:
                self.process.poll()

            # Get exit code before nullifying process
            exit_code = (
                self.process.returncode if self.process is not None else "unknown"
            )
            logger.info(
                f"Runner {self.runner_name} stopped with exit code: {exit_code}"
            )

            # Close log file
            if self.output_file is not None:
                try:
                    self.output_file.close()
                except Exception:
                    pass
                self.output_file = None

            self.process = None
            self.current_model = None  # Reset current model
            self.model_loaded = False
            self._reset_context_info()

            # Reset auto-unload state
            self.last_activity_ts = None
            self.active_requests = 0

            # Wait to offload GPU memory
            await asyncio.sleep(0.5)

            return True

        except Exception as e:
            logger.error(f"Failed to stop runner {self.runner_name}: {e}")
            # Ensure cleanup even if there was an error
            if self.output_file is not None:
                try:
                    self.output_file.close()
                except Exception:
                    pass
                self.output_file = None
            self.process = None
            self.current_model = None
            self.model_loaded = False
            self._reset_context_info()
            # Reset auto-unload state
            self.last_activity_ts = None
            self.active_requests = 0
            return False

    async def is_running(self):
        """Check if the runner process is running.

        Returns:
            True if the process is running, False otherwise.
        """
        if self.process is None:
            return False

        # Check if process is still running
        if self.process.poll() is not None:
            current_alias = (
                self.current_model.get(
                    "model_alias", os.path.basename(self.current_model["model"])
                )
                if self.current_model
                else "unknown"
            )
            logger.warning(
                f"Runner {self.runner_name} has exited with code: {self.process.returncode} (was running model: {current_alias})"
            )
            # An exit before the model loaded is a load failure (e.g. out of
            # memory); exits during start() are recorded by the start loop.
            if self.current_model is not None:
                self._record_exit(self.process.returncode, current_alias)
            self.process = None
            self.current_model = None  # Reset current model
            self.model_loaded = False
            self._reset_context_info()

            # Close log file
            if self.output_file is not None:
                self.output_file.close()
                self.output_file = None

            return False

        return True

    async def health_status(self) -> int | None:
        """Return the HTTP status of the server's /health, or None if unreachable."""
        url = f"http://{self.host}:{self.port}/health"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url, timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    return response.status
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None

    async def refresh_model_loaded(self) -> bool:
        """Ask the server whether the model has finished loading; return model_loaded.

        llama-server answers /health with 503 while loading. Any other answer
        counts as loaded, so servers without a /health endpoint (404) are not
        treated as loading forever.
        """
        if not self.model_loaded and await self.is_running():
            status = await self.health_status()
            if status is not None and status != 503:
                self.mark_model_loaded()
        return self.model_loaded

    def mark_model_loaded(self) -> None:
        """Record that the model finished loading; idle time starts counting now."""
        if not self.model_loaded and self.process is not None:
            self.model_loaded = True
            self.last_activity_ts = time.time()

    def _reset_context_info(self) -> None:
        """Forget the context size read from the server; it is re-read after the next load."""
        # Per-slot context size and slot count reported by llama-server's /props
        # for the loaded model (None = unknown or not loaded yet).
        self.effective_n_ctx: int | None = None
        self.n_slots: int | None = None
        self.context_info_checked = False

    async def fetch_context_info(self) -> tuple[int | None, int | None]:
        """Read the loaded model's per-slot context size and slot count from /props.

        Stores them as effective_n_ctx / n_slots. Both stay None when the
        server has no /props (e.g. a custom runner) or omits the fields.

        Returns:
            A tuple of (effective_n_ctx, n_slots).
        """
        url = f"http://{self.host}:{self.port}/props"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    url, timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    if response.status != 200:
                        return None, None
                    props = await response.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            return None, None
        if not isinstance(props, dict):
            return None, None

        def positive_int(value: object) -> int | None:
            """Return value when it is a positive integer, else None."""
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
            return None

        settings = props.get("default_generation_settings")
        if isinstance(settings, dict):
            self.effective_n_ctx = positive_int(settings.get("n_ctx"))
        self.n_slots = positive_int(props.get("total_slots"))
        return self.effective_n_ctx, self.n_slots

    def _parse_runner_path_with_env(
        self, raw_path: str
    ) -> tuple[str, list[str], dict[str, str]]:
        """Parse runner 'path' that may contain leading environment assignments or an 'env' wrapper.

        Args:
            raw_path: The raw path string from runner configuration.

        Returns:
            A tuple of (executable_path, additional_args, env_from_path).
        """
        try:
            tokens = shlex.split(raw_path)
        except ValueError as e:
            logger.warning(
                f"Runner {self.runner_name}: Failed to parse path '{raw_path}': {e}. "
                "Using simple split as fallback."
            )
            tokens = raw_path.split()

        env_from_path: dict[str, str] = {}
        if not tokens:
            return raw_path, [], env_from_path

        index = 0
        # Handle 'env' command prefix
        if tokens[0] == "env":
            index = 1

        # Collect NAME=VALUE assignments
        while (
            index < len(tokens)
            and "=" in tokens[index]
            and not tokens[index].startswith("--")
        ):
            try:
                name, value = tokens[index].split("=", 1)
                env_from_path[name] = value
                index += 1
            except ValueError:
                # Malformed assignment, stop parsing env vars
                break

        if index >= len(tokens):
            # No executable token found; treat the entire string as a path
            return raw_path, [], env_from_path

        executable = tokens[index]
        index += 1
        initial_args = tokens[index:] if index < len(tokens) else []
        return executable, initial_args, env_from_path

    async def _probe_flags(self, model_config: dict) -> None:
        """Populate self.supported_flags for llama-server runners.

        Only runners of type "llama-server" are probed; other runner types
        (e.g. a custom TTS server) keep supported_flags = None, which disables
        compatibility translation and unknown-flag warnings.
        """
        if self.runner_config.get("type") != "llama-server":
            self.supported_flags = None
            return

        executable, initial_args, env_from_path = self._parse_runner_path_with_env(
            self.runner_config["path"]
        )
        env = self._compose_environment(model_config, env_from_path)
        loop = asyncio.get_event_loop()
        self.supported_flags = await loop.run_in_executor(
            None, probe_supported_flags, executable, initial_args, env
        )

    def _supports(self, flag: str, default: bool = True) -> bool:
        """Whether the runner binary accepts `flag` (`default` when unknown)."""
        if self.supported_flags is None:
            return default
        return flag in self.supported_flags

    def _context_args(self, model_config: dict) -> list[str]:
        """Translate n_ctx / fit_target_mib / fit_min_ctx into llama-server args.

        A numeric n_ctx becomes --ctx-size. n_ctx "auto" leaves --ctx-size out
        and turns on --fit, so llama-server picks the largest context that
        fits in the VRAM that is free at load time.
        """
        args: list[str] = []
        n_ctx = model_config.get("n_ctx")
        if n_ctx == "auto":
            if self._supports("--fit"):
                args.extend(["--fit", "on"])
            else:
                logger.warning(
                    f"Runner {self.runner_name}: this llama-server build has no --fit; "
                    "n_ctx 'auto' falls back to the build's default context size"
                )
        elif n_ctx is not None:
            args.extend(["--ctx-size", str(n_ctx)])

        if "fit_target_mib" in model_config:
            target = model_config["fit_target_mib"]
            values = target if isinstance(target, list) else [target]
            args.extend(["--fit-target", ",".join(str(v) for v in values)])
        if "fit_min_ctx" in model_config:
            args.extend(["--fit-ctx", str(model_config["fit_min_ctx"])])
        return args

    def _load_mode_args(self, model_config: dict) -> list[str]:
        """Translate load_mode / deprecated use_mlock into llama-server args.

        Emits `--load-mode MODE` for current builds and falls back to the
        legacy --mlock/--no-mmap/--direct-io flags for builds that predate
        --load-mode.
        """
        mode = model_config.get("load_mode")
        if mode is None and model_config.get("use_mlock", False):
            # use_mlock used to emit --mlock on top of llama.cpp's default mmap
            mode = "mmap+mlock"
        if mode is None:
            return []

        if self._supports("--load-mode"):
            return ["--load-mode", mode]

        legacy = _LEGACY_LOAD_MODE_ARGS.get(mode, [])
        logger.info(
            f"Runner {self.runner_name}: binary has no --load-mode; "
            f"using legacy flags {legacy or '(default)'} for load_mode '{mode}'"
        )
        return legacy

    def _translate_legacy_load_flags(
        self, args: list[str], load_mode_set: bool = False
    ) -> list[str]:
        """Rewrite removed --mlock/--mmap/--direct-io flags in user args.

        llama-server removed these flags in favor of --load-mode, and rejects
        unknown flags at startup. When the binary supports --load-mode, the
        legacy flags are replaced by a single equivalent `--load-mode MODE`
        (see legacy_flags_to_load_mode), or dropped when load_mode_set says the
        config already produced a --load-mode. Older binaries get args
        unchanged.
        """
        if not self._supports("--load-mode"):
            return args

        legacy_found = [a for a in args if a in _LEGACY_LOAD_FLAGS]
        if not legacy_found:
            return args

        kept = [a for a in args if a not in _LEGACY_LOAD_FLAGS]
        mode = legacy_flags_to_load_mode(legacy_found)
        if load_mode_set:
            replacement = "nothing (load_mode is already set in the config)"
        elif mode is not None:
            kept.extend(["--load-mode", mode])
            replacement = f"--load-mode {mode}"
        else:
            replacement = "the default load mode"
        logger.warning(
            f"Runner {self.runner_name}: deprecated llama-server flag(s) "
            f"{', '.join(legacy_found)} in args were replaced by {replacement}; "
            "please use the load_mode model option instead"
        )
        return kept

    def _warn_unsupported_flags(self, cmd: list[str]) -> None:
        """Log flags in cmd that the probed binary does not recognise."""
        if self.supported_flags is None:
            return
        unknown = []
        for token in cmd[1:]:
            # llama.cpp accepts --flag=value and converts "_" to "-" in names
            name = token.split("=", 1)[0].replace("_", "-")
            if not _FLAG_RE.fullmatch(name) or name in self.supported_flags:
                continue
            if name not in unknown:
                unknown.append(name)
        if unknown:
            logger.warning(
                f"Runner {self.runner_name}: '{cmd[0]}' does not recognise "
                f"{', '.join(unknown)}; llama-server will most likely refuse to start. "
                "Check your model/runner configuration against your llama.cpp version."
            )

    def _compose_environment(
        self, model_config: dict, env_from_path: dict[str, str]
    ) -> dict[str, str]:
        """Build the environment for the subprocess, honoring inherit_env and overrides.

        Precedence (last wins):
          1) base env (os.environ) if inherit_env is true, else {}
          2) runner_config["env"]
          3) model_config["env"]
          4) env_from_path (parsed from runner.path; kept for backward-compat)

        Args:
            model_config: The model configuration.
            env_from_path: Environment variables parsed from runner path.

        Returns:
            The composed environment dictionary.
        """
        # Resolve inherit_env with model override
        inherit = self.runner_config.get("inherit_env", True)
        if "inherit_env" in model_config:
            try:
                inherit = bool(model_config["inherit_env"])
            except Exception:
                inherit = True

        base_env = os.environ.copy() if inherit else {}
        merged: dict[str, str] = dict(base_env)

        # Apply environment variables in precedence order
        for mapping in (
            self.runner_config.get("env", {}),
            model_config.get("env", {}),
            env_from_path,
        ):
            if not isinstance(mapping, dict):
                continue
            for key, value in mapping.items():
                merged[str(key)] = str(value)

        return merged

    def _build_command_and_env(
        self, model_config: dict
    ) -> tuple[list[str], dict[str, str]]:
        """Build the command to start the runner process and collect any env from runner.path.

        Args:
            model_config: Configuration for the model.

        Returns:
            A tuple of (command_list, env_from_path).
        """
        # Parse runner path for environment variables and executable
        executable, initial_args, env_from_path = self._parse_runner_path_with_env(
            self.runner_config["path"]
        )

        # Start with executable and any initial args from path
        cmd: list[str] = [executable]
        if initial_args:
            cmd.extend(initial_args)

        logger.debug(
            f"Command building for {self.runner_name}: Starting with {len(cmd)} items"
        )

        # Add model path
        cmd.extend(["--model", model_config["model"]])
        logger.debug(f"Command building: After model, {len(cmd)} items: {cmd[-2:]}")

        # Add host and port
        cmd.extend(["--host", self.host, "--port", str(self.port)])
        logger.debug(f"Command building: After host/port, {len(cmd)} items: {cmd[-4:]}")

        # Add model parameters
        if "mmproj" in model_config:
            cmd.extend(["--mmproj", model_config["mmproj"]])
            logger.debug(
                f"Command building: After mmproj, {len(cmd)} items: {cmd[-2:]}"
            )

        # Extra GGUF files (other parts of a split model, or a replacement
        # per-layer embedding table); llama-server accepts --shard repeatedly.
        shards = model_config.get("shards")
        if shards:
            for path in [shards] if isinstance(shards, str) else shards:
                cmd.extend(["--shard", path])

        # Audio encoder is an alias for the audio-capable multimodal projector,
        # which llama-server loads via --mmproj. Only emit it when an explicit
        # mmproj is not already set, since llama-server rejects a duplicate flag.
        if "audio_encoder" in model_config and "mmproj" not in model_config:
            cmd.extend(["--mmproj", model_config["audio_encoder"]])
            logger.debug(
                f"Command building: After audio_encoder (--mmproj), {len(cmd)} items: {cmd[-2:]}"
            )

        # Optional TTS talker flags (enable the upstream /v1/audio/speech endpoint
        # declaratively). Each is config-gated and only emitted when present.
        if "talker_model" in model_config:
            cmd.extend(["--talker-model", model_config["talker_model"]])
            logger.debug(
                f"Command building: After talker_model, {len(cmd)} items: {cmd[-2:]}"
            )

        if "code2wav_model" in model_config:
            cmd.extend(["--code2wav-model", model_config["code2wav_model"]])
            logger.debug(
                f"Command building: After code2wav_model, {len(cmd)} items: {cmd[-2:]}"
            )

        if "model_vocoder" in model_config:
            cmd.extend(["--model-vocoder", model_config["model_vocoder"]])
            logger.debug(
                f"Command building: After model_vocoder, {len(cmd)} items: {cmd[-2:]}"
            )

        if "model_alias" in model_config:
            cmd.extend(["--alias", model_config["model_alias"]])
            logger.debug(f"Command building: After alias, {len(cmd)} items: {cmd[-2:]}")

        cmd.extend(self._context_args(model_config))
        logger.debug(f"Command building: After context args, {len(cmd)} items")

        if "n_batch" in model_config:
            cmd.extend(["--batch-size", str(model_config["n_batch"])])
            logger.debug(
                f"Command building: After n_batch, {len(cmd)} items: {cmd[-2:]}"
            )

        if "u_batch" in model_config:
            cmd.extend(["--ubatch-size", str(model_config["u_batch"])])
            logger.debug(
                f"Command building: After u_batch, {len(cmd)} items: {cmd[-2:]}"
            )

        if "n_threads" in model_config:
            cmd.extend(["--threads", str(model_config["n_threads"])])
            logger.debug(
                f"Command building: After n_threads, {len(cmd)} items: {cmd[-2:]}"
            )

        if "n_parallel" in model_config:
            cmd.extend(["--parallel", str(model_config["n_parallel"])])
            logger.debug(
                f"Command building: After n_parallel, {len(cmd)} items: {cmd[-2:]}"
            )

        # Jinja must come before --chat-template: llama-server treats the
        # template as inline Jinja source whenever Jinja is on (the default in
        # current builds), so built-in names like "gemma" need --no-jinja.
        jinja = model_config.get("jinja")
        if is_builtin_chat_template_name(model_config.get("chat_template")):
            if self._supports("--no-jinja"):
                cmd.append("--no-jinja")
        elif jinja is True:
            cmd.append("--jinja")
        elif jinja is False and self._supports("--no-jinja"):
            cmd.append("--no-jinja")

        if "chat_template" in model_config:
            cmd.extend(["--chat-template", model_config["chat_template"]])
            logger.debug(
                f"Command building: After chat_template, {len(cmd)} items: {cmd[-2:]}"
            )

        if "split_mode" in model_config:
            split_mode_val = model_config["split_mode"]
            logger.debug(
                f"Command building: split_mode value is {split_mode_val} (type: {type(split_mode_val)})"
            )
            cmd.extend(["--split-mode", split_mode_val])
            logger.debug(
                f"Command building: After split_mode, {len(cmd)} items: {cmd[-2:]}"
            )

        if model_config.get("embedding", False):
            cmd.extend(["--embedding"])
            logger.debug(
                f"Command building: After embedding, {len(cmd)} items: {cmd[-1:]}"
            )

        if model_config.get("reranking", False):
            cmd.extend(["--reranking"])
            logger.debug(
                f"Command building: After reranking, {len(cmd)} items: {cmd[-1:]}"
            )

        if not model_config.get("offload_kqv", True):
            cmd.append("--no-kv-offload")
            logger.debug(
                f"Command building: After no-kv-offload, {len(cmd)} items: {cmd[-1:]}"
            )

        if "pooling" in model_config:
            cmd.extend(["--pooling", model_config["pooling"]])
            logger.debug(
                f"Command building: After pooling, {len(cmd)} items: {cmd[-2:]}"
            )

        if "flash_attn" in model_config:
            cmd.extend(["--flash-attn", model_config["flash_attn"]])
            logger.debug(
                f"Command building: After flash_attn, {len(cmd)} items: {cmd[-2:]}"
            )

        load_mode_args = self._load_mode_args(model_config)
        if load_mode_args:
            cmd.extend(load_mode_args)
            logger.debug(
                f"Command building: After load_mode, {len(cmd)} items: {load_mode_args}"
            )

        if "main_gpu" in model_config:
            cmd.extend(["--main-gpu", str(model_config["main_gpu"])])
            logger.debug(
                f"Command building: After main_gpu, {len(cmd)} items: {cmd[-2:]}"
            )

        if "tensor_split" in model_config:
            cmd.extend(
                ["--tensor-split", ",".join(map(str, model_config["tensor_split"]))]
            )
            logger.debug(
                f"Command building: After tensor_split, {len(cmd)} items: {cmd[-2:]}"
            )

        if "n_gpu_layers" in model_config:
            cmd.extend(["--n-gpu-layers", str(model_config["n_gpu_layers"])])
            logger.debug(
                f"Command building: After n_gpu_layers, {len(cmd)} items: {cmd[-2:]}"
            )

        # Handle cache type parameters (config uses hyphens)
        if "cache-type-k" in model_config:
            cache_k_val = model_config["cache-type-k"]
            logger.debug(
                f"Command building: cache-type-k value is {cache_k_val} (type: {type(cache_k_val)})"
            )
            cmd.extend(["--cache-type-k", cache_k_val])
            logger.debug(
                f"Command building: After cache-type-k, {len(cmd)} items: {cmd[-2:]}"
            )

        if "cache-type-v" in model_config:
            cache_v_val = model_config["cache-type-v"]
            logger.debug(
                f"Command building: cache-type-v value is {cache_v_val} (type: {type(cache_v_val)})"
            )
            cmd.extend(["--cache-type-v", cache_v_val])
            logger.debug(
                f"Command building: After cache-type-v, {len(cmd)} items: {cmd[-2:]}"
            )

        # Handle rope scaling parameters
        if "rope-scaling" in model_config:
            cmd.extend(["--rope-scaling", str(model_config["rope-scaling"])])
            logger.debug(
                f"Command building: After rope-scaling, {len(cmd)} items: {cmd[-2:]}"
            )

        if "rope-scale" in model_config:
            cmd.extend(["--rope-scale", str(model_config["rope-scale"])])
            logger.debug(
                f"Command building: After rope-scale, {len(cmd)} items: {cmd[-2:]}"
            )

        if "yarn-orig-ctx" in model_config:
            cmd.extend(["--yarn-orig-ctx", str(model_config["yarn-orig-ctx"])])
            logger.debug(
                f"Command building: After yarn-orig-ctx, {len(cmd)} items: {cmd[-2:]}"
            )

        # User-supplied args (model "args" + runner "extra_args")
        load_mode_set = "--load-mode" in load_mode_args
        user_args: list[str] = []

        # Add model-specific arguments
        if "args" in model_config and model_config["args"].strip():
            try:
                model_args = shlex.split(model_config["args"].strip())
                user_args.extend(model_args)
                logger.debug(
                    f"Command building: After model args, {len(cmd)} items: added {len(model_args)} args"
                )
            except ValueError as e:
                logger.error(
                    f"Failed to parse model args '{model_config['args']}': {e}. "
                    "Please check for unmatched quotes or invalid shell syntax."
                )
                # Fallback to simple split for malformed arguments
                model_args = model_config["args"].strip().split()
                user_args.extend(model_args)
                logger.debug(
                    f"Command building: Using fallback split, {len(cmd)} items: added {len(model_args)} args"
                )

        # Add extra arguments. A runner-wide "--fit off" would cancel the
        # "--fit on" that n_ctx "auto" needs (extra_args come last), so the
        # model's setting wins.
        extra_args = list(self.runner_config.get("extra_args", []))
        if model_config.get("n_ctx") == "auto":
            extra_args, removed = strip_fit_off(extra_args)
            if removed:
                logger.info(
                    f"Runner {self.runner_name}: ignoring '--fit off' from extra_args "
                    f"for {model_config.get('model_alias', model_config['model'])}, "
                    "whose n_ctx is 'auto'"
                )
        user_args.extend(extra_args)

        cmd.extend(self._translate_legacy_load_flags(user_args, load_mode_set))

        self._warn_unsupported_flags(cmd)

        return cmd, env_from_path

    def _build_command(self, model_config):
        """Build the command to start the runner process.

        Args:
            model_config: Configuration for the model.

        Returns:
            The command as a list of strings.
        """
        cmd, _ = self._build_command_and_env(model_config)
        return cmd

    async def _is_server_ready(self):
        """Check if the server is ready to accept connections.

        Returns:
            True if the server is ready, False otherwise.
        """
        loop = asyncio.get_event_loop()

        def check_socket():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(1)
                    s.connect((self.host, self.port))
                    return True
            except (socket.timeout, ConnectionRefusedError):
                return False
            except Exception as e:
                logger.error(f"Error checking server readiness: {e}")
                return False

        # Run socket check in a thread to avoid blocking
        with ThreadPoolExecutor() as executor:
            return await loop.run_in_executor(executor, check_socket)


class RunnerManager:
    """Manager for FlexLLama processes."""

    def __init__(self, config_manager, session_log_dir=None):
        """Initialize the runner manager.

        Args:
            config_manager: The configuration manager.
            session_log_dir: Session-specific log directory (optional).
        """
        self.config_manager = config_manager
        self.session_log_dir = session_log_dir or "logs"
        self.runners = {}  # Map of runner name to RunnerProcess
        self.model_runner_map = {}  # Map of model alias to runner name
        self.mcp_model_aliases: list[str] = []  # Aliases of mcp-tagged models
        # Largest context llama-server fitted so far for each n_ctx "auto"
        # model, to notice when a later load got less.
        self._best_fitted_ctx: dict[str, int] = {}
        self.timeout = (
            config_manager.get_request_timeout_seconds()
        )  # Configurable timeout

        # Auto-unload watchdog
        self._auto_unload_task = None
        self._watchdog_running = False

        self._initialize_runners()

    def _initialize_runners(self):
        """Initialize runner processes based on configuration."""
        # Create runner processes with their specific host and port
        for runner_name in self.config_manager.get_runner_names():
            runner_config = self.config_manager.get_runner_config(runner_name)
            host = self.config_manager.get_runner_host(runner_name)
            port = self.config_manager.get_runner_port(runner_name)
            self.runners[runner_name] = RunnerProcess(
                runner_name, runner_config, host, port, self.session_log_dir
            )

        # Assign models to runners
        for model in self.config_manager.get_config()["models"]:
            model_alias = model.get("model_alias", os.path.basename(model["model"]))
            runner_name = model["runner"]

            if runner_name in self.runners:
                self.runners[runner_name].add_model(model)
                self.model_runner_map[model_alias] = runner_name
                # Track mcp-tagged models in config order so that default MCP
                # routing (first mcp-tagged model) is deterministic.
                if model.get("mcp", False):
                    self.mcp_model_aliases.append(model_alias)
            else:
                logger.error(
                    f"Model {model_alias} references unknown runner {runner_name}"
                )

    async def start_runner(self, runner_name):
        """Start a runner process.

        Args:
            runner_name: Name of the runner to start.

        Returns:
            True if the runner was started successfully, False otherwise.
        """
        if runner_name not in self.runners:
            logger.error(f"Unknown runner: {runner_name}")
            return False

        return await self.runners[runner_name].start()

    async def start_runner_for_model(self, model_alias):
        """Start the runner for a specific model, loading or switching to it.

        This method ensures the correct runner is active and has the specified
        model loaded.

        Args:
            model_alias: Alias of the model.

        Returns:
            True if the runner was started/switched successfully, False otherwise.
        """
        if model_alias not in self.model_runner_map:
            logger.error(f"Unknown model: {model_alias}")
            return False

        runner_name = self.model_runner_map[model_alias]
        runner = self.runners[runner_name]

        return await runner.start_with_model(model_alias)

    async def stop_runner(self, runner_name):
        """Stop a runner process.

        Args:
            runner_name: Name of the runner to stop.

        Returns:
            True if the runner was stopped successfully, False otherwise.
        """
        if runner_name not in self.runners:
            logger.error(f"Unknown runner: {runner_name}")
            return False

        return await self.runners[runner_name].stop()

    async def stop_all_runners(self):
        """Stop all runner processes.

        Returns:
            True if all runners were stopped successfully, False otherwise.
        """
        success = True
        for runner_name in self.runners:
            if not await self.stop_runner(runner_name):
                success = False
        return success

    async def auto_start_default_runners(self):
        """Auto-start runners with their first model if enabled in configuration.

        Returns:
            True if all auto-starts were successful, False otherwise.
        """
        if not self.config_manager.get_auto_start_runners():
            logger.info("Auto-start is disabled, skipping runner auto-start")
            return True

        logger.info("Auto-starting default runners...")
        success = True
        started_count = 0

        for runner_name in self.get_runner_names():
            runner = self.runners[runner_name]
            if runner.models:  # If runner has models assigned
                logger.info(
                    f"Auto-starting runner {runner_name} with model {runner.models[0].get('model_alias', 'unknown')}"
                )
                if await self.start_runner(runner_name):
                    started_count += 1
                    logger.info(f"Successfully auto-started runner {runner_name}")
                else:
                    logger.error(f"Failed to auto-start runner {runner_name}")
                    success = False
            else:
                logger.warning(
                    f"Runner {runner_name} has no models assigned, skipping auto-start"
                )

        if success and started_count > 0:
            logger.info(f"Successfully auto-started {started_count} runners")
        elif started_count == 0:
            logger.info("No runners were auto-started (no models assigned)")

        return success

    async def start_auto_unload_watchdog(self) -> None:
        """Start the auto-unload watchdog task."""
        if self._auto_unload_task is None:
            logger.info("Starting auto-unload watchdog")
            self._watchdog_running = True
            self._auto_unload_task = asyncio.create_task(self._auto_unload_loop())

    async def stop_auto_unload_watchdog(self) -> None:
        """Stop the auto-unload watchdog task."""
        if self._auto_unload_task:
            logger.info("Stopping auto-unload watchdog")
            self._watchdog_running = False
            self._auto_unload_task.cancel()
            try:
                await self._auto_unload_task
            except asyncio.CancelledError:
                pass
            self._auto_unload_task = None

    async def _auto_unload_loop(self) -> None:
        """Auto-unload watchdog loop that checks for idle runners."""
        while self._watchdog_running:
            try:
                await asyncio.sleep(1)  # Check every second
                current_time = time.time()

                for runner_name, runner in self.runners.items():
                    if (
                        runner.auto_unload_timeout_seconds > 0
                        and await runner.is_running()
                        and runner.current_model is not None
                        and not runner.is_starting
                        and runner.last_activity_ts is not None
                        and (current_time - runner.last_activity_ts)
                        >= runner.auto_unload_timeout_seconds
                    ):
                        # Idle time only counts once the model has loaded;
                        # a large model can take longer to load than the
                        # timeout. refresh_model_loaded restarts the idle
                        # clock when it sees the load has finished.
                        if not await runner.refresh_model_loaded():
                            runner.last_activity_ts = time.time()
                            continue

                        # Use lock to prevent race with request start/end
                        async with runner._request_lock:
                            if (
                                runner.active_requests == 0
                                and (current_time - runner.last_activity_ts)
                                >= runner.auto_unload_timeout_seconds
                            ):
                                current_alias = runner.current_model.get(
                                    "model_alias",
                                    os.path.basename(runner.current_model["model"]),
                                )
                                logger.info(
                                    f"Auto-unload triggered for runner {runner_name} "
                                    f"(model: {current_alias}) after {runner.auto_unload_timeout_seconds}s idle"
                                )
                                await runner.stop()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in auto-unload watchdog: {e}")

    async def is_runner_running(self, runner_name):
        """Check if a runner process is running.

        Args:
            runner_name: Name of the runner to check.

        Returns:
            True if the runner is running, False otherwise.
        """
        if runner_name not in self.runners:
            logger.error(f"Unknown runner: {runner_name}")
            return False

        return await self.runners[runner_name].is_running()

    async def is_model_available(self, model_alias):
        """Check if a model is available (loaded and running).

        Args:
            model_alias: Alias of the model to check.

        Returns:
            True if the model is loaded and running, False otherwise.
        """
        if model_alias not in self.model_runner_map:
            logger.error(f"Unknown model: {model_alias}")
            return False

        runner_name = self.model_runner_map[model_alias]
        runner = self.runners[runner_name]

        # Check if runner is running and has the specific model loaded
        if not await self.is_runner_running(runner_name):
            return False

        return runner.is_model_loaded(model_alias)

    def get_runner_for_model(self, model_alias):
        """Get the runner process for a model.

        Args:
            model_alias: Alias of the model.

        Returns:
            The runner process, or None if not found.
        """
        if model_alias not in self.model_runner_map:
            logger.error(f"Unknown model: {model_alias}")
            return None

        runner_name = self.model_runner_map[model_alias]
        return self.runners.get(runner_name)

    def get_default_audio_model_alias(self) -> str | None:
        """Get the alias of the first configured audio model.

        Iterates the configured models and returns the alias (or basename
        fallback, consistent with the model->runner mapping) of the first model
        whose config "type" is "audio". Used by the audio API handlers when a
        request omits the "model" field, so audio requests never silently route
        to a text model.

        Returns:
            The alias of the first audio model, or None if no audio model is
            configured.
        """
        for model in self.config_manager.get_config()["models"]:
            if model.get("type") == "audio":
                return model.get("model_alias", os.path.basename(model["model"]))
        return None

    def get_port_for_model(self, model_alias):
        """Get the port for a model.

        Args:
            model_alias: Alias of the model.

        Returns:
            The port, or None if not found.
        """
        runner = self.get_runner_for_model(model_alias)
        if runner is None:
            return None

        return runner.port

    def get_model_aliases(self):
        """Get all model aliases.

        Returns:
            A list of all model aliases.
        """
        return list(self.model_runner_map.keys())

    async def record_context_info(self, runner: RunnerProcess) -> None:
        """Read the loaded model's real context size once per load and log it.

        With n_ctx "auto", llama-server sizes the context to the VRAM that is
        free at load time, so a smaller value than this model got before
        usually means another runner held GPU memory when it loaded.

        Args:
            runner: The runner whose model just finished loading.
        """
        runner.context_info_checked = True
        model = runner.current_model
        n_ctx, n_slots = await runner.fetch_context_info()
        if n_ctx is None or model is None:
            return
        alias = model.get("model_alias", os.path.basename(model["model"]))
        slots = f" x {n_slots} slots" if n_slots and n_slots > 1 else ""
        if model.get("n_ctx") != "auto":
            logger.info(f"Model {alias}: context {n_ctx:,} tokens per slot{slots}")
            return
        best = self._best_fitted_ctx.get(alias, 0)
        self._best_fitted_ctx[alias] = max(best, n_ctx)
        logger.info(
            f"Model {alias}: n_ctx 'auto' fitted {n_ctx:,} tokens per slot{slots}"
        )
        if n_ctx < best:
            logger.warning(
                f"Model {alias} got a {n_ctx:,}-token context, less than the "
                f"{best:,} it got before: another runner probably held GPU memory "
                "when it loaded. Restart its runner once the GPU is free to get "
                "the full context."
            )

    def get_context_length(self, model_alias: str) -> int | None:
        """Return how many tokens one request to a model can use, when known.

        Uses the value the runner reported when this model is loaded.
        Otherwise derives it from a numeric n_ctx: llama-server splits it
        between n_parallel slots unless --kv-unified is given (the default
        slot setup shares one cache, so each request can use all of it).

        Args:
            model_alias: Alias of the model.

        Returns:
            The per-request context size, or None when it is not known yet
            (n_ctx "auto" or unset on a model that is not loaded).
        """
        runner_name = self.model_runner_map.get(model_alias)
        runner = self.runners.get(runner_name) if runner_name else None
        if (
            runner is not None
            and runner.is_model_loaded(model_alias)
            and runner.effective_n_ctx
        ):
            return runner.effective_n_ctx
        try:
            model = self.config_manager.get_model_config(model_alias)
        except ValueError:
            return None
        n_ctx = model.get("n_ctx")
        if isinstance(n_ctx, bool) or not isinstance(n_ctx, int) or n_ctx <= 0:
            return None
        n_parallel = model.get("n_parallel")
        args = split_args(model.get("args", ""))
        if (
            isinstance(n_parallel, int)
            and n_parallel > 1
            and "--kv-unified" not in args
            and "-kvu" not in args
        ):
            return n_ctx // n_parallel
        return n_ctx

    def get_mcp_model_aliases(self) -> list[str]:
        """Get the aliases of all MCP-tagged models in configuration order.

        Returns:
            A list of model aliases for models tagged with "mcp": true.
        """
        return list(self.mcp_model_aliases)

    def select_mcp_model(self, requested_alias: str | None = None) -> str | None:
        """Select the MCP-tagged model to route an MCP request to.

        Routing rules:
        - If requested_alias is given and is MCP-tagged, return it.
        - If requested_alias is given but is NOT MCP-tagged, return None so the
          caller can surface a clean "not mcp-tagged" error rather than silently
          routing to a non-MCP model.
        - If no requested_alias is given, return the first MCP-tagged model in
          configuration order, or None when none is configured.

        Args:
            requested_alias: Explicit model alias from the request, or None.

        Returns:
            The selected MCP model alias, or None when no suitable model exists.
        """
        if requested_alias is not None:
            if requested_alias in self.mcp_model_aliases:
                return requested_alias
            return None
        return self.mcp_model_aliases[0] if self.mcp_model_aliases else None

    def get_runner_names(self):
        """Get all runner names.

        Returns:
            A list of all runner names.
        """
        return list(self.runners.keys())

    def get_model_runner_map(self):
        """Get the model-to-runner mapping.

        Returns:
            A dictionary mapping model aliases to runner names.
        """
        return self.model_runner_map.copy()

    async def get_current_model_for_runner(self, runner_name):
        """Get the currently loaded model for a runner.

        Args:
            runner_name: Name of the runner.

        Returns:
            The model alias currently loaded, or None if no model is loaded or runner not found.
        """
        if runner_name not in self.runners:
            logger.error(f"Unknown runner: {runner_name}")
            return None

        runner = self.runners[runner_name]
        if runner.current_model is None:
            return None

        return runner.current_model.get(
            "model_alias", os.path.basename(runner.current_model["model"])
        )

    async def switch_model(self, from_model_alias, to_model_alias):
        """Switch from one model to another on the same runner.

        Args:
            from_model_alias: Alias of the current model, used to ensure the
                switch is on the same runner.
            to_model_alias: Alias of the target model.

        Returns:
            True if the switch was successful, False otherwise.
        """
        # Check if both models exist and are on the same runner
        if from_model_alias not in self.model_runner_map:
            logger.error(f"Unknown source model: {from_model_alias}")
            return False

        if to_model_alias not in self.model_runner_map:
            logger.error(f"Unknown target model: {to_model_alias}")
            return False

        from_runner = self.model_runner_map[from_model_alias]
        to_runner = self.model_runner_map[to_model_alias]

        if from_runner != to_runner:
            logger.error(
                f"Models {from_model_alias} and {to_model_alias} are on different runners ({from_runner} vs {to_runner})"
            )
            return False

        # Use start_runner_for_model which will handle the switching
        return await self.start_runner_for_model(to_model_alias)

    async def get_runner_status(self):
        """Get the status of all runners and their loaded models.

        Returns:
            A dictionary with runner status information.
        """
        status = {}

        for runner_name, runner in self.runners.items():
            runner_status = {
                "is_running": await runner.is_running(),
                "current_model": await self.get_current_model_for_runner(runner_name),
                "available_models": [
                    model.get("model_alias", os.path.basename(model["model"]))
                    for model in runner.models
                ],
                "host": runner.host,
                "port": runner.port,
            }
            status[runner_name] = runner_status

        return status

    async def ensure_model_ready_with_retry(self, model_alias):
        """Ensure a model is ready, performing readiness checks with retry logic.

        Args:
            model_alias: Alias of the model to ensure is ready.

        Returns:
            Tuple of (success: bool, error_message: str or None)
        """
        # Load failures recorded from now on belong to this request; older
        # ones do not stop it from trying again.
        started_at = time.time()

        if not self.config_manager.get_retry_on_model_loading():
            # Retry disabled, use single attempt to ensure model is ready
            if not await self.is_model_available(model_alias):
                logger.info(f"Starting runner for model {model_alias}")
                if not await self.start_runner_for_model(model_alias):
                    return False, self._load_failure(
                        model_alias, started_at
                    ) or f"Failed to start model: {model_alias}"

            # Wait a bit for model to be fully ready
            await self._wait_for_model_readiness(model_alias, max_wait_seconds=30)
            is_ready, error = await self._check_model_readiness(model_alias)
            if is_ready:
                return True, None
            return False, self._load_failure(model_alias, started_at) or error

        # Retry enabled - do pre-flight readiness checks with exponential backoff
        max_retries = self.config_manager.get_max_retries()
        base_delay = self.config_manager.get_base_delay_seconds()
        max_delay = self.config_manager.get_max_delay_seconds()

        last_error = None
        evicted = False

        # Initial check before starting retry loop
        is_ready, last_error = await self._perform_readiness_check(
            model_alias, started_at
        )
        if is_ready:
            return True, None

        attempt = 0
        while True:
            # llama-server exited while loading: retrying the same command
            # fails the same way, unless it ran out of memory and stopping
            # idle runners (usually sharing the GPU) frees enough.
            load_error = self._load_failure(model_alias, started_at)
            if load_error:
                if (
                    not evicted
                    and is_out_of_memory_error(load_error)
                    and await self._evict_idle_runners(model_alias)
                ):
                    evicted = True
                    logger.info(
                        f"Retrying {model_alias} after freeing memory held by idle runners"
                    )
                    started_at = time.time()
                    is_ready, last_error = await self._perform_readiness_check(
                        model_alias, started_at
                    )
                    if is_ready:
                        return True, None
                    continue
                logger.error(f"Model {model_alias} failed to load: {load_error}")
                return False, load_error

            if attempt >= max_retries:
                break
            delay = min(base_delay * (2**attempt), max_delay)
            attempt += 1
            logger.info(
                f"Retrying model readiness check for {model_alias} (attempt {attempt + 1}/{max_retries + 1}) after {delay}s delay"
            )
            await asyncio.sleep(delay)

            is_ready, last_error = await self._perform_readiness_check(
                model_alias, started_at
            )
            if is_ready:
                return True, None

        # All retries exhausted
        last_error = self._load_failure(model_alias, started_at) or last_error
        logger.error(
            f"Model readiness check for {model_alias} failed after {max_retries + 1} attempts. Last error: {last_error}"
        )
        return False, last_error

    async def _perform_readiness_check(
        self, model_alias: str, since: float = 0.0
    ) -> tuple[bool, str | None]:
        """Helper to perform a single readiness check, including starting the model if needed.

        A model that failed to load after `since` is not restarted; its load
        error is returned instead.
        """
        try:
            # Ensure model is started
            if not await self.is_model_available(model_alias):
                load_error = self._load_failure(model_alias, since)
                if load_error:
                    return False, load_error
                logger.info(f"Starting runner for model {model_alias}")
                if not await self.start_runner_for_model(model_alias):
                    return False, self._load_failure(
                        model_alias, since
                    ) or f"Failed to start model: {model_alias}"

            # Wait for the newly started model to become ready
            logger.debug(
                f"Waiting for newly started model {model_alias} to become ready"
            )
            await self._wait_for_model_readiness(model_alias, max_wait_seconds=30)

            # Do a pre-flight readiness check
            is_ready, readiness_error = await self._check_model_readiness(model_alias)
            if not is_ready:
                load_error = self._load_failure(model_alias, since)
                if load_error:
                    return False, load_error
                logger.info(f"Model {model_alias} not ready: {readiness_error}")
                return False, f"Model not ready: {readiness_error}"

            # Model is ready
            logger.debug(f"Model {model_alias} is ready")
            return True, None

        except Exception as e:
            logger.error(f"Error checking model readiness for {model_alias}: {e}")
            return False, f"Readiness check error: {str(e)}"

    async def _check_model_readiness(self, model_alias):
        """Check if a model is ready to handle requests by making a simple health check.

        Args:
            model_alias: The model alias to check.

        Returns:
            Tuple of (is_ready: bool, error_message: str or None)
        """
        try:
            # Get runner for model
            runner = self.get_runner_for_model(model_alias)
            if runner is None:
                return False, HealthMessages.NO_RUNNER_AVAILABLE

            # Build health check URL
            health_url = f"http://{runner.host}:{runner.port}/health"

            # Make a quick health check request
            async with aiohttp.ClientSession() as session:
                try:
                    async with session.get(
                        health_url, timeout=aiohttp.ClientTimeout(total=5)
                    ) as response:
                        if response.status == 200:
                            runner.mark_model_loaded()
                            if not runner.context_info_checked:
                                await self.record_context_info(runner)
                            return True, None
                        elif response.status == 503:
                            # Parse the error response for loading status
                            try:
                                error_data = await response.json()
                                error_message = error_data.get("error", {}).get(
                                    "message", "Unknown error"
                                )
                                if HealthStatus.LOADING in error_message.lower():
                                    return False, HealthMessages.MODEL_LOADING
                                else:
                                    return False, error_message
                            except (json.JSONDecodeError, aiohttp.ContentTypeError):
                                # Fallback if JSON parsing fails
                                response_text = await response.text()
                                if HealthStatus.LOADING in response_text.lower():
                                    return False, HealthMessages.MODEL_LOADING
                                return (
                                    False,
                                    f"HTTP {response.status}: {response_text[:100]}",
                                )
                        else:
                            response_text = (
                                await response.text()
                                if response.content_type != "application/json"
                                else str(await response.json())
                            )
                            return (
                                False,
                                f"Health check failed with status {response.status}: {response_text[:100]}",
                            )
                except asyncio.TimeoutError:
                    return False, HealthMessages.HEALTH_CHECK_TIMEOUT
                except aiohttp.ClientError as e:
                    return False, f"{HealthMessages.CONNECTION_ERROR}: {str(e)}"
        except Exception as e:
            return False, f"{HealthMessages.HEALTH_CHECK_FAILED}: {str(e)}"

    async def _wait_for_model_readiness(self, model_alias, max_wait_seconds=10):
        """Wait for a model to become ready, with a simple polling approach.

        Args:
            model_alias: The model alias to wait for.
            max_wait_seconds: Maximum time to wait in seconds.
        """
        runner = self.get_runner_for_model(model_alias)
        start_time = asyncio.get_event_loop().time()
        while (asyncio.get_event_loop().time() - start_time) < max_wait_seconds:
            is_ready, _ = await self._check_model_readiness(model_alias)
            if is_ready:
                logger.debug(
                    f"Model {model_alias} became ready after {asyncio.get_event_loop().time() - start_time:.1f}s"
                )
                return
            # No point waiting for a process that has exited (e.g. it failed
            # to load the model); is_running() records why.
            if runner is not None and not await runner.is_running():
                logger.debug(f"Runner for {model_alias} exited while loading")
                return
            await asyncio.sleep(0.5)
        logger.warning(
            f"Model {model_alias} did not become ready within {max_wait_seconds}s"
        )

    def _load_failure(self, model_alias: str, since: float = 0.0) -> str | None:
        """Return why the latest start of model_alias failed, if it failed after `since`."""
        runner = self.get_runner_for_model(model_alias)
        if (
            runner is None
            or runner.load_error_alias != model_alias
            or runner.load_error_ts is None
            or runner.load_error_ts < since
        ):
            return None
        return runner.load_error

    async def _evict_idle_runners(self, model_alias: str) -> list[str]:
        """Stop other runners whose model is loaded but idle, to free memory.

        Used when model_alias failed to load for lack of memory. Runners that
        share a GPU are the usual cause, and an idle one reloads on its next
        request. Runners that are starting, still loading or serving requests
        are left alone.

        Returns:
            Names of the runners that were stopped.
        """
        own_runner = self.model_runner_map.get(model_alias)
        evicted = []
        for runner_name, runner in self.runners.items():
            if runner_name == own_runner or runner.is_starting:
                continue
            if not await runner.refresh_model_loaded():
                continue
            async with runner._request_lock:
                if runner.active_requests > 0 or runner.current_model is None:
                    continue
                current_alias = runner.current_model.get(
                    "model_alias", os.path.basename(runner.current_model["model"])
                )
                logger.warning(
                    f"Stopping idle runner {runner_name} (model: {current_alias}) "
                    f"to free memory for {model_alias}"
                )
                await runner.stop()
                evicted.append(runner_name)
        return evicted

    async def forward_request(self, model_alias, endpoint, request_data):
        """Forward a request to a model's runner (assumes model is already ready).

        Args:
            model_alias: Alias of the model to forward to.
            endpoint: API endpoint to forward to (e.g., "/v1/chat/completions").
            request_data: The request data to forward.

        Returns:
            Tuple of (success: bool, response_data: dict, status_code: int)
        """
        # Get runner for model
        runner = self.get_runner_for_model(model_alias)
        if runner is None:
            return (
                False,
                {"error": {"message": f"Model not available: {model_alias}"}},
                500,
            )

        # Build URL
        url = f"http://{runner.host}:{runner.port}{endpoint}"

        # If timeout is 0, disable all timeouts; otherwise set explicit values
        if self.timeout == 0:
            timeout_config = aiohttp.ClientTimeout(
                total=None, sock_connect=None, sock_read=None
            )
        else:
            # Use the same value for total and sock_read to avoid premature read timeouts
            timeout_config = aiohttp.ClientTimeout(
                total=self.timeout, sock_connect=self.timeout, sock_read=self.timeout
            )

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=request_data,
                    timeout=timeout_config,
                ) as response:
                    try:
                        response_data = await response.json()
                    except (json.JSONDecodeError, aiohttp.ContentTypeError):
                        # If JSON parsing fails, create error response
                        response_text = await response.text()
                        response_data = {
                            "error": {"message": f"Invalid response: {response_text}"}
                        }

                    return response.status == 200, response_data, response.status

        except aiohttp.ClientError as e:
            logger.error(f"Client error forwarding to {url}: {e}")
            return False, {"error": {"message": f"Connection error: {str(e)}"}}, 503
        except asyncio.TimeoutError:
            logger.error(f"Timeout forwarding to {url}")
            return False, {"error": {"message": "Request timeout"}}, 408
        except Exception as e:
            logger.error(f"Unexpected error forwarding to {url}: {e}")
            return False, {"error": {"message": f"Unexpected error: {str(e)}"}}, 500

    async def check_model_health(self, model_alias):
        """Check the health of a specific model by making a health check request.

        Args:
            model_alias: The alias of the model to check.

        Returns:
            Dict with health status information.
        """
        is_ready, error_message = await self._check_model_readiness(model_alias)
        return {
            "status": HealthStatus.OK if is_ready else HealthStatus.ERROR,
            "message": HealthMessages.READY if is_ready else error_message,
            "model_alias": model_alias,
        }


async def main():
    """Example usage of RunnerManager."""
    import sys

    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <config_path>")
        sys.exit(1)

    try:
        from config import ConfigManager

        config_manager = ConfigManager(sys.argv[1])
        runner_manager = RunnerManager(config_manager)

        # Start all runners
        for runner_name in runner_manager.get_runner_names():
            print(f"Starting runner {runner_name}...")
            if await runner_manager.start_runner(runner_name):
                print(f"Runner {runner_name} started successfully")
            else:
                print(f"Failed to start runner {runner_name}")

        # Wait for user input
        print("Press Enter to stop all runners...")
        await asyncio.get_event_loop().run_in_executor(None, input)

        # Stop all runners
        if await runner_manager.stop_all_runners():
            print("All runners stopped successfully")
        else:
            print("Failed to stop all runners")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
