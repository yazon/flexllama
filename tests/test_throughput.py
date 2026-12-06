"""
Token throughput collector verification for FlexLLama.

This script validates the event-driven ``ThroughputMetricsCollector`` and the
``_safe_float`` coercion helper. It is fully OFFLINE -- no running server is
needed -- because the collector is pure-CPU and exception-safe by design.

It asserts:
  - a disabled collector returns the stable "disabled" envelope;
  - a timings-based sample (predicted_per_second / prompt_per_second) is
    recorded and surfaced as last/avg-1m/peak generation tok/s;
  - a usage-only sample (no timings) derives tok/s from completion_tokens and
    the measured wall-clock duration;
  - prompt-only responses (embeddings / rerank) are skipped so they do not
    pollute the generation-throughput charts;
  - per-model history is bounded by history_points (oldest samples evicted);
  - ``_safe_float`` rejects inf / nan / negative / bool and coerces good values;
  - the snapshot is strict-JSON-serializable (no Infinity / NaN literals).

Usage:
    python tests/test_throughput.py [--debug]
"""

import os
import sys
import json
import uuid
import logging
import argparse
from datetime import datetime

# Ensure the local source tree (repo root) is imported, not a stale installed
# copy of ``backend`` in site-packages that may shadow it when this script is
# run directly from the tests/ directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.throughput_metrics import ThroughputMetricsCollector, _safe_float


def setup_test_logging(debug: bool = False) -> tuple[str, str]:
    """Configure logging to console and a per-session file.

    Args:
        debug: Whether to enable debug-level logging.

    Returns:
        A tuple of (session_id, test_log_dir).
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_uuid = str(uuid.uuid4())[:8]
    session_id = f"test_throughput_{timestamp}_{session_uuid}"

    test_log_dir = os.path.join("tests", "logs", session_id)
    os.makedirs(test_log_dir, exist_ok=True)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    handlers.append(
        logging.FileHandler(
            os.path.join(test_log_dir, "test_throughput.log"),
            mode="w",
            encoding="utf-8",
        )
    )
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )
    return session_id, test_log_dir


def run_tests() -> bool:
    """Run all offline throughput-collector checks.

    Returns:
        True when every check passed, else False.
    """
    logger = logging.getLogger(__name__)
    results: list[tuple[str, bool]] = []

    def check(name: str, condition: bool) -> None:
        """Record and log a single boolean assertion."""
        ok = bool(condition)
        results.append((name, ok))
        logger.info(f"  {'PASS' if ok else 'FAIL'}: {name}")

    # 1. Disabled collector -> stable disabled envelope, never records.
    disabled = ThroughputMetricsCollector({"enabled": False})
    disabled.record("m", {"completion_tokens": 10}, {"predicted_per_second": 9.0}, 1.0)
    snap = disabled.get_snapshot()
    check(
        "disabled_envelope",
        snap["status"] == "disabled"
        and snap["enabled"] is False
        and snap["models"] == []
        and snap["throughput_history"] == {},
    )

    # 2. Timings-based sample -> recorded with last/avg/peak generation tok/s.
    collector = ThroughputMetricsCollector({"enabled": True, "history_points": 5})
    collector.record(
        "m1",
        {"completion_tokens": 100, "prompt_tokens": 20},
        {"predicted_per_second": 42.0, "prompt_per_second": 500.0},
        2000.0,
    )
    snap = collector.get_snapshot()
    m1 = next((x for x in snap["models"] if x["alias"] == "m1"), None)
    check(
        "timings_recorded",
        m1 is not None
        and m1["requests"] == 1
        and m1["last_gen_tps"] == 42.0
        and m1["last_prompt_tps"] == 500.0,
    )
    check(
        "single_sample_avg_peak",
        m1 is not None and m1["avg_gen_tps_1m"] == 42.0 and m1["peak_gen_tps"] == 42.0,
    )

    # 3. Usage-only sample (no timings) -> tok/s from completion_tokens / wall.
    collector.record("m2", {"completion_tokens": 50}, None, 1000.0)
    snap = collector.get_snapshot()
    m2 = next((x for x in snap["models"] if x["alias"] == "m2"), None)
    check(
        "usage_fallback_tps",
        m2 is not None and abs(float(m2["last_gen_tps"]) - 50.0) < 1e-6,
    )

    # 4. Prompt-only response (embeddings/rerank) -> skipped entirely.
    collector.record("emb", {"prompt_tokens": 1000}, None, 5.0)
    snap = collector.get_snapshot()
    check(
        "prompt_only_skipped",
        all(x["alias"] != "emb" for x in snap["models"]),
    )

    # 5. Bounded history -> only the most recent history_points kept.
    bounded = ThroughputMetricsCollector({"enabled": True, "history_points": 3})
    for i in range(10):
        bounded.record("b", None, {"predicted_per_second": float(i)}, 0.0)
    gen = bounded.get_snapshot()["throughput_history"]["b"][
        "generation_tokens_per_second"
    ]
    check("bounded_history", len(gen) == 3 and gen == [7.0, 8.0, 9.0])

    # 6. _safe_float guards.
    check("safe_float_inf", _safe_float(float("inf")) is None)
    check("safe_float_nan", _safe_float(float("nan")) is None)
    check("safe_float_str_inf", _safe_float("inf") is None)
    check("safe_float_negative", _safe_float(-1.0) is None)
    check("safe_float_bool", _safe_float(True) is None)
    check("safe_float_none", _safe_float(None) is None)
    check("safe_float_valid_number", _safe_float(3.5) == 3.5)
    check("safe_float_valid_string", _safe_float("7") == 7.0)

    # 7. Speculative decoding (MTP / draft model) -> draft acceptance rate.
    drafts = ThroughputMetricsCollector({"enabled": True, "history_points": 5})
    drafts.record(
        "mtp",
        {"completion_tokens": 100},
        {"predicted_per_second": 140.0, "draft_n": 100, "draft_n_accepted": 70},
        1000.0,
    )
    drafts.record(
        "mtp",
        {"completion_tokens": 100},
        {"predicted_per_second": 120.0, "draft_n": 50, "draft_n_accepted": 20},
        1000.0,
    )
    drafts.record(
        "plain", {"completion_tokens": 10}, {"predicted_per_second": 9.0}, 1.0
    )
    snap = drafts.get_snapshot()
    mtp = next((x for x in snap["models"] if x["alias"] == "mtp"), None)
    plain = next((x for x in snap["models"] if x["alias"] == "plain"), None)
    check(
        "draft_acceptance_totals",
        mtp is not None
        and abs(mtp["draft_acceptance_total"] - 90 / 150) < 1e-9
        and abs(mtp["last_draft_acceptance"] - 0.4) < 1e-9
        and mtp["draft_tokens_total"] == 150,
    )
    check(
        "draft_history_recorded",
        snap["throughput_history"]["mtp"]["draft_acceptance"] == [0.7, 0.4],
    )
    check(
        "no_draft_fields_without_speculation",
        plain is not None
        and plain["draft_acceptance_total"] is None
        and plain["last_draft_acceptance"] is None
        and plain["draft_tokens_total"] is None,
    )
    drafts.record(
        "bad",
        {"completion_tokens": 5},
        {"predicted_per_second": 5.0, "draft_n": "x", "draft_n_accepted": 9},
        1.0,
    )
    drafts.record(
        "over",
        {"completion_tokens": 5},
        {"predicted_per_second": 5.0, "draft_n": 4, "draft_n_accepted": 9},
        1.0,
    )
    snap = drafts.get_snapshot()
    bad = next((x for x in snap["models"] if x["alias"] == "bad"), None)
    over = next((x for x in snap["models"] if x["alias"] == "over"), None)
    check(
        "draft_garbage_ignored",
        bad is not None
        and bad["draft_acceptance_total"] is None
        and over is not None
        and over["draft_acceptance_total"] == 1.0,
    )

    # 8. Snapshot is strict-JSON-serializable (no Infinity / NaN literals).
    payload = json.dumps(collector.get_snapshot(), allow_nan=False)
    check(
        "snapshot_strict_json",
        "Infinity" not in payload and "NaN" not in payload,
    )

    passed = sum(1 for _, ok in results if ok)
    failed = len(results) - passed
    logger.info("=" * 60)
    logger.info(f"Results: {passed} passed, {failed} failed")
    if failed == 0:
        logger.info("All tests PASSED")
    else:
        logger.error("Some tests FAILED")
    return failed == 0


def main() -> None:
    """Parse arguments and run the offline throughput collector tests."""
    parser = argparse.ArgumentParser(description="Throughput collector verification")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_test_logging(args.debug)
    ok = run_tests()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
