"""Tests for CP-FR1: rate-limiting logic in orchestrator.

These tests exercise the rate-limit block logic directly using the
same dict+sleep code that orchestrator.py implements.
No HTTP calls, no mocking.
"""
import time
import pytest
from rag.config import CKBConfig


def _make_config_with_delay(delay_s: float) -> CKBConfig:
    """Return a CKBConfig with same_domain_delay_s set to delay_s."""
    return CKBConfig(config_version="phase1_v1", runtime={
        "budgets": {
            "fetch_timeout_s": 20,
            "fetch_retries": 0,
            "retry_backoff_s": [1],
            "max_download_mb": 50,
            "same_domain_delay_s": delay_s,
        }
    })


def _run_rate_limit_block(domain: str, domain_last_fetched: dict, config: CKBConfig) -> float:
    """Execute the exact rate-limit block from orchestrator.py. Returns elapsed sleep time."""
    t0 = time.time()
    same_domain_delay_s = config.runtime['budgets'].get('same_domain_delay_s', 0.0)
    if same_domain_delay_s > 0:
        gap = time.time() - domain_last_fetched.get(domain, 0.0)
        if gap < same_domain_delay_s:
            sleep_s = same_domain_delay_s - gap
            time.sleep(sleep_s)
    domain_last_fetched[domain] = time.time()
    return time.time() - t0


def test_rate_limit_zero_no_sleep():
    """same_domain_delay_s=0 must not sleep between same-domain URLs."""
    config = _make_config_with_delay(0.0)
    domain_last_fetched: dict[str, float] = {}

    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)
    elapsed = _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)

    assert elapsed < 0.05, f"No sleep should fire when delay=0, elapsed={elapsed:.3f}s"


def test_rate_limit_enforces_delay():
    """same_domain_delay_s=0.3 must sleep between two immediately back-to-back dispatches."""
    config = _make_config_with_delay(0.3)
    domain_last_fetched: dict[str, float] = {}

    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)  # first dispatch
    elapsed = _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)  # immediate second

    assert elapsed >= 0.25, f"Expected sleep ~0.3s, got {elapsed:.3f}s"


def test_rate_limit_different_domains_no_sleep():
    """Different domains must not rate-limit each other regardless of delay setting."""
    config = _make_config_with_delay(2.0)
    domain_last_fetched: dict[str, float] = {}

    t0 = time.time()
    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)
    _run_rate_limit_block("arxiv.org", domain_last_fetched, config)
    elapsed = time.time() - t0

    assert elapsed < 0.1, f"Different domains must not delay each other, elapsed={elapsed:.3f}s"


def test_rate_limit_second_request_after_gap_no_sleep():
    """A request dispatched >delay_s after the previous one must not sleep."""
    config = _make_config_with_delay(0.2)
    domain_last_fetched: dict[str, float] = {}

    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)
    time.sleep(0.3)  # wait longer than the configured delay
    elapsed = _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)

    assert elapsed < 0.05, f"No sleep expected after waiting longer than delay, elapsed={elapsed:.3f}s"
