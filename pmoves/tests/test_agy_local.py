"""Unit tests for pmoves.agy_local mesh configuration and CLI behavior."""

from __future__ import annotations

import json

import pytest

from pmoves.agy_local import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_TENSORZERO_BASE_URL,
    DEFAULT_VLLM_BASE_URL,
    main,
    normalize_openai_base_url,
    resolve_runner_config,
)


def test_normalize_openai_base_url() -> None:
    """Appends /v1 cleanly without duplicating /v1 or /openai/v1."""
    assert normalize_openai_base_url("http://localhost:11434") == "http://localhost:11434/v1"
    assert normalize_openai_base_url("http://localhost:11434/v1/") == "http://localhost:11434/v1"
    assert (
        normalize_openai_base_url("http://tensorzero-gateway:3000/openai/v1")
        == "http://tensorzero-gateway:3000/openai/v1"
    )


def test_resolve_defaults_to_ollama() -> None:
    """Defaults to Ollama local endpoint with lightweight mode enabled."""
    cfg = resolve_runner_config(env={})
    assert cfg.provider == "ollama"
    assert cfg.model == DEFAULT_MODEL
    assert cfg.base_url == DEFAULT_OLLAMA_BASE_URL
    assert cfg.lightweight is True


def test_resolve_vllm_and_tensorzero_from_env() -> None:
    """Respects VLLM_BASE_URL, TENSORZERO_BASE_URL, and node overrides."""
    vllm_cfg = resolve_runner_config(
        provider="vllm",
        env={
            "VLLM_BASE_URL": "http://pmoves-spark:8000",
            "VLLM_MODEL": "Qwen/Qwen3-32B",
            "PMOVES_NODE_ID": "pmoves-spark",
        },
    )
    assert vllm_cfg.base_url == "http://pmoves-spark:8000/v1"
    assert vllm_cfg.model == "Qwen/Qwen3-32B"
    assert vllm_cfg.node_id == "pmoves-spark"

    tz_cfg = resolve_runner_config(provider="tensorzero", env={})
    assert tz_cfg.base_url == DEFAULT_TENSORZERO_BASE_URL

    vllm_default = resolve_runner_config(provider="vllm", env={})
    assert vllm_default.base_url == DEFAULT_VLLM_BASE_URL


def test_resolve_litert_has_no_base_url() -> None:
    """LiteRT on-device backend clears base_url and respects backend choice."""
    cfg = resolve_runner_config(
        provider="litert",
        model="gemma4-26b",
        litert_backend="cpu",
        env={},
    )
    assert cfg.base_url is None
    assert cfg.litert_backend == "cpu"


def test_invalid_provider_raises() -> None:
    """Rejects unknown providers loudly."""
    with pytest.raises(ValueError, match="Unsupported provider"):
        resolve_runner_config(provider="unknown-backend", env={})


def test_cli_dry_run_outputs_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    """--dry-run prints resolved JSON config and exits 0."""
    rc = main(["--provider", "vllm", "--model", "gemma4:26b", "--dry-run"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "vllm"
    assert payload["model"] == "gemma4:26b"
    assert payload["base_url"] == DEFAULT_VLLM_BASE_URL
