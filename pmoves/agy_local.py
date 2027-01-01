"""Mesh-portable Antigravity local runner for Ollama, vLLM, TensorZero, and LiteRT.

Uses the official ``google-antigravity`` Python SDK (``LocalOpenAIAgentConfig`` for
Ollama, vLLM, and TensorZero OpenAI-compatible endpoints; ``LiteRTAgentConfig`` for
on-device ``.litertlm`` checkpoints such as Gemma 4 26B A4B).

All endpoints and model selections are resolved from environment variables or CLI
flags so the exact same launcher deploys cleanly across every PMOVES mesh node
(SPARK ARM64, 5090/4090/Z890/Knuckles x86_64, Jetsons, and Windows WSL2).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

DEFAULT_PROVIDER = "ollama"
DEFAULT_MODEL = "gemma4:26b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_VLLM_BASE_URL = "http://localhost:8000/v1"
DEFAULT_TENSORZERO_BASE_URL = "http://localhost:3030/v1"
SUPPORTED_PROVIDERS = ("ollama", "vllm", "tensorzero", "litert")


@dataclass(frozen=True)
class LocalRunnerConfig:
    """Resolved runtime configuration for a local Antigravity session."""

    provider: str
    model: str
    base_url: str | None
    lightweight: bool
    litert_backend: str
    node_id: str


def normalize_openai_base_url(url: str) -> str:
    """Ensure an OpenAI-compatible base URL ends with ``/v1`` without trailing slash."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return cleaned
    if cleaned.endswith("/v1") or cleaned.endswith("/openai/v1"):
        return cleaned
    return f"{cleaned}/v1"


def resolve_runner_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    lightweight: bool = True,
    litert_backend: str | None = None,
    env: Mapping[str, str] | None = None,
) -> LocalRunnerConfig:
    """Resolve provider, model, and endpoint URL from CLI args and environment."""
    source = env if env is not None else os.environ
    resolved_provider = (
        (provider or source.get("PMOVES_AGY_PROVIDER") or DEFAULT_PROVIDER)
        .strip()
        .lower()
    )
    if resolved_provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{resolved_provider}'. "
            f"Expected one of: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    resolved_model = (
        model
        or source.get("PMOVES_AGY_MODEL")
        or (
            source.get("VLLM_MODEL")
            if resolved_provider == "vllm"
            else source.get("OLLAMA_MODEL")
        )
        or DEFAULT_MODEL
    ).strip()

    resolved_backend = (
        litert_backend or source.get("PMOVES_AGY_LITERT_BACKEND") or "gpu"
    ).strip().lower()

    resolved_url: str | None
    if resolved_provider == "litert":
        resolved_url = None
    elif base_url:
        resolved_url = normalize_openai_base_url(base_url)
    elif resolved_provider == "ollama":
        raw = source.get("OLLAMA_BASE_URL") or source.get("OLLAMA_HOST") or DEFAULT_OLLAMA_BASE_URL
        if raw and "://" not in raw:
            raw = f"http://{raw}"
        resolved_url = normalize_openai_base_url(raw)
    elif resolved_provider == "vllm":
        raw = source.get("VLLM_BASE_URL") or DEFAULT_VLLM_BASE_URL
        resolved_url = normalize_openai_base_url(raw)
    else:  # tensorzero
        raw = source.get("TENSORZERO_BASE_URL") or DEFAULT_TENSORZERO_BASE_URL
        resolved_url = normalize_openai_base_url(raw)

    node_id = (
        source.get("PMOVES_NODE_ID")
        or source.get("HOSTNAME")
        or os.uname().nodename
        if hasattr(os, "uname")
        else source.get("COMPUTERNAME", "unknown")
    )

    return LocalRunnerConfig(
        provider=resolved_provider,
        model=resolved_model,
        base_url=resolved_url,
        lightweight=lightweight,
        litert_backend=resolved_backend,
        node_id=str(node_id),
    )


def check_openai_endpoint(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Probe an OpenAI-compatible ``/models`` endpoint and return status details."""
    target = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(target, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict)]
            return {"ok": True, "url": target, "status": resp.status, "models": models}
    except urllib.error.URLError as exc:
        return {"ok": False, "url": target, "error": str(exc)}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "url": target, "error": str(exc)}


def _build_sdk_config(cfg: LocalRunnerConfig) -> Any:
    """Instantiate the official ``google-antigravity`` SDK config object."""
    try:
        from google.antigravity import (  # type: ignore[import-not-found]
            LiteRTAgentConfig,
            LiteRTBackend,
            LocalOpenAIAgentConfig,
        )
    except ImportError as exc:
        raise RuntimeError(
            "google-antigravity Python SDK is not installed. "
            "Install with: pip install google-antigravity"
        ) from exc

    if cfg.provider == "litert":
        backend_map = {
            "gpu": LiteRTBackend.GPU,
            "npu": LiteRTBackend.NPU,
            "cpu": LiteRTBackend.CPU,
        }
        backend = backend_map.get(cfg.litert_backend, LiteRTBackend.GPU)
        return LiteRTAgentConfig(model=cfg.model, backend=backend)

    sdk_cfg = LocalOpenAIAgentConfig(model=cfg.model, base_url=cfg.base_url)
    return sdk_cfg.lightweight() if cfg.lightweight else sdk_cfg


async def _run_session(cfg: LocalRunnerConfig, prompt: str | None) -> int:
    """Run either a single-shot prompt or an interactive REPL against the SDK Agent."""
    from google.antigravity import Agent  # type: ignore[import-not-found]

    sdk_cfg = _build_sdk_config(cfg)
    async with Agent(sdk_cfg) as agent:
        if prompt is not None:
            response = await agent.chat(prompt)
            async for token in response:
                print(token, end="", flush=True)
            print()
            return 0

        print(
            f"[agy-local] node={cfg.node_id} provider={cfg.provider} "
            f"model={cfg.model} base_url={cfg.base_url or 'on-device-litert'}"
        )
        print("[agy-local] Type your prompt (Ctrl+D or /exit to quit).")
        while True:
            try:
                user_line = input("\nagy-local> ").strip()
            except EOFError:
                print()
                return 0
            if not user_line:
                continue
            if user_line in {"/exit", "/quit"}:
                return 0
            response = await agent.chat(user_line)
            async for token in response:
                print(token, end="", flush=True)
            print()


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``agy-local``."""
    parser = argparse.ArgumentParser(
        prog="agy-local",
        description="Run Antigravity agents against local Ollama, vLLM, TensorZero, or LiteRT.",
    )
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default=None,
        help="Local inference backend (env: PMOVES_AGY_PROVIDER; default: ollama).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model identifier (env: PMOVES_AGY_MODEL / OLLAMA_MODEL / VLLM_MODEL).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override OpenAI-compatible endpoint base URL (e.g. http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--no-lightweight",
        action="store_true",
        help="Disable LocalOpenAIAgentConfig.lightweight() prompt/tool pruning.",
    )
    parser.add_argument(
        "--litert-backend",
        choices=("gpu", "npu", "cpu"),
        default=None,
        help="Hardware accelerator backend when --provider litert is selected.",
    )
    parser.add_argument(
        "-p",
        "--print",
        dest="prompt",
        default=None,
        help="Run a single prompt non-interactively and exit (used by Pinokio job mode).",
    )
    parser.add_argument(
        "--check-endpoint",
        action="store_true",
        help="Probe the resolved /models endpoint and print JSON status.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved mesh configuration as JSON and exit 0.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``agy-local``."""
    args = build_parser().parse_args(argv)
    try:
        cfg = resolve_runner_config(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            lightweight=not args.no_lightweight,
            litert_backend=args.litert_backend,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(asdict(cfg), indent=2))
        return 0

    if args.check_endpoint:
        if not cfg.base_url:
            print(json.dumps({"ok": True, "provider": "litert", "mode": "on-device"}, indent=2))
            return 0
        result = check_openai_endpoint(cfg.base_url)
        print(json.dumps(result, indent=2))
        return 0 if result.get("ok") else 1

    try:
        return asyncio.run(_run_session(cfg, args.prompt))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
