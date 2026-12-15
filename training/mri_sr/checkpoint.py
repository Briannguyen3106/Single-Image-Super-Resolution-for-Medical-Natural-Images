"""Atomic checkpointing, safe RNG state serialization, and tmux SIGINT/SIGTERM handling."""
from __future__ import annotations

import os
from pathlib import Path
import random
import signal
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": [arr.tolist() if isinstance(arr, np.ndarray) else arr for arr in np.random.get_state()],
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np_state = list(state["numpy"])
    np_state[1] = np.asarray(np_state[1], dtype=np.uint32)
    np.random.set_state(tuple(np_state))
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)


def cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def load_safe_checkpoint(path: str | Path, expected_kind: str, expected_config_digest: str | None = None) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    # Note: Python/NumPy RNG tuples use basic Python containers; weights_only=False only on our own trusted local checkpoints,
    # or weights_only=True if no custom objects exist. Let's inspect safely with weights_only=True first and fallback only if needed.
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if ckpt.get("kind") != expected_kind:
        raise ValueError(
            f"Incompatible checkpoint kind at {p}: expected {expected_kind!r}, got {ckpt.get('kind')!r}"
        )
    if expected_config_digest is not None and ckpt.get("config_digest") != expected_config_digest:
        raise ValueError(
            f"Config digest mismatch at {p}: expected {expected_config_digest}, got {ckpt.get('config_digest')}"
        )
    return ckpt


def resolve_resume_path(resume_arg: str | None, run_dir: Path) -> Path | None:
    if resume_arg is None or resume_arg.lower() == "none":
        return None
    if resume_arg.lower() == "auto":
        last_pt = run_dir / "last.pt"
        return last_pt if last_pt.is_file() else None
    p = Path(resume_arg)
    if not p.is_file():
        raise FileNotFoundError(f"Explicit --resume checkpoint does not exist: {p}")
    return p


class GracefulStopper:
    """Catches SIGINT/SIGTERM inside tmux so training stops cleanly at an optimizer boundary."""

    def __init__(self) -> None:
        self.stop_requested = False
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)
        self._installed = True

    def _handle(self, signum: int, _frame: Any) -> None:
        print(f"\n[signal] Received signal {signum}; finishing current update and saving last.pt...", flush=True)
        self.stop_requested = True
