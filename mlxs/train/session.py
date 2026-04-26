"""TrainSession — carries the loaded model, LoRA config, and run-dir.

One session per `mlx train live` invocation. The session is the object
the methods receive when they apply an update.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainSession:
    # Model
    model: Any
    tokenizer: Any
    model_alias: str            # e.g. "llama-tiny"
    model_repo: str             # e.g. "mlx-community/Llama-3.2-1B-Instruct-4bit"
    n_total_layers: int         # full transformer depth (16 / 28 / 80)

    # LoRA config (already attached to model)
    lora_num_layers: int        # how many of the last N layers carry LoRA
    lora_rank: int
    lora_scale: float
    lora_dropout: float

    # Per-run output
    run_dir: Path               # ~/.mlx/train/<timestamp>/
    adapter_path: Path | None   # if user resumed an existing adapter

    # State
    turn_idx: int = 0
    history: list[dict] = field(default_factory=list)

    # System prompt (optional); applied to every turn unless overridden
    system: str | None = None

    # Set via :goal in the REPL; consumed by ContrastPair (and any future
    # method that wants a user-supplied ideal).
    contrast_goal: str | None = None

    # Set via :reject in the REPL; consumed by DpoPair as the rejected
    # response in the (chosen, rejected) preference pair.
    reject_response: str | None = None

    # The last turn's signals — kept around so :bench can sweep against them
    # without forcing the user to re-run a prompt.
    last_signals: object | None = None

    # Method-rotation cycle (`:cycle wave gradient_lora` rotates per-turn).
    method_cycle: list[str] = field(default_factory=list)
    cycle_index: int = 0

    def lora_layer_indices(self) -> list[int]:
        """Indices of the layers the LoRA is attached to.

        `linear_to_lora_layers(model, num_layers=N, ...)` attaches LoRA to
        the LAST N transformer layers by default. We mirror that.
        """
        n = self.lora_num_layers
        return list(range(self.n_total_layers - n, self.n_total_layers))
