"""StarcoilNet, its float16 checkpoint format, and the browser parity fixture.

Checkpoint format
-----------------
A ``.bin`` file is every tensor of the network, little-endian IEEE-754 float16,
C-order, back to back with no header. The ``layers`` table in ``manifest.json``
gives each tensor's name, shape, byte offset and element count. All generations
share one architecture, so one table describes every file.
"""

from __future__ import annotations

import base64
import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.env import ACTIONS, GRID_CHANNELS, GRID_SHAPE, SCALAR_COUNT
from rl.parity import record_traces

FORMAT_VERSION = 1
POOL_SHAPE = (3, 4)
HIDDEN = 128

# Order of the tensors inside every checkpoint.
LAYER_ORDER = (
    "conv1.weight",
    "conv1.bias",
    "conv2.weight",
    "conv2.bias",
    "conv3.weight",
    "conv3.bias",
    "fc1.weight",
    "fc1.bias",
    "policy.weight",
    "policy.bias",
    "value.weight",
    "value.bias",
)

PathLike = Union[str, Path]


class StarcoilNet(nn.Module):
    """Compact actor-critic CNN (147,093 parameters)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(GRID_CHANNELS, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(POOL_SHAPE)
        self.fc1 = nn.Linear(64 * POOL_SHAPE[0] * POOL_SHAPE[1] + SCALAR_COUNT, HIDDEN)
        self.policy = nn.Linear(HIDDEN, len(ACTIONS))
        self.value = nn.Linear(HIDDEN, 1)

        for layer in (self.conv1, self.conv2, self.conv3, self.fc1):
            self._init(layer, math.sqrt(2.0))
        # A near-uniform first policy explores evenly.
        self._init(self.policy, 0.01)
        self._init(self.value, 1.0)

    @staticmethod
    def _init(layer: Union[nn.Conv2d, nn.Linear], gain: float) -> None:
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)

    def forward(
        self, grid: torch.Tensor, scalars: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return policy logits ``[N, 4]`` and state values ``[N]``."""
        x = F.relu(self.conv1(grid))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).flatten(1)
        x = F.relu(self.fc1(torch.cat([x, scalars], dim=1)))
        return self.policy(x), self.value(x).squeeze(-1)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


def _ordered_tensors(model: StarcoilNet) -> list[tuple[str, torch.Tensor]]:
    state = model.state_dict()
    if set(state) != set(LAYER_ORDER):
        raise ValueError(f"Unexpected parameters: {sorted(set(state) ^ set(LAYER_ORDER))}")
    return [(name, state[name]) for name in LAYER_ORDER]


def layer_table(model: StarcoilNet) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    offset = 0
    for name, tensor in _ordered_tensors(model):
        table.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "float16",
                "offset": offset,
                "count": tensor.numel(),
            }
        )
        offset += tensor.numel() * 2
    return table


def checkpoint_bytes(model: StarcoilNet) -> bytes:
    """Serialise the weights as little-endian float16."""
    chunks = []
    for name, tensor in _ordered_tensors(model):
        values = tensor.detach().cpu().numpy().astype("<f2")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} does not fit in float16")
        chunks.append(values.tobytes(order="C"))
    return b"".join(chunks)


def load_checkpoint_bytes(model: StarcoilNet, data: bytes) -> StarcoilNet:
    """Load weights written by :func:`checkpoint_bytes` into ``model``."""
    table = layer_table(model)
    expected = table[-1]["offset"] + table[-1]["count"] * 2
    if len(data) != expected:
        raise ValueError(f"Expected {expected} bytes, got {len(data)}")
    state = {}
    for layer in table:
        values = np.frombuffer(data, dtype="<f2", count=layer["count"], offset=layer["offset"])
        state[layer["name"]] = torch.from_numpy(
            values.astype(np.float32).reshape(layer["shape"])
        )
    model.load_state_dict(state)
    return model


def export_checkpoint(
    model: StarcoilNet, bin_path: PathLike, meta: Mapping[str, Any]
) -> dict[str, Any]:
    """Write a ``.bin`` checkpoint and return its ``generations`` manifest entry.

    ``meta`` supplies the entry's id, label, subtitle, steps and evaluation numbers.
    """
    path = Path(bin_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(checkpoint_bytes(model))
    return {**meta, "file": path.name}


def build_manifest(
    model: StarcoilNet, generations: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    layers = layer_table(model)
    return {
        "version": FORMAT_VERSION,
        "architecture": {
            "name": "StarcoilNet",
            "grid": list(GRID_SHAPE),
            "scalars": SCALAR_COUNT,
            "actions": list(ACTIONS),
            "parameters": parameter_count(model),
            "dtype": "float16",
            "byteOrder": "little",
            "byteLength": layers[-1]["offset"] + layers[-1]["count"] * 2,
        },
        "layers": layers,
        "generations": [dict(generation) for generation in generations],
    }


def write_json(path: PathLike, payload: Mapping[str, Any], indent: Union[int, None] = 2) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    separators = None if indent is not None else (",", ":")
    text = json.dumps(payload, indent=indent, separators=separators, allow_nan=False)
    target.write_text(text + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Browser parity fixture
# --------------------------------------------------------------------------


def build_parity_fixture(model: StarcoilNet, seed: int = 20240607) -> dict[str, Any]:
    """A self-contained case for ``tests/ai.test.ts``.

    It holds the float16 weights, one random input with PyTorch's exact outputs for
    those same weights, and engine traces that check the Python port and the
    observation builder against the live TypeScript game.
    """
    blob = checkpoint_bytes(model)
    reference = load_checkpoint_bytes(copy.deepcopy(model).cpu().float(), blob).eval()

    # Multiples of 1/64 are exact in float32 and short in JSON.
    rng = np.random.default_rng(seed)
    values = rng.integers(1, 65, size=GRID_SHAPE) / 64.0
    grid = np.where(rng.random(GRID_SHAPE) < 0.2, values, 0.0).astype(np.float32)
    scalars = (rng.integers(0, 65, size=SCALAR_COUNT) / 64.0).astype(np.float32)

    with torch.no_grad():
        logits, value = reference(
            torch.from_numpy(grid).unsqueeze(0), torch.from_numpy(scalars).unsqueeze(0)
        )
        probs = torch.softmax(logits, dim=-1)

    return {
        "version": FORMAT_VERSION,
        "layers": layer_table(model),
        "weightsBase64": base64.b64encode(blob).decode("ascii"),
        "grid": grid.reshape(-1).tolist(),
        "scalars": scalars.tolist(),
        "logits": logits[0].tolist(),
        "probs": probs[0].tolist(),
        "value": float(value[0]),
        "traces": record_traces(),
    }


def export_parity_fixture(model: StarcoilNet, out_path: PathLike) -> None:
    write_json(out_path, build_parity_fixture(model), indent=None)
