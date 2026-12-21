"""Network variant used by the sweep and paper-figure scripts.

Default: the paper's tanh network. With RNN_VARIANT=dale in the environment, the same scripts
use Dale's-law ReLU networks, read/write experiments/dale_paper/, and save to paper/figures/dale/.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from rnn.rnn_dyn import hidden_activation

_REPO = Path(__file__).resolve().parents[1]
DALE = os.environ.get("RNN_VARIANT", "tanh") == "dale"
EXP = _REPO / "experiments" / "dale_paper" if DALE else _REPO / "experiments"
FIGS = _REPO / "paper" / "figures" / "dale" if DALE else _REPO / "paper" / "figures"
RATE_LABEL = "rate (ReLU)" if DALE else "tanh"
if DALE:
    FIGS.mkdir(parents=True, exist_ok=True)


def act(pre: np.ndarray) -> np.ndarray:
    """Hidden nonlinearity of the active variant."""
    return hidden_activation(pre, use_relu=DALE)


def rate_kw(x: np.ndarray) -> dict:
    """imshow colour arguments for hidden activity: signed for tanh, 0..99th percentile for ReLU."""
    if DALE:
        return {"cmap": "Greys", "vmin": 0.0, "vmax": float(np.percentile(x, 99))}
    return {"cmap": "RdBu_r", "vmin": -1, "vmax": 1}
