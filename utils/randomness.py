"""Deterministic sampling seeds and seeded FPS/Dropout for evaluation."""

from contextlib import contextmanager
import hashlib
import json
import random

import numpy as np
import torch

PROTOCOL = 'vmr-ct-sha256-pcg64-so3-v1'


def seed_for(master, *identity):
    """Stable across processes, worker order and Python hash randomization."""
    body = json.dumps([PROTOCOL, int(master), *identity], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(body).digest()[:8], 'little') & ((1 << 63) - 1)


@contextmanager
def inference_rng(model, seed):
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == 'cuda' else []
    numpy = np.random.get_state()
    python = random.getstate()
    was_training = model.training
    with torch.random.fork_rng(devices=devices):
        np.random.seed(seed % (1 << 32))
        random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if device.type == 'cuda':
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        model.train(True)  # Eval/export Dropout is deliberately enabled.
        try:
            with torch.no_grad():
                yield
        finally:
            np.random.set_state(numpy)
            random.setstate(python)
            model.train(was_training)
