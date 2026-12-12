"""Compatibility fix for older `accelerate` with newer `transformers`.

accelerate < 0.33 wraps the optimizer and forwards `optimizer.train()` /
`optimizer.eval()` to it, but plain torch optimizers (AdamW) do not have these
methods, so `Trainer.train()` fails with
"'AdamW' object has no attribute 'train'". Newer accelerate checks first.
Importing this module adds no-op methods only when an old accelerate is found.
"""
from __future__ import annotations

import inspect

import torch
from transformers import Trainer


def tokenizer_kwargs(tokenizer) -> dict:
    """Pass the tokenizer to Trainer under the right name for the installed version.

    Older transformers call it `tokenizer`; newer versions renamed it `processing_class`.
    """
    params = inspect.signature(Trainer.__init__).parameters
    return {"processing_class" if "processing_class" in params else "tokenizer": tokenizer}



try:
    import accelerate
    from packaging.version import Version

    if Version(accelerate.__version__) < Version("0.33"):
        for _opt in (torch.optim.AdamW, torch.optim.Adam):
            if not hasattr(_opt, "train"):
                _opt.train = lambda self: None
                _opt.eval = lambda self: None
except ImportError:
    pass
