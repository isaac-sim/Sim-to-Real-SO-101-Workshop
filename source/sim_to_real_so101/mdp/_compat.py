# Isaac Lab 3.x compatibility helpers.
import torch


def _t(x) -> torch.Tensor:
    """Return a torch view of an Isaac Lab 3.x ProxyArray; pass plain tensors through unchanged."""
    return x.torch if hasattr(x, "torch") else x
