"""
Differential operators built on autograd.

Throughout, `y` is the model output and `x` is the model input. Every operator is
computed with `create_graph=True` so that the result is itself differentiable and
can be backpropagated through (e.g. to supervise a SIREN on image gradients).
"""

import torch


def gradient(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Gradient of `y` with respect to `x`.

    `create_graph=True` keeps the gradient in the computation graph so that the
    forward pass and this backward pass together form a longer differentiable
    function of `x` -- which is what lets us train on gradient targets.
    """
    grad = torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
    )[0]
    return grad


def divergence(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Divergence of `y` with respect to `x`, taken along the last axis of `y`."""
    # Sum of the diagonal of the Jacobian.
    div = 0.0
    for i in range(y.shape[-1]):
        grad_i = torch.autograd.grad(
            outputs=y[..., i],
            inputs=x,
            grad_outputs=torch.ones_like(y[..., i]),
            create_graph=True,
        )[0]
        div += grad_i[..., i : i + 1]
    return div


def laplace(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Laplacian of `y` with respect to `x`, i.e. the divergence of the gradient."""
    grad = gradient(y, x)
    return divergence(grad, x)
