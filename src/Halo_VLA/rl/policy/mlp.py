"""A plain multi-layer perceptron."""

from __future__ import annotations

import math

from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "gelu": nn.GELU}


class MLP(nn.Sequential):
    """Linear layers with an activation between them, none after the last.

    Args:
        inputs, outputs: sizes of the first and last layer.
        hidden: sizes of the hidden layers.
        activation: a key of :data:`ACTIVATIONS`.
        orthogonal: orthogonal weights (gain sqrt 2, last layer ``output_gain``) and zero biases.
        output_gain: gain of the last layer when ``orthogonal``.
    """

    def __init__(
        self,
        inputs: int,
        outputs: int,
        hidden: list[int],
        activation: str = "tanh",
        orthogonal: bool = True,
        output_gain: float = 1.0,
    ) -> None:
        sizes = [inputs, *hidden, outputs]
        layers: list[nn.Module] = []
        for number, (size_in, size_out) in enumerate(zip(sizes, sizes[1:], strict=False)):
            layer = nn.Linear(size_in, size_out)
            last = number == len(sizes) - 2
            if orthogonal:
                nn.init.orthogonal_(layer.weight, output_gain if last else math.sqrt(2))
                nn.init.zeros_(layer.bias)
            layers.append(layer)
            if not last:
                layers.append(ACTIVATIONS[activation]())
        super().__init__(*layers)
