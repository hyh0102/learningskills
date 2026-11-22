"""Standalone PyTorch implementation and smoke test for a ResNet Bottleneck."""

from __future__ import annotations

import argparse

import torch
from torch import Tensor, nn


def conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=1, stride=stride, bias=False
    )


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class Bottleneck(nn.Module):
    """Three-layer residual block used by ResNet-50/101/152.

    ``bottleneck_channels`` is the width of the inner 1x1/3x3 layers.  The last
    1x1 convolution restores four times that width, matching the expansion=4
    design in the original paper.  This implementation puts spatial stride in
    the 3x3 convolution (the common ResNet-v1.5 convention).
    """

    expansion = 4

    def __init__(
        self, in_channels: int, bottleneck_channels: int, stride: int = 1
    ) -> None:
        super().__init__()
        if stride < 1:
            raise ValueError(f"stride must be positive, got {stride}")

        out_channels = bottleneck_channels * self.expansion
        self.conv1 = conv1x1(in_channels, bottleneck_channels)
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)
        self.conv2 = conv3x3(bottleneck_channels, bottleneck_channels, stride)
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)
        self.conv3 = conv1x1(bottleneck_channels, out_channels)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                conv1x1(in_channels, out_channels, stride),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        out = out + identity
        return self.relu(out)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    args = parser.parse_args()

    torch.manual_seed(11)
    device = choose_device(args.device)

    # Block 1 projects 64 -> 256 channels. Block 2 uses an identity shortcut.
    # Block 3 downsamples while expanding 256 -> 512 channels.
    model = nn.Sequential(
        Bottleneck(64, 64),
        Bottleneck(256, 64),
        Bottleneck(256, 128, stride=2),
    ).to(device)
    x = torch.randn(2, 64, 56, 56, device=device, requires_grad=True)
    y = model(x)

    expected_shape = (2, 512, 28, 28)
    assert tuple(y.shape) == expected_shape, (tuple(y.shape), expected_shape)
    loss = y.abs().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print("Bottleneck demo passed")
    print(f"device: {device}")
    print(f"input shape:  {tuple(x.shape)}")
    print(f"output shape: {tuple(y.shape)}")
    print(f"parameters: {parameter_count:,}")
    print(f"loss: {loss.item():.6f}")


if __name__ == "__main__":
    main()
