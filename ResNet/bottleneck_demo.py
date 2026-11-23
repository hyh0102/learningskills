"""ResNet Bottleneck 的独立 PyTorch 实现及可运行测试。"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor, nn


def conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """构造用于通道压缩、通道恢复或 shortcut 投影的 1x1 卷积。"""
    # 卷积后紧跟 BN，因此无需额外的 bias 参数。
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=1, stride=stride, bias=False
    )


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """构造 Bottleneck 中负责空间特征提取的 3x3 卷积。"""
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,  # stride=1 时保持特征图的高和宽不变。
        bias=False,
    )


class Bottleneck(nn.Module):
    """ResNet-50、ResNet-101 和 ResNet-152 使用的三层残差块。

    ``bottleneck_channels`` 是中间低维特征的通道数。第一个 1x1 卷积压缩通道，
    3x3 卷积在低维空间提取特征，最后一个 1x1 卷积将通道恢复为其 4 倍。
    这样可以显著减少 3x3 卷积的参数量和计算量。

    本实现把下采样 stride 放在 3x3 卷积中，这是常见的 ResNet-v1.5 写法。

    参数：
        in_channels: 输入特征图通道数。
        bottleneck_channels: block 内部的低维通道数。
        stride: 中间 3x3 卷积的步幅，设为 2 时执行下采样。
    """

    # 实际输出通道数 = bottleneck_channels * expansion。
    expansion = 4

    def __init__(
        self, in_channels: int, bottleneck_channels: int, stride: int = 1
    ) -> None:
        super().__init__()
        if stride < 1:
            raise ValueError(f"stride must be positive, got {stride}")

        out_channels = bottleneck_channels * self.expansion

        # 残差分支 F(x)：1x1 降维 -> 3x3 特征提取 -> 1x1 升维。
        self.conv1 = conv1x1(in_channels, bottleneck_channels)
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)
        # ResNet-v1.5 在此处使用 stride，因此下采样发生在 3x3 卷积。
        self.conv2 = conv3x3(bottleneck_channels, bottleneck_channels, stride)
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)
        # 最后一层恢复至 expansion 倍通道，相加前不执行 ReLU。
        self.conv3 = conv1x1(bottleneck_channels, out_channels)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # shortcut 与残差分支的空间尺寸或通道数不一致时使用投影。
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                conv1x1(in_channels, out_channels, stride),
                nn.BatchNorm2d(out_channels),
            )
        else:
            # 形状一致时直接使用无参数的恒等映射。
            self.shortcut = nn.Identity()

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """初始化卷积权重与 BN 的仿射参数。"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                # Kaiming 初始化适配后续使用的 ReLU 激活函数。
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                # BN 初始为恒等仿射变换。
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        # 先准备 shortcut，确保其形状与 F(x) 的输出一致。
        identity = self.shortcut(x)

        # 前两层卷积后立即执行 BN 和 ReLU。
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        # 最后一层只做卷积和 BN，相加后再统一执行 ReLU。
        out = self.bn3(self.conv3(out))

        # H(x) = F(x) + shortcut(x)。
        out = out + identity
        return self.relu(out)


def choose_device(requested: str) -> torch.device:
    """解析命令行设备参数，并在 auto 模式下优先选择 CUDA。"""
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

    # Block 1：64 -> 64*4=256 通道，需要投影 shortcut。
    # Block 2：输入输出均为 256 通道，使用恒等 shortcut。
    # Block 3：stride=2，并由 256 -> 128*4=512 通道，需要投影 shortcut；
    #           空间尺寸同时由 56x56 减小到 28x28。
    model = nn.Sequential(
        Bottleneck(64, 64),
        Bottleneck(256, 64),
        Bottleneck(256, 128, stride=2),
    ).to(device)
    x = torch.randn(2, 64, 56, 56, device=device, requires_grad=True)
    y = model(x)

    # 检查三个 block 串联后的输出形状。
    expected_shape = (2, 512, 28, 28)
    assert tuple(y.shape) == expected_shape, (tuple(y.shape), expected_shape)
    # 构造标量损失并反向传播，验证输入和所有可训练参数都有有限梯度。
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
