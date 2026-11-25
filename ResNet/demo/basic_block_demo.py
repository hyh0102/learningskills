"""ResNet BasicBlock 的独立 PyTorch 实现及可运行测试。"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor, nn


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """构造 ResNet 残差分支使用的 3x3 卷积。"""
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,  # 保持特征图尺寸；stride=2 时尺寸减半。
        # 卷积后紧跟 BN，BN 已有可学习的平移参数，因此卷积无需 bias。
        bias=False,
    )


def conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """构造用于调整 shortcut 张量形状的 1x1 投影卷积。"""
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=1, stride=stride, bias=False
    )


class BasicBlock(nn.Module):
    """ResNet-18 和 ResNet-34 使用的两层残差块。

    残差分支结构为 ``3x3 -> BN -> ReLU -> 3x3 -> BN``。当输入与输出形状
    相同时，shortcut 直接传递输入；否则用 1x1 卷积同时调整通道数和空间尺寸，
    使两个分支能够逐元素相加。

    参数：
        in_channels: 输入特征图通道数。
        out_channels: 输出特征图通道数。
        stride: 第一个 3x3 卷积的步幅，设为 2 时执行下采样。
    """

    # BasicBlock 不扩张通道，传入的 out_channels 就是实际输出通道数。
    expansion = 1

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1
    ) -> None:
        super().__init__()
        if stride < 1:
            raise ValueError(f"stride must be positive, got {stride}")

        # 残差分支 F(x)：第一个卷积可通过 stride 完成下采样。
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # 第二个卷积不改变特征图尺寸，且相加前不执行 ReLU。
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 只有空间尺寸或通道数不一致时才需要可学习的投影 shortcut。
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                conv1x1(in_channels, out_channels, stride),
                nn.BatchNorm2d(out_channels),
            )
        else:
            # nn.Identity() 原样返回输入，不增加任何参数或计算。
            self.shortcut = nn.Identity()

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """按照适合 ReLU 网络的方式初始化卷积和 BN 参数。"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                # Kaiming 初始化用于缓解深层 ReLU 网络中的梯度尺度问题。
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                # 初始 BN 为恒等仿射变换：y = 1 * normalized_x + 0。
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        # shortcut(x) 的形状必须与残差分支最终输出完全一致。
        identity = self.shortcut(x)

        # 计算残差映射 F(x)。
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        # ResNet 的核心：H(x) = F(x) + shortcut(x)，相加后再激活。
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

    torch.manual_seed(7)
    device = choose_device(args.device)

    # 第一个 block：步幅为 2，形状由 [N, 64, 56, 56] 变为
    # [N, 128, 28, 28]，因此 shortcut 使用 1x1 投影。
    # 第二个 block：输入输出形状相同，因此 shortcut 使用 nn.Identity。
    model = nn.Sequential(
        BasicBlock(64, 128, stride=2),
        BasicBlock(128, 128),
    ).to(device)
    x = torch.randn(2, 64, 56, 56, device=device, requires_grad=True)
    y = model(x)

    # 检查 forward 的输出形状是否符合预期。
    expected_shape = (2, 128, 28, 28)
    assert tuple(y.shape) == expected_shape, (tuple(y.shape), expected_shape)
    # 构造一个简单标量损失，验证整个模块能够正常反向传播。
    loss = y.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print("BasicBlock demo passed")
    print(f"device: {device}")
    print(f"input shape:  {tuple(x.shape)}")
    print(f"output shape: {tuple(y.shape)}")
    print(f"parameters: {parameter_count:,}")
    print(f"loss: {loss.item():.6f}")


if __name__ == "__main__":
    main()
