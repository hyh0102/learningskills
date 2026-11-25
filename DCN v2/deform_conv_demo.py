"""纯 PyTorch 的 DeformConv2d 实现及独立梯度测试。

本教学实现使用 ``torch.nn.functional.grid_sample`` 完成双线性采样，因此输入
特征和学习到的偏移量 offset 都可以参与反向传播。实现支持普通卷积分组、
deformable groups 和可选的 DCNv2 modulation mask，但运行效率不以超过
``torchvision.ops`` 中经过优化的算子为目标。
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _pair(value: int | Sequence[int]) -> tuple[int, int]:
    """把整数或二元序列统一转换成 ``(height, width)`` 形式。"""
    if isinstance(value, Sequence):
        if len(value) != 2:
            raise ValueError(f"expected a scalar or pair, got {value}")
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _normalized_coordinate(coordinate: Tensor, size: int) -> Tensor:
    """把像素坐标转换到 grid_sample 要求的 [-1, 1] 坐标范围。"""
    # align_corners=True 时，像素中心 0 和 size-1 分别精确对应 -1 和 1。
    if size <= 1:
        return torch.zeros_like(coordinate)
    return coordinate.mul(2.0 / (size - 1)).sub(1.0)


def deform_conv2d(
    x: Tensor,
    offset: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] = 0,
    dilation: int | Sequence[int] = 1,
    mask: Tensor | None = None,
    groups: int = 1,
    deformable_groups: int = 1,
) -> Tensor:
    """执行可微分的二维可变形卷积。

    对每个 deformable group 和每个卷积核采样点，offset 通道都按
    ``(dy, dx)`` 排列，所以 offset 的通道数必须为
    ``2 * deformable_groups * kernel_h * kernel_w``。

    输入形状：
        x: ``[N, C_in, H_in, W_in]``。
        offset: ``[N, 2 * deformable_groups * K, H_out, W_out]``。
        weight: ``[C_out, C_in / groups, kernel_h, kernel_w]``。
        mask: 可选，形状为
            ``[N, deformable_groups * K, H_out, W_out]``。

    其中 ``K = kernel_h * kernel_w``。
    """
    # 首先检查张量维度和分组参数，避免后续 reshape 产生难以理解的错误。
    if x.ndim != 4 or offset.ndim != 4 or weight.ndim != 4:
        raise ValueError("x, offset, and weight must all be 4D tensors")
    if groups <= 0 or deformable_groups <= 0:
        raise ValueError("groups and deformable_groups must be positive")

    # 拆出输入、卷积核和卷积超参数的尺寸。
    batch, in_channels, in_h, in_w = x.shape
    out_channels, weight_channels, kernel_h, kernel_w = weight.shape
    stride_h, stride_w = _pair(stride)
    pad_h, pad_w = _pair(padding)
    dilation_h, dilation_w = _pair(dilation)

    # groups 控制卷积权重的分组；deformable_groups 控制 offset 的共享范围。
    # 两者是两个独立概念，不要求取值相同。
    if in_channels % groups != 0 or out_channels % groups != 0:
        raise ValueError("input and output channels must be divisible by groups")
    if in_channels % deformable_groups != 0:
        raise ValueError("input channels must be divisible by deformable_groups")
    if weight_channels != in_channels // groups:
        raise ValueError(
            f"weight has {weight_channels} input channels per group; "
            f"expected {in_channels // groups}"
        )

    # 使用普通二维卷积的尺寸公式计算输出高宽。
    out_h = (
        in_h + 2 * pad_h - dilation_h * (kernel_h - 1) - 1
    ) // stride_h + 1
    out_w = (
        in_w + 2 * pad_w - dilation_w * (kernel_w - 1) - 1
    ) // stride_w + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"calculated output size is ({out_h}, {out_w})")

    # 一个 kernel_h x kernel_w 卷积核共有 K 个采样点，每个点需要 dy、dx
    # 两个偏移量，因此 offset 通道数为 2 * deformable_groups * K。
    kernel_points = kernel_h * kernel_w
    expected_offset = (
        batch,
        2 * deformable_groups * kernel_points,
        out_h,
        out_w,
    )
    if tuple(offset.shape) != expected_offset:
        raise ValueError(
            f"offset shape must be {expected_offset}, got {tuple(offset.shape)}"
        )
    # DCNv2 的 mask 为每个采样点提供一个额外的幅值权重。
    if mask is not None:
        expected_mask = (
            batch,
            deformable_groups * kernel_points,
            out_h,
            out_w,
        )
        if tuple(mask.shape) != expected_mask:
            raise ValueError(
                f"mask shape must be {expected_mask}, got {tuple(mask.shape)}"
            )

    # 构造普通卷积原本会使用的规则采样坐标。
    # out_y/out_x 表示每个输出位置对应的卷积窗口起点，padding 使边界坐标
    # 可以为负数；超出输入范围的位置稍后由 grid_sample 按 0 处理。
    dtype, device = x.dtype, x.device
    out_y = torch.arange(out_h, dtype=dtype, device=device) * stride_h - pad_h
    out_x = torch.arange(out_w, dtype=dtype, device=device) * stride_w - pad_w
    # kernel_y/kernel_x 描述卷积核内 K 个点的相对位置。
    kernel_y, kernel_x = torch.meshgrid(
        torch.arange(kernel_h, dtype=dtype, device=device),
        torch.arange(kernel_w, dtype=dtype, device=device),
        indexing="ij",
    )
    # base_y/base_x 的逻辑形状是 [1, 1, K, H_out, W_out]。
    # 广播相加后，每个输出像素都获得一组规则的 K 个采样坐标。
    base_y = out_y.view(1, 1, 1, out_h, 1) + (
        kernel_y.reshape(1, 1, kernel_points, 1, 1) * dilation_h
    )
    base_x = out_x.view(1, 1, 1, 1, out_w) + (
        kernel_x.reshape(1, 1, kernel_points, 1, 1) * dilation_w
    )

    # 将 offset 整理为 [N, deformable_groups, K, 2, H_out, W_out]；
    # 索引 0 是 y 方向偏移，索引 1 是 x 方向偏移。
    offset_view = offset.reshape(
        batch, deformable_groups, kernel_points, 2, out_h, out_w
    )
    # 可变形卷积的核心：在规则网格坐标上加上网络学习到的偏移量。
    sample_y = base_y + offset_view[:, :, :, 0]
    sample_x = base_x + offset_view[:, :, :, 1]
    # grid_sample 的最后一维顺序是 (x, y)，且坐标必须归一化到 [-1, 1]。
    grid = torch.stack(
        (
            _normalized_coordinate(sample_x, in_w),
            _normalized_coordinate(sample_y, in_h),
        ),
        dim=-1,
    )

    # 把 K 个采样点拼到网格宽度方向，使一次 grid_sample 调用即可处理
    # 所有卷积核位置和 deformable groups。
    grid = grid.permute(0, 1, 3, 4, 2, 5).reshape(
        batch * deformable_groups, out_h, out_w * kernel_points, 2
    )
    # 每个 deformable group 只对其负责的一部分输入通道应用对应 offset。
    channels_per_deformable_group = in_channels // deformable_groups
    grouped_x = x.reshape(
        batch * deformable_groups, channels_per_deformable_group, in_h, in_w
    )
    # 对非整数坐标进行双线性插值。padding_mode="zeros" 与普通零填充卷积一致。
    sampled = F.grid_sample(
        grouped_x,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    # 将采样结果恢复成 [N, deformable_groups, C_group, K, H_out, W_out]。
    sampled = sampled.reshape(
        batch,
        deformable_groups,
        channels_per_deformable_group,
        out_h,
        out_w,
        kernel_points,
    ).permute(0, 1, 2, 5, 3, 4)

    # DCNv2：用 [0, 1] 范围内的 mask 调节每个采样点的贡献。
    if mask is not None:
        mask_view = mask.reshape(
            batch, deformable_groups, kernel_points, out_h, out_w
        )
        sampled = sampled * mask_view.unsqueeze(2)

    # 合并 deformable groups，然后按普通卷积的 groups 重新分组。
    sampled = sampled.reshape(batch, in_channels, kernel_points, out_h, out_w)
    in_channels_per_group = in_channels // groups
    out_channels_per_group = out_channels // groups
    # 将输入通道和 K 个采样点展平，便于与展平后的卷积核做矩阵乘法。
    sampled = sampled.reshape(
        batch,
        groups,
        in_channels_per_group * kernel_points,
        out_h * out_w,
    )
    grouped_weight = weight.reshape(
        groups, out_channels_per_group, in_channels_per_group * kernel_points
    )
    # 对每个卷积分组执行加权求和：
    # sampled [N, G, C_in*K, H_out*W_out]
    # weight  [G, C_out/G, C_in*K]
    # output  [N, G, C_out/G, H_out*W_out]
    output = torch.einsum("ngcl,goc->ngol", sampled, grouped_weight)
    if bias is not None:
        output = output + bias.reshape(1, groups, out_channels_per_group, 1)
    return output.reshape(batch, out_channels, out_h, out_w)


class DeformConv2d(nn.Module):
    """自动学习 offset，并可选学习 DCNv2 mask 的可变形卷积层。

    该模块包含三个可能的可学习部分：

    1. ``weight``/``bias``：对采样结果进行加权的主卷积参数；
    2. ``offset_conv``：根据输入预测每个采样点的 ``(dy, dx)``；
    3. ``mask_conv``：仅在 ``modulated=True`` 时启用，用于预测 DCNv2 mask。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        deformable_groups: int = 1,
        bias: bool = True,
        modulated: bool = False,
    ) -> None:
        super().__init__()
        kernel_h, kernel_w = _pair(kernel_size)
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError("input and output channels must be divisible by groups")
        if in_channels % deformable_groups != 0:
            raise ValueError("input channels must be divisible by deformable_groups")

        # 统一保存为 (height, width)，方便函数内部计算。
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups
        self.deformable_groups = deformable_groups
        self.modulated = modulated
        # 主卷积核参数。这里不使用 nn.Conv2d.forward，因为采样位置已经改变。
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_h, kernel_w)
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

        # offset/mask 预测卷积与主卷积使用相同的 kernel、stride、padding 和
        # dilation，因此它们输出的空间尺寸正好等于 H_out x W_out。
        predictor_args = dict(
            kernel_size=(kernel_h, kernel_w),
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )
        kernel_points = kernel_h * kernel_w
        # 每个 deformable group 的每个采样点输出 dy 和 dx 两个值。
        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * deformable_groups * kernel_points,
            **predictor_args,
        )
        # DCNv2 每个采样点只需要一个标量 mask；DCNv1 不创建此分支。
        self.mask_conv = (
            nn.Conv2d(
                in_channels,
                deformable_groups * kernel_points,
                **predictor_args,
            )
            if modulated
            else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """初始化主卷积、offset 预测器和可选 mask 预测器。"""
        # 主卷积采用与 nn.Conv2d 默认策略一致的 Kaiming uniform 初始化。
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.weight.shape[1] * self.weight.shape[2] * self.weight.shape[3]
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        # offset 分支零初始化，使模型刚开始训练时的采样位置与普通卷积相同。
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        if self.mask_conv is not None:
            # sigmoid(0)=0.5，这是 DCNv2 mask 常用的中性初始化方式。
            nn.init.zeros_(self.mask_conv.weight)
            nn.init.zeros_(self.mask_conv.bias)

    def forward(
        self, x: Tensor, *, return_aux: bool = False
    ) -> Tensor | tuple[Tensor, Tensor, Tensor | None]:
        # 先根据当前输入预测 offset；DCNv2 还会预测并 sigmoid 归一化 mask。
        offset = self.offset_conv(x)
        mask = torch.sigmoid(self.mask_conv(x)) if self.mask_conv is not None else None
        # 使用预测出的动态采样参数执行可变形卷积。
        output = deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            mask=mask,
            groups=self.groups,
            deformable_groups=self.deformable_groups,
        )
        # return_aux=True 便于教学演示和调试时查看 offset/mask。
        if return_aux:
            return output, offset, mask
        return output


def choose_device(requested: str) -> torch.device:
    """解析设备参数；auto 模式下有 CUDA 就用 CUDA，否则使用 CPU。"""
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

    # 固定随机种子，让每次运行的演示结果可复现。
    torch.manual_seed(23)
    device = choose_device(args.device)
    # 输入包含 2 个样本、4 个通道，空间尺寸为 12x12。
    x = torch.randn(2, 4, 12, 12, device=device, requires_grad=True)

    # 3x3、stride=1、padding=1，所以输出空间尺寸仍为 12x12；
    # 输出通道数为 6，4 个输入通道由两个 deformable groups 分别处理。
    layer = DeformConv2d(
        4,
        6,
        kernel_size=3,
        stride=1,
        padding=1,
        deformable_groups=2,
    ).to(device)

    # 测试 1：offset_conv 为零初始化，因此第一次前向传播的 offset 全为 0。
    # 此时 DeformConv2d 应与参数相同的普通 Conv2d 等价。这个检查可以发现
    # 坐标顺序、padding 处理和卷积核展开方式等常见实现错误。
    zero_offset_output, zero_offset, _ = layer(x, return_aux=True)
    regular_output = F.conv2d(
        x, layer.weight, layer.bias, stride=1, padding=1
    )
    max_zero_offset_error = (zero_offset_output - regular_output).abs().max().item()
    assert torch.allclose(zero_offset_output, regular_output, atol=2e-5, rtol=2e-5)
    assert torch.count_nonzero(zero_offset).item() == 0

    # 测试 2：手动给 offset bias 设置非零值，使采样位置真正发生偏移，
    # 再验证输入、主卷积权重和 offset 预测分支均能获得有效梯度。
    with torch.no_grad():
        layer.offset_conv.bias.uniform_(-0.25, 0.25)
    output, offset, _ = layer(x, return_aux=True)
    loss = output.square().mean()
    loss.backward()
    assert tuple(output.shape) == (2, 6, 12, 12)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    assert (
        layer.offset_conv.bias.grad is not None
        and layer.offset_conv.bias.grad.abs().sum() > 0
    )

    # 测试 3：单独运行 DCNv2 modulation mask 路径，检查 mask 经过 sigmoid
    # 后位于 (0, 1)，同时确认输出形状正确。
    modulated = DeformConv2d(
        4, 4, kernel_size=3, padding=1, modulated=True
    ).to(device)
    masked_output, _, mask = modulated(x.detach(), return_aux=True)
    assert mask is not None and bool(((mask > 0) & (mask < 1)).all())
    assert tuple(masked_output.shape) == (2, 4, 12, 12)

    # 所有 assert 均通过后，打印本次运行的关键尺寸和数值信息。
    print("DeformConv2d demo passed")
    print(f"device: {device}")
    print(f"input shape:  {tuple(x.shape)}")
    print(f"offset shape: {tuple(offset.shape)}")
    print(f"output shape: {tuple(output.shape)}")
    print(f"zero-offset max error vs Conv2d: {max_zero_offset_error:.3e}")
    print(f"learned offset range: [{offset.min().item():.3f}, {offset.max().item():.3f}]")
    print(f"loss: {loss.item():.6f}")


if __name__ == "__main__":
    main()
