"""
核心算子调用 ``torchvision.ops.deform_conv2d``，因此 CPU/CUDA 均可反向
传播，也无需手写 C++/CUDA 扩展。除 PyTorch 和 torchvision 外，本文件
不依赖项目中的其他 Python 文件。
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TypeAlias

import torch
from torch import Tensor, nn
from torchvision.ops import deform_conv2d as torchvision_deform_conv2d


# norm_layer 接收通道数并返回一个归一化模块，例如 nn.BatchNorm2d。
NormLayer: TypeAlias = Callable[[int], nn.Module]


def pair(value: int | Sequence[int]) -> tuple[int, int]:
    """把标量或二元序列统一成 (height, width)。"""
    if isinstance(value, Sequence):
        if len(value) != 2:
            raise ValueError(f"expected a scalar or pair, got {value}")
        return int(value[0]), int(value[1])
    return int(value), int(value)


class ModulatedDeformConv2d(nn.Module):
    """DCNv2 调制可变形卷积。

    论文公式：

        y(p) = sum_k w_k * x(p + p_k + delta_p_k) * delta_m_k

    ``offset_mask`` 在同一个卷积中输出 3K 组动态参数：前 2K 个
    通道为 (dy, dx) 偏移，后 K 个通道经 sigmoid 变成 [0, 1] 内的
    modulation mask。当 deformable_groups > 1 时，每组都有独立的 3K
    个动态参数。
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
    ) -> None:
        super().__init__()
        kernel_h, kernel_w = pair(kernel_size)
        if min(kernel_h, kernel_w, groups, deformable_groups) <= 0:
            raise ValueError("kernel size and group counts must be positive")
        if in_channels % groups or out_channels % groups:
            raise ValueError("input and output channels must be divisible by groups")
        if in_channels % deformable_groups:
            raise ValueError("input channels must be divisible by deformable_groups")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_h, kernel_w)
        self.stride = pair(stride)
        self.padding = pair(padding)
        self.dilation = pair(dilation)
        self.groups = groups
        self.deformable_groups = deformable_groups

        # 这是与普通 Conv2d 对应的主卷积核。可直接从预训练 ResNet
        # 的 conv2.weight 拷贝过来。
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_h, kernel_w)
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None

        # 论文 3.2 节：动态分支与当前卷积使用相同的 kernel、stride、
        # padding 和 dilation，因此它们的输出空间尺寸完全一致。
        kernel_points = kernel_h * kernel_w
        self.offset_mask = nn.Conv2d(
            in_channels,
            3 * deformable_groups * kernel_points,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """初始化主卷积和动态参数分支。"""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.weight.shape[1] * math.prod(self.kernel_size)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        self.reset_dynamic_parameters()

    def reset_dynamic_parameters(self) -> None:
        """按论文置零：初始 offset=0，mask=sigmoid(0)=0.5。"""
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)

    def forward(
        self, x: Tensor, *, return_aux: bool = False
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        # 一次卷积后再拆分，与论文“输出 3K 通道”的描述一致。
        dynamic = self.offset_mask(x)
        offset_channels = 2 * self.deformable_groups * math.prod(self.kernel_size)
        offset, mask_logits = torch.split(
            dynamic, [offset_channels, dynamic.shape[1] - offset_channels], dim=1
        )
        mask = mask_logits.sigmoid()

        # torchvision 会从 weight/offset 形状自动推断 groups 和 deformable_groups。
        output = torchvision_deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            mask=mask,
        )
        if return_aux:
            return output, offset, mask
        return output

    @classmethod
    def from_conv2d(
        cls, conv: nn.Conv2d, *, deformable_groups: int = 1
    ) -> "ModulatedDeformConv2d":
        """把普通 Conv2d 替换成 DCNv2，并保留已学习的主卷积权重。"""
        module = cls(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            deformable_groups=deformable_groups,
            bias=conv.bias is not None,
        ).to(device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            module.weight.copy_(conv.weight)
            if conv.bias is not None and module.bias is not None:
                module.bias.copy_(conv.bias)
        return module


def conv3x3(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
    groups: int = 1,
    dilation: int = 1,
) -> nn.Conv2d:
    """构造 ResNet 残差分支使用的 3x3 卷积。

    padding=dilation 可以在 stride=1 时保持特征图高宽不变。卷积后会紧跟
    归一化层，因此不需要额外的 bias 参数。
    """
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """构造通道变换或 projection shortcut 使用的 1x1 卷积。"""
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


class BasicBlock(nn.Module):
    """ResNet-18/34 使用的两层基础残差块。

    主分支结构：``3x3 -> Norm -> ReLU -> 3x3 -> Norm``。

    当输入和输出形状相同时，shortcut 是无参数的恒等映射；当通道数不同或
    ``stride != 1`` 时，使用 ``1x1 -> Norm`` 投影以匹配主分支输出形状。

    参数与 torchvision BasicBlock 基本一致。为了方便单独使用，本实现会在
    没有显式传入 ``downsample`` 时自动创建必要的 projection shortcut。
    """

    # BasicBlock 不扩张通道，实际输出通道数就是 planes。
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: NormLayer | None = None,
        *,
        stride_in_1x1: bool = False,
    ) -> None:
        super().__init__()
        if stride < 1:
            raise ValueError(f"stride must be positive, got {stride}")
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation != 1:
            # 与 torchvision 一致：BasicBlock 不支持 dilation 替代 stride。
            raise NotImplementedError("BasicBlock does not support dilation > 1")
        if stride_in_1x1:
            raise ValueError("stride_in_1x1 only applies to Bottleneck")

        norm_layer = norm_layer or nn.BatchNorm2d

        # 残差映射 F(x)：第一层可以通过 stride=2 完成空间下采样。
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.stride = stride

        # shortcut 的输出必须能和 F(x) 逐元素相加。
        out_channels = planes * self.expansion
        if downsample is None and (stride != 1 or inplanes != out_channels):
            downsample = nn.Sequential(
                conv1x1(inplanes, out_channels, stride),
                norm_layer(out_channels),
            )
        self.downsample = downsample

        # 让 block 单独构造时也具有合理的初始参数。
        self.reset_parameters()

    @property
    def shortcut(self) -> nn.Module:
        """返回实际 shortcut，便于教学观察和兼容早期接口。"""
        return self.downsample if self.downsample is not None else nn.Identity()

    def reset_parameters(self) -> None:
        """使用适合 ReLU 网络的方式初始化卷积和归一化层。"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        # 恒等 shortcut 直接使用 x；projection shortcut 会在下面替换它。
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        # ResNet 的核心：H(x) = F(x) + shortcut(x)。
        out += identity
        return self.relu(out)


class Bottleneck(nn.Module):
    """ResNet-50/101/152 使用的三层瓶颈残差块。

    主分支结构：``1x1 -> 3x3 -> 1x1``。第一个 1x1 卷积把特征映射到
    较低维空间，3x3 卷积负责空间特征提取，最后一个 1x1 卷积把通道数恢复
    到 ``planes * 4``。这样可显著减少 3x3 卷积的参数量和计算量。

    ``groups`` 和 ``base_width`` 还可以构造 ResNeXt 或 Wide ResNet。
    """

    # Bottleneck 的实际输出通道数是基准通道 planes 的 4 倍。
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: NormLayer | None = None,
        *,
        stride_in_1x1: bool = False,
    ) -> None:
        super().__init__()
        if stride < 1 or dilation < 1 or groups < 1 or base_width < 1:
            raise ValueError("stride, dilation, groups and base_width must be positive")

        norm_layer = norm_layer or nn.BatchNorm2d

        # 标准 ResNet 中 width=planes；ResNeXt 会通过 groups/base_width 改变它。
        width = int(planes * (base_width / 64.0)) * groups

        # 原论文 v1 把 stride 放在第一个 1x1；常见 v1.5 放在 3x3。
        stride1 = stride if stride_in_1x1 else 1
        stride2 = 1 if stride_in_1x1 else stride

        self.conv1 = conv1x1(inplanes, width, stride1)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride2, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

        out_channels = planes * self.expansion
        if downsample is None and (stride != 1 or inplanes != out_channels):
            downsample = nn.Sequential(
                conv1x1(inplanes, out_channels, stride),
                norm_layer(out_channels),
            )
        self.downsample = downsample
        self.reset_parameters()

    @property
    def shortcut(self) -> nn.Module:
        """返回恒等或 projection shortcut。"""
        return self.downsample if self.downsample is not None else nn.Identity()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        # 前两层卷积后立即执行 Norm 和 ReLU。
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))

        # 最后一层在残差相加前不执行 ReLU。
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


# ResNet 接受 BasicBlock 或 Bottleneck 类作为 stage 的基本单元。
Block: TypeAlias = type[BasicBlock] | type[Bottleneck]


class ResNet(nn.Module):
    """包含 stem、四个 residual stage 和分类头的完整 ResNet。

    默认参数命名和张量形状与 torchvision ResNet-v1.5 对齐。在模型配置相同
    时，可以直接用 ``strict=True`` 加载 torchvision 的 ``state_dict``。

    参数：
        block: BasicBlock 或 Bottleneck 类。
        layers: layer1 至 layer4 各自堆叠的 block 数量。
        num_classes: 输出类别数。
        zero_init_residual: 是否把每个残差分支最后一个 Norm 的缩放参数置零。
        groups/width_per_group: Bottleneck 的分组数与组宽。
        replace_stride_with_dilation: 是否对 layer2/3/4 用 dilation 替代下采样。
        norm_layer: 归一化层工厂，默认 nn.BatchNorm2d。
        input_channels: 输入图像通道数，RGB 图像为 3。
        stride_in_1x1: 是否使用论文 ResNet-v1 的 Bottleneck stride 位置。
    """

    def __init__(
        self,
        block: Block,
        layers: Sequence[int],
        num_classes: int = 1000,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Sequence[bool] | None = None,
        norm_layer: NormLayer | None = None,
        input_channels: int = 3,
        stride_in_1x1: bool = False,
    ) -> None:
        super().__init__()
        if len(layers) != 4 or any(count <= 0 for count in layers):
            raise ValueError("layers must contain four positive block counts")
        if num_classes <= 0 or input_channels <= 0:
            raise ValueError("num_classes and input_channels must be positive")

        norm_layer = norm_layer or nn.BatchNorm2d
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = (False, False, False)
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation must contain three booleans")

        self._norm_layer = norm_layer
        self.inplanes = 64
        self.dilation = 1
        self.groups = groups
        self.base_width = width_per_group
        self.stride_in_1x1 = stride_in_1x1

        # ImageNet stem：输入 224x224 时依次变成 112x112 和 56x56。
        self.conv1 = nn.Conv2d(
            input_channels,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 四个 stage 的基准通道依次为 64、128、256、512。
        # 除 layer1 外，每个 stage 默认在第一个 block 将空间尺寸减半。
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(
            block,
            128,
            layers[1],
            stride=2,
            dilate=replace_stride_with_dilation[0],
        )
        self.layer3 = self._make_layer(
            block,
            256,
            layers[2],
            stride=2,
            dilate=replace_stride_with_dilation[1],
        )
        self.layer4 = self._make_layer(
            block,
            512,
            layers[3],
            stride=2,
            dilate=replace_stride_with_dilation[2],
        )

        # AdaptiveAvgPool 让分类头可以接受不同空间尺寸的输入。
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._initialize_weights()
        if zero_init_residual:
            self._zero_initialize_residual_branches()

    def _make_layer(
        self,
        block: Block,
        planes: int,
        blocks: int,
        stride: int = 1,
        dilate: bool = False,
    ) -> nn.Sequential:
        """创建一个 residual stage，并更新下一 stage 的输入通道数。"""
        norm_layer = self._norm_layer
        downsample: nn.Module | None = None
        previous_dilation = self.dilation

        # dilation 替换 stride 后不降低分辨率，但仍扩大后续卷积的感受野。
        if dilate:
            self.dilation *= stride
            stride = 1

        out_channels = planes * block.expansion
        if stride != 1 or self.inplanes != out_channels:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, out_channels, stride),
                norm_layer(out_channels),
            )

        common = {
            "groups": self.groups,
            "base_width": self.base_width,
            "norm_layer": norm_layer,
            "stride_in_1x1": self.stride_in_1x1,
        }

        # stage 的第一个 block 可能负责下采样和通道变化。
        stage: list[nn.Module] = [
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                dilation=previous_dilation,
                **common,
            )
        ]
        self.inplanes = out_channels

        # 后续 block 保持该 stage 的空间尺寸和通道数。
        for _ in range(1, blocks):
            stage.append(
                block(
                    self.inplanes,
                    planes,
                    dilation=self.dilation,
                    **common,
                )
            )
        return nn.Sequential(*stage)

    def _initialize_weights(self) -> None:
        """统一初始化完整网络，覆盖各 block 构造时的局部初始化。"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _zero_initialize_residual_branches(self) -> None:
        """让每个残差分支初始输出接近 0，使 block 更接近恒等映射。"""
        for module in self.modules():
            if isinstance(module, Bottleneck) and module.bn3.weight is not None:
                nn.init.zeros_(module.bn3.weight)
            elif isinstance(module, BasicBlock) and module.bn2.weight is not None:
                nn.init.zeros_(module.bn2.weight)

    def forward_features(self, x: Tensor) -> Tensor:
        """执行 stem 和四个 stage，返回 layer4 的二维特征图。"""
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)

    def forward_head(self, features: Tensor) -> Tensor:
        """把 layer4 特征图变成未经过 softmax 的分类 logits。"""
        x = self.avgpool(features)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_head(self.forward_features(x))


# 以下工厂函数给出论文中各 ResNet 深度对应的 stage block 数量。
def resnet18(**kwargs: object) -> ResNet:
    return ResNet(BasicBlock, (2, 2, 2, 2), **kwargs)


def resnet34(**kwargs: object) -> ResNet:
    return ResNet(BasicBlock, (3, 4, 6, 3), **kwargs)


def resnet50(**kwargs: object) -> ResNet:
    return ResNet(Bottleneck, (3, 4, 6, 3), **kwargs)


def resnet101(**kwargs: object) -> ResNet:
    return ResNet(Bottleneck, (3, 4, 23, 3), **kwargs)


def resnet152(**kwargs: object) -> ResNet:
    return ResNet(Bottleneck, (3, 8, 36, 3), **kwargs)


def resnext50_32x4d(**kwargs: object) -> ResNet:
    kwargs.update(groups=32, width_per_group=4)
    return resnet50(**kwargs)


def resnext101_32x8d(**kwargs: object) -> ResNet:
    kwargs.update(groups=32, width_per_group=8)
    return resnet101(**kwargs)


def wide_resnet50_2(**kwargs: object) -> ResNet:
    kwargs.update(width_per_group=128)
    return resnet50(**kwargs)


def wide_resnet101_2(**kwargs: object) -> ResNet:
    kwargs.update(width_per_group=128)
    return resnet101(**kwargs)


def convert_resnet_to_dcnv2(
    model: ResNet,
    *,
    stages: Iterable[int] = (2, 3, 4),
    deformable_groups: int = 1,
) -> ResNet:
    """把指定 ResNet stage 中的 3x3 卷积替换为 DCNv2。

    代码里的 layer2/layer3/layer4 分别对应论文的 conv3_x/conv4_x/conv5_x。
    DCNv2 论文在这三个 stage 的所有 bottleneck 中使用 modulated
    deformable convolution，layer1（conv2_x）仍保留普通卷积。
    """
    stage_set = set(stages)
    if not stage_set or not stage_set <= {1, 2, 3, 4}:
        raise ValueError("stages must be a non-empty subset of {1, 2, 3, 4}")

    for stage_index in sorted(stage_set):
        stage = getattr(model, f"layer{stage_index}")
        for block in stage:
            conv = getattr(block, "conv2", None)
            if not isinstance(conv, nn.Conv2d) or conv.kernel_size != (3, 3):
                raise TypeError("DCNv2 conversion requires ResNet Bottleneck blocks")
            block.conv2 = ModulatedDeformConv2d.from_conv2d(
                conv, deformable_groups=deformable_groups
            )
    return model


def dcnv2_resnet50(
    *, deformable_groups: int = 1, **kwargs: object
) -> ResNet:
    """构造 DCNv2 ResNet-50 分类网络。"""
    return convert_resnet_to_dcnv2(
        resnet50(**kwargs), deformable_groups=deformable_groups
    )


def dcnv2_resnet101(
    *, deformable_groups: int = 1, **kwargs: object
) -> ResNet:
    """构造 DCNv2 ResNet-101 分类网络。"""
    return convert_resnet_to_dcnv2(
        resnet101(**kwargs), deformable_groups=deformable_groups
    )


def load_regular_resnet_weights(
    model: ResNet, state_dict: Mapping[str, Tensor]
) -> None:
    """迁移普通 ResNet 权重，同时保持新增 offset/mask 分支为零初始化。

    DCNv2 主卷积仍使用 ``conv2.weight`` 这个参数名，所以普通
    torchvision ResNet 的主干权重可以直接对齐。
    """
    incompatible = model.load_state_dict(state_dict, strict=False)
    invalid_missing = [
        key for key in incompatible.missing_keys if ".offset_mask." not in key
    ]
    if incompatible.unexpected_keys or invalid_missing:
        raise RuntimeError(
            "incompatible regular ResNet checkpoint: "
            f"missing={invalid_missing}, unexpected={incompatible.unexpected_keys}"
        )
    for module in model.modules():
        if isinstance(module, ModulatedDeformConv2d):
            module.reset_dynamic_parameters()


def dcnv2_parameter_groups(
    model: nn.Module,
    base_lr: float,
    *,
    dynamic_lr_multiplier: float = 0.1,
) -> list[dict[str, object]]:
    """构造优化器参数组：offset/mask 预测层使用论文规定的 0.1 倍 LR。"""
    if base_lr <= 0 or dynamic_lr_multiplier <= 0:
        raise ValueError("learning rates must be positive")
    regular: list[nn.Parameter] = []
    dynamic: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (dynamic if ".offset_mask." in name else regular).append(parameter)
    return [
        {"params": regular, "lr": base_lr},
        {"params": dynamic, "lr": base_lr * dynamic_lr_multiplier},
    ]


MODEL_FACTORIES: dict[str, Callable[..., ResNet]] = {
    "dcnv2_resnet50": dcnv2_resnet50,
    "dcnv2_resnet101": dcnv2_resnet101,
    "resnet18": resnet18,
    "resnet34": resnet34,
    "resnet50": resnet50,
    "resnet101": resnet101,
    "resnet152": resnet152,
    "resnext50_32x4d": resnext50_32x4d,
    "resnext101_32x8d": resnext101_32x8d,
    "wide_resnet50_2": wide_resnet50_2,
    "wide_resnet101_2": wide_resnet101_2,
}


def choose_device(requested: str) -> torch.device:
    """解析设备参数；auto 模式下优先使用 CUDA。"""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return device


def count_parameters(model: nn.Module) -> int:
    """统计模型的全部可训练及不可训练 Parameter 元素数量。"""
    return sum(parameter.numel() for parameter in model.parameters())


def run_structure_self_test(device: torch.device) -> None:
    """验证结构替换、论文初始化、前向形状和参数量。"""
    expected_counts = {
        "dcnv2_resnet50": 26_428_295,
        "dcnv2_resnet101": 46_478_418,
        "resnet18": 11_689_512,
        "resnet34": 21_797_672,
        "resnet50": 25_557_032,
        "resnet101": 44_549_160,
        "resnet152": 60_192_808,
    }

    # 独立 block 的 projection shortcut 形状测试。
    with torch.inference_mode():
        basic = BasicBlock(64, 128, stride=2).to(device).eval()
        basic_output = basic(torch.randn(2, 64, 16, 16, device=device))
        assert tuple(basic_output.shape) == (2, 128, 8, 8)

        bottleneck = Bottleneck(64, 64).to(device).eval()
        bottleneck_output = bottleneck(torch.randn(2, 64, 16, 16, device=device))
        assert tuple(bottleneck_output.shape) == (2, 256, 16, 16)

    # 参数量能同时检查 block 数量、通道数、projection 和分类头是否正确。
    for name, expected in expected_counts.items():
        model = MODEL_FACTORIES[name]()
        actual = count_parameters(model)
        assert actual == expected, f"{name}: expected {expected}, got {actual}"

    # ResNet-50 中 layer2/3/4 共有 4+6+3=13 个 bottleneck，应全部替换。
    dcn_model = dcnv2_resnet50(num_classes=10).to(device).eval()
    assert isinstance(dcn_model.layer1[0].conv2, nn.Conv2d)
    replaced = [
        block.conv2
        for stage in (dcn_model.layer2, dcn_model.layer3, dcn_model.layer4)
        for block in stage
    ]
    assert len(replaced) == 13
    assert all(isinstance(layer, ModulatedDeformConv2d) for layer in replaced)

    # 单层数值自检：零初始化使 offset=0、mask=0.5，所以无 bias 时
    # 初始输出应严格等于同权重普通卷积输出的 0.5 倍。
    layer = ModulatedDeformConv2d(4, 6, 3, padding=1, bias=False).to(device)
    sample = torch.randn(2, 4, 9, 9, device=device)
    with torch.inference_mode():
        output, offset, mask = layer(sample, return_aux=True)
        expected = nn.functional.conv2d(sample, layer.weight, padding=1) * 0.5
    torch.testing.assert_close(output, expected, atol=2e-5, rtol=2e-5)
    assert torch.count_nonzero(offset).item() == 0
    torch.testing.assert_close(mask, torch.full_like(mask, 0.5))

    print("structure self-test: passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_FACTORIES, default="dcnv2_resnet50")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument(
        "--paper-v1",
        action="store_true",
        help="Bottleneck 使用原论文 v1 的 stride 位置",
    )
    parser.add_argument(
        "--backward",
        action="store_true",
        help="额外执行一次 CrossEntropyLoss 反向传播",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="检查 block 形状和标准模型参数量",
    )
    args = parser.parse_args()

    if args.batch_size <= 0 or args.image_size <= 0 or args.num_classes <= 0:
        parser.error("batch-size, image-size and num-classes must be positive")

    torch.manual_seed(42)
    device = choose_device(args.device)

    if args.self_test:
        run_structure_self_test(device)

    # 构造可直接训练的完整网络，而不是只运行一个 block。
    model = MODEL_FACTORIES[args.model](
        num_classes=args.num_classes,
        stride_in_1x1=args.paper_v1,
    ).to(device)
    model.eval()

    # 使用随机图像验证完整 stem -> layer1..4 -> head 前向路径。
    images = torch.randn(
        args.batch_size,
        3,
        args.image_size,
        args.image_size,
        device=device,
    )
    with torch.inference_mode():
        features = model.forward_features(images)
        logits = model.forward_head(features)

    expected_logits = (args.batch_size, args.num_classes)
    assert tuple(logits.shape) == expected_logits

    print(f"model: {args.model}")
    print(f"device: {device}")
    print(f"input shape: {tuple(images.shape)}")
    print(f"feature shape: {tuple(features.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"parameters: {count_parameters(model):,}")
    print(f"bottleneck stride: {'v1 (1x1)' if args.paper_v1 else 'v1.5 (3x3)'}")

    if args.backward:
        # 切换训练模式并重新前向，确保 BatchNorm 和梯度路径也能正常工作。
        model.train()
        train_images = images.detach().requires_grad_(True)
        targets = torch.randint(0, args.num_classes, (args.batch_size,), device=device)
        train_logits = model(train_images)
        loss = nn.CrossEntropyLoss()(train_logits, targets)
        loss.backward()

        assert train_images.grad is not None
        assert torch.isfinite(train_images.grad).all()
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        print(f"backward loss: {loss.item():.6f}")
        print("backward check: passed")


if __name__ == "__main__":
    main()
