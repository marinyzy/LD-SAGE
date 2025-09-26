import torch
import torch.nn as nn
import torch.nn.functional as F
from .MSAttention import Attention

class RPReLU(nn.Module):
    def __init__(self, in_channels):
        super(RPReLU, self).__init__()
        self.gamma = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(self.gamma * x + self.beta)

class LearnableBias(nn.Module):
    def __init__(self, out_channels):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1, out_channels, 1, 1))

    def forward(self, x):
        return x + self.bias

class MSGDC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(MSGDC, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2

        # 可学习的扩张率参数
        self.dilation1 = nn.Parameter(torch.tensor(1.0))
        self.dilation2 = nn.Parameter(torch.tensor(3.0))
        self.dilation3 = nn.Parameter(torch.tensor(5.0))

        # 三个并行卷积分支
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, groups=4)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding*3, groups=4)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding*5, groups=4)

        # 注意力模块
        self.attn1 = Attention(dim=in_channels, num_heads=8, bias=True)
        self.attn2 = Attention(dim=in_channels, num_heads=8, bias=True)
        self.attn3 = Attention(dim=in_channels, num_heads=8, bias=True)

        # 动态权重门控机制
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, 3, kernel_size=1),
            nn.Softmax(dim=1)
        )

        # 激活函数和归一化
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.lrelu = RPReLU(out_channels)
        self.bias1 = LearnableBias(out_channels)
        self.bias2 = LearnableBias(out_channels)
        self.bias3 = LearnableBias(out_channels)

        # 输出投影
        self.output_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.output_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # 动态调整扩张率，确保在合理范围
        dilation1 = torch.clamp(torch.round(self.dilation1), min=1, max=7).int().item()
        dilation2 = torch.clamp(torch.round(self.dilation2), min=1, max=7).int().item()
        dilation3 = torch.clamp(torch.round(self.dilation3), min=1, max=7).int().item()

        # 动态计算每个分支的padding以保持相同输出尺寸
        pad1 = (self.kernel_size // 2) * dilation1
        pad2 = (self.kernel_size // 2) * dilation2
        pad3 = (self.kernel_size // 2) * dilation3

        # 分支1：小扩张率
        x1 = F.conv2d(x, self.conv1.weight, self.conv1.bias, padding=pad1, dilation=dilation1, groups=4)
        x1 = self.bn1(x1)
        x1 = self.bias1(x1)
        x1 = self.lrelu(x1)
        x1 = self.attn1(x1)

        # 分支2：中扩张率
        x2 = F.conv2d(x, self.conv2.weight, self.conv2.bias, padding=pad2, dilation=dilation2, groups=4)
        x2 = self.bn2(x2)
        x2 = self.bias2(x2)
        x2 = self.lrelu(x2)
        x2 = self.attn2(x2)

        # 分支3：大扩张率
        x3 = F.conv2d(x, self.conv3.weight, self.conv3.bias, padding=pad3, dilation=dilation3, groups=4)
        x3 = self.bn3(x3)
        x3 = self.bias3(x3)
        x3 = self.lrelu(x3)
        x3 = self.attn3(x3)

        # 门控机制计算动态权重
        concat = torch.cat([x1, x2, x3], dim=1)
        weights = self.gate(concat)
        B, _, H, W = weights.shape
        weights = weights.view(B, 3)

        # 应用权重融合分支
        x1 = x1 * weights[:, 0].view(B, 1, 1, 1)
        x2 = x2 * weights[:, 1].view(B, 1, 1, 1)
        x3 = x3 * weights[:, 2].view(B, 1, 1, 1)
        out = x1 + x2 + x3

        # 输出投影和残差连接
        out = self.output_conv(out)
        out = self.output_bn(out)
        if self.in_channels == self.out_channels:
            out += x

        return out

