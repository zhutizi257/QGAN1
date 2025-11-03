import os
import argparse
import json
import csv
import math
import sys
import datetime

# 添加这行来抑制 macOS 的 malloc 警告
os.environ['MallocStackLogging'] = '0'

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torchvision.utils import save_image
from tqdm import tqdm
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
import torch.nn.functional as F


import pennylane as qml
from scipy.linalg import sqrtm
import warnings

warnings.filterwarnings('ignore')

# 修改分辨率序列和factors
RESOLUTIONS = [8, 12, 16, 20, 24, 28]  # 从8开始
factors = [1, 1, 1/2, 1/2, 1/4, 1/4]  # 对应6个分辨率的5个渐进步骤


def activation_func(activation):
    return nn.ModuleDict([
        ['relu', nn.ReLU(inplace=True)],
        ['leaky_relu', nn.LeakyReLU(negative_slope=0.01, inplace=True)],
        ['selu', nn.SELU(inplace=True)],
        ['none', nn.Identity()]
    ])[activation]


class WSConv2d(nn.Module):
    """Weight-Scaled Convolution"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, gain=2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.scale = (gain / (in_channels * kernel_size ** 2)) ** 0.5
        self.bias = self.conv.bias
        self.conv.bias = None

        nn.init.normal_(self.conv.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return self.conv(x * self.scale) + self.bias.view(1, -1, 1, 1)


class PixelNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = 1e-8

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.epsilon)


class QuantumLayer(nn.Module):
    def __init__(self, in_features, spectrum_layer):
        super().__init__()
        self.in_features = in_features
        self.n_layer = spectrum_layer

        def _circuit(inputs, weights1, weights2):
            # 输入归一化
            inputs = inputs / (torch.norm(inputs, dim=-1, keepdim=True) + 1e-8)

            for i in range(self.n_layer):
                qml.StronglyEntanglingLayers(weights1[i], wires=range(self.in_features), imprimitive=qml.ops.CZ)
                for j in range(self.in_features):
                    angle = torch.clamp(inputs[j], -np.pi, np.pi)
                    qml.RZ(angle, wires=j)

            qml.StronglyEntanglingLayers(weights2, wires=range(self.in_features), imprimitive=qml.ops.CZ)

            res = []
            for i in range(self.in_features):
                res.append(qml.expval(qml.PauliZ(i)))
            return res

        torch_device = qml.device('default.qubit', wires=in_features)
        weight_shape = {"weights1": (self.n_layer, 2, in_features, 3), "weights2": (2, in_features, 3)}

        self.qnode = qml.QNode(_circuit, torch_device, diff_method="backprop", interface="torch")
        self.qnn = qml.qnn.TorchLayer(self.qnode, weight_shape)

    def forward(self, x):
        original_shape = list(x.shape[0:-1]) + [-1]
        if len(original_shape) > 2:
            x = x.reshape((-1, self.in_features))

        try:
            out = self.qnn(x)
        except Exception as e:
            print(f"Quantum computation failed: {e}, using identity")
            out = x  # fallback to identity

        return out.reshape(original_shape)


class QuantumEnhancedConv(nn.Module):
    """量子增强卷积层 - 优化版本"""

    def __init__(self, in_channels, out_channels, kernel_size=3, use_quantum=True, quantum_ratio=0.25,
                 quantum_weight=0.1):
        super().__init__()
        self.use_quantum = use_quantum
        self.quantum_weight = quantum_weight
        self.conv = WSConv2d(in_channels, out_channels, kernel_size, padding=1)

        if use_quantum and out_channels >= 4:  # 只在通道数够的时候使用量子层
            self.quantum_channels = max(2, min(4, int(out_channels * quantum_ratio)))
            self.quantum_layer = QuantumLayer(self.quantum_channels, 2)

            # 通道选择和恢复
            self.channel_selector = nn.Conv2d(out_channels, self.quantum_channels, 1, bias=False)
            self.channel_restorer = nn.Conv2d(self.quantum_channels, out_channels, 1, bias=False)

            # 空间处理
            self.spatial_compress = nn.AdaptiveAvgPool2d(1)

            # 初始化
            nn.init.xavier_uniform_(self.channel_selector.weight)
            nn.init.xavier_uniform_(self.channel_restorer.weight)
        else:
            self.use_quantum = False

    def forward(self, x):
        out = self.conv(x)

        if self.use_quantum:
            b, c, h, w = out.shape

            # 选择通道进行量子处理
            quantum_part = self.channel_selector(out)  # [b, quantum_channels, h, w]

            # 空间压缩：每个通道取全局平均
            compressed = self.spatial_compress(quantum_part).squeeze(-1).squeeze(-1)  # [b, quantum_channels]

            # 量子处理
            quantum_enhanced = self.quantum_layer(compressed)  # [b, quantum_channels]

            # 恢复空间维度
            expanded = quantum_enhanced.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)

            # 通道恢复
            quantum_contribution = self.channel_restorer(expanded)

            # 残差连接
            out = out + self.quantum_weight * quantum_contribution

        return out


class ConvBlock(nn.Module):
    """使用量子增强的ConvBlock"""

    def __init__(self, in_channels, out_channels, use_pixelnorm=True, use_quantum=True, quantum_config=None):
        super().__init__()

        # 根据配置决定是否使用量子层
        if quantum_config is None:
            quantum_config = {'conv1': use_quantum, 'conv2': use_quantum}

        self.conv1 = QuantumEnhancedConv(in_channels, out_channels, use_quantum=quantum_config.get('conv1', False))
        self.conv2 = QuantumEnhancedConv(out_channels, out_channels, use_quantum=quantum_config.get('conv2', False))

        self.leaky = nn.LeakyReLU(0.2)
        self.pn = PixelNorm()
        self.use_pn = use_pixelnorm

    def forward(self, x):
        x = self.leaky(self.conv1(x))
        if self.use_pn:
            x = self.pn(x)
        x = self.leaky(self.conv2(x))
        if self.use_pn:
            x = self.pn(x)
        return x


class Generator(nn.Module):
    def __init__(self, z_dim, n_classes, in_channels, img_channels=1, quantum_config=None):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, z_dim)

        # 新的分辨率序列
        self.resolutions = [8, 12, 16, 20, 24, 28]

        # 修改初始层：直接生成8x8
        self.initial = nn.Sequential(
            PixelNorm(),
            nn.ConvTranspose2d(z_dim * 2, in_channels * 2, 4, 1, 0),  # -> 4x4
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(in_channels * 2, in_channels, 4, 2, 1),  # -> 8x8
            nn.LeakyReLU(0.2),
            QuantumEnhancedConv(in_channels, in_channels, kernel_size=3, use_quantum=True),
            nn.LeakyReLU(0.2),
            PixelNorm()
        )
        self.initial_rgb = WSConv2d(in_channels, img_channels, kernel_size=1, padding=0)

        # 量子配置 - 现在有6个步骤(0-5)
        if quantum_config is None:
            self.quantum_config = {
                0: {'conv1': True, 'conv2': True},  # 8x8 - 启用量子层
                1: {'conv1': True, 'conv2': False},  # 12x12 - 部分启用
                2: {'conv1': False, 'conv2': False},  # 16x16 - 关闭
                3: {'conv1': False, 'conv2': False},  # 20x20 - 关闭
                4: {'conv1': False, 'conv2': False},  # 24x24 - 关闭
                5: {'conv1': False, 'conv2': False},  # 28x28 - 关闭
            }
        else:
            self.quantum_config = quantum_config

        # 创建progressive块 - 现在有5个渐进步骤
        self.prog_blocks, self.rgb_layers = nn.ModuleList(), nn.ModuleList([self.initial_rgb])

        for i in range(len(factors) - 1):  # 5个progressive步骤
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i + 1])

            step_quantum_config = self.quantum_config.get(i + 1, {'conv1': False, 'conv2': False})

            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c, quantum_config=step_quantum_config))
            self.rgb_layers.append(WSConv2d(conv_out_c, img_channels, kernel_size=1, padding=0))

            print(f"Progressive block {i}: {conv_in_c} -> {conv_out_c}, quantum: {step_quantum_config}")

    def fade_in(self, alpha, upscaled, generated):
        return torch.tanh(alpha * generated + (1 - alpha) * upscaled)

    def forward(self, x, label, alpha, steps):
        # 噪声和标签拼接
        label_embedding = self.label_emb(label).unsqueeze(2).unsqueeze(3)
        x = torch.cat([x, label_embedding], dim=1)

        out = self.initial(x)  # 直接生成8x8

        if steps == 0:
            return self.initial_rgb(out)

        # Progressive步骤
        prev_out = out

        for step in range(steps):
            target_size = self.resolutions[step + 1]
            upscaled = F.interpolate(out, size=(target_size, target_size), mode="nearest")
            out = self.prog_blocks[step](upscaled)

        # 输出RGB
        current_size = self.resolutions[steps]

        if steps > 0:
            prev_upscaled = F.interpolate(prev_out, size=(current_size, current_size), mode="nearest")
            final_upscaled = self.rgb_layers[steps - 1](prev_upscaled)
        else:
            final_upscaled = self.rgb_layers[0](out)

        final_out = self.rgb_layers[steps](out)
        return self.fade_in(alpha, final_upscaled, final_out)

class Discriminator2(nn.Module):
    def __init__(self, in_channels, n_classes, img_channels=1, quantum_config=None):
        super().__init__()
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList()
        self.embeddings = nn.ModuleList()
        self.leaky = nn.LeakyReLU(0.2)

        # 新的分辨率序列
        self.resolutions = [8, 12, 16, 20, 24, 28]

        # 判别器量子配置 - 通常不使用量子层
        if quantum_config is None:
            self.quantum_config = {
                0: {'conv1': False, 'conv2': False},  # 8x8
                1: {'conv1': False, 'conv2': False},  # 12x12
                2: {'conv1': False, 'conv2': False},  # 16x16
                3: {'conv1': False, 'conv2': False},  # 20x20
                4: {'conv1': False, 'conv2': False},  # 24x24
                5: {'conv1': False, 'conv2': False},  # 28x28
            }
        else:
            self.quantum_config = quantum_config

        # 创建embedding
        for res in self.resolutions:
            self.embeddings.append(nn.Embedding(n_classes, res * res))

        # 创建progressive块 (从高分辨率到低分辨率)
        for i in range(len(factors) - 1, 0, -1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i - 1])

            step_quantum_config = self.quantum_config.get(i, {'conv1': False, 'conv2': False})

            self.prog_blocks.append(
                ConvBlock(conv_in_c, conv_out_c, use_pixelnorm=False, quantum_config=step_quantum_config))
            self.rgb_layers.append(WSConv2d(img_channels + 1, conv_in_c, kernel_size=1, padding=0))

        # 最小分辨率(8x8)的RGB层
        self.initial_rgb = WSConv2d(img_channels + 1, in_channels, kernel_size=1, padding=0)
        self.rgb_layers.append(self.initial_rgb)

        # 自适应池化层
        self.adaptive_pools = nn.ModuleDict()
        for i in range(len(self.resolutions) - 1):
            from_size = self.resolutions[-(i + 1)]
            to_size = self.resolutions[-(i + 2)]
            key = f'{from_size}_to_{to_size}'
            self.adaptive_pools[key] = nn.AdaptiveAvgPool2d((to_size, to_size))
            print(f"Discriminator: Created pool {key}")

        # 最终处理块 - 处理8x8 -> 1x1
        self.final_block = nn.Sequential(
            WSConv2d(in_channels + 1, in_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=4, stride=2, padding=1),  # 8x8 -> 4x4
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=4, padding=0, stride=1),  # 4x4 -> 1x1
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, 1, kernel_size=1, padding=0)
        )

    def get_pooling_layer(self, from_size, to_size):
        key = f'{from_size}_to_{to_size}'
        if key in self.adaptive_pools:
            return self.adaptive_pools[key]
        else:
            return nn.AdaptiveAvgPool2d((to_size, to_size))

    def fade_in(self, alpha, downscaled, out):
        return alpha * out + (1 - alpha) * downscaled

    def minibatch_std(self, x):
        batch_statistics = torch.std(x, dim=0).mean().repeat(x.shape[0], 1, x.shape[2], x.shape[3])
        return torch.cat([x, batch_statistics], dim=1)

    def forward(self, x, labels, alpha, steps):
        steps = min(steps, len(self.resolutions) - 1)

        # 嵌入标签
        embeddings = self.embeddings[steps](labels)
        res = self.resolutions[steps]
        embeddings = embeddings.view(labels.size(0), 1, res, res)

        # 确保输入尺寸正确
        if x.size(-1) != res or x.size(-2) != res:
            x = F.interpolate(x, size=(res, res), mode='bilinear', align_corners=False)

        x = torch.cat([x, embeddings], dim=1)

        # RGB处理
        cur_step = len(self.prog_blocks) - steps
        cur_step = min(cur_step, len(self.rgb_layers) - 1)
        cur_step = max(cur_step, 0)

        out = self.leaky(self.rgb_layers[cur_step](x))

        if steps == 0:  # 8x8
            out = self.minibatch_std(out)
            out = self.final_block(out).view(out.size(0), -1)
            return out

        # Progressive处理
        current_res = self.resolutions[steps]
        next_res = self.resolutions[steps - 1]

        if cur_step < len(self.prog_blocks):
            out = self.prog_blocks[cur_step](out)

        pool_layer = self.get_pooling_layer(current_res, next_res)
        out = pool_layer(out)

        skip_rgb_idx = min(cur_step + 1, len(self.rgb_layers) - 1)
        downscaled_input = pool_layer(x)
        downscaled = self.leaky(self.rgb_layers[skip_rgb_idx](downscaled_input))

        out = self.fade_in(alpha, downscaled, out)

        # 处理剩余块
        remaining_steps = steps - 1
        current_block_idx = cur_step + 1

        while remaining_steps > 0 and current_block_idx < len(self.prog_blocks):
            out = self.prog_blocks[current_block_idx](out)

            if remaining_steps > 1:
                current_res_idx = remaining_steps - 1
                if current_res_idx > 0:
                    from_res = self.resolutions[current_res_idx]
                    to_res = self.resolutions[current_res_idx - 1]
                    pool_layer = self.get_pooling_layer(from_res, to_res)
                    out = pool_layer(out)

            remaining_steps -= 1
            current_block_idx += 1

        out = self.minibatch_std(out)
        out = self.final_block(out).view(out.size(0), -1)
        return out







































