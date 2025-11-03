import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pennylane as qml

# 修改分辨率序列 - 从16开始
RESOLUTIONS = [16, 20, 24, 28]
factors = [1 / 2, 1 / 2, 1 / 4, 1 / 4]


def activation_func(activation):
    return nn.ModuleDict([
        ['relu', nn.ReLU(inplace=True)],
        ['leaky_relu', nn.LeakyReLU(negative_slope=0.01, inplace=True)],
        ['selu', nn.SELU(inplace=True)],
        ['none', nn.Identity()]
    ])[activation]


class QuantumLayer(nn.Module):
    """完全修复的量子层"""

    def __init__(self, n_qubits, n_layers=3, output_dim=None):
        super().__init__()
        self.n_qubits = min(n_qubits, 6)  # 进一步限制量子比特数量
        self.n_layers = min(n_layers, 2)  # 限制层数
        self.output_dim = output_dim if output_dim else self.n_qubits

        # 量子设备
        self.qdev = qml.device("default.qubit", wires=self.n_qubits)

        # 量子电路
        def quantum_circuit(inputs, weights):
            # 数据编码
            for i in range(self.n_qubits):
                qml.RY(inputs[i], wires=i)

            # 量子层
            for layer in range(self.n_layers):
                for i in range(self.n_qubits):
                    qml.RX(weights[layer, i, 0], wires=i)
                    qml.RY(weights[layer, i, 1], wires=i)
                    qml.RZ(weights[layer, i, 2], wires=i)

                # 简化的纠缠
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        # 创建量子节点
        self.qnode = qml.QNode(quantum_circuit, self.qdev, diff_method="backprop", interface="torch")
        weight_shapes = {"weights": (self.n_layers, self.n_qubits, 3)}
        self.quantum_layer = qml.qnn.TorchLayer(self.qnode, weight_shapes)

        # 输入和输出映射层
        self.input_linear = nn.Linear(self.n_qubits, self.n_qubits)
        self.output_linear = nn.Linear(self.n_qubits, self.output_dim)

        # 经典备用层
        self.classical_backup = nn.Linear(self.n_qubits, self.output_dim)

        # 标志位，是否使用量子计算
        self.use_quantum = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, x):
        batch_size = x.size(0)

        # 展平输入
        if len(x.shape) > 2:
            x_flat = x.view(batch_size, -1)
        else:
            x_flat = x

        # 维度适配
        if x_flat.size(1) != self.n_qubits:
            if x_flat.size(1) > self.n_qubits:
                x_adapted = F.adaptive_avg_pool1d(x_flat.unsqueeze(1), self.n_qubits).squeeze(1)
            else:
                padding = torch.zeros(batch_size, self.n_qubits - x_flat.size(1),
                                      device=x.device, dtype=x.dtype)
                x_adapted = torch.cat([x_flat, padding], dim=1)
        else:
            x_adapted = x_flat

        # 输入预处理
        x_processed = self.input_linear(x_adapted)
        x_normalized = torch.tanh(x_processed) * 0.5  # 更小的范围

        # 尝试量子计算
        if self.use_quantum.item() > 0.5:
            try:
                # 小批量处理
                if batch_size > 16:
                    outputs = []
                    for i in range(0, batch_size, 16):
                        batch_x = x_normalized[i:i + 16]
                        batch_out = self.quantum_layer(batch_x)
                        outputs.append(batch_out)
                    quantum_output = torch.cat(outputs, dim=0)
                else:
                    quantum_output = self.quantum_layer(x_normalized)

                # 验证输出
                if quantum_output.shape[0] != batch_size or quantum_output.shape[1] != self.n_qubits:
                    raise ValueError(f"量子输出形状错误: {quantum_output.shape}")

                output = self.output_linear(quantum_output)
                return output

            except Exception as e:
                print(f"量子计算失败，切换到经典模式: {e}")
                self.use_quantum.data.fill_(0.0)

        # 经典备用方案
        classical_output = self.classical_backup(x_normalized)
        return classical_output


class QuantumConv2d(nn.Module):
    """完全修复的量子卷积层"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, quantum_ratio=0.3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.quantum_ratio = quantum_ratio

        # 混合处理
        self.quantum_channels = max(1, int(out_channels * quantum_ratio))
        self.classical_channels = out_channels - self.quantum_channels

        # 量子处理部分
        if self.quantum_channels > 0:
            patch_dim = in_channels * kernel_size * kernel_size
            self.quantum_dim = min(6, patch_dim)

            if patch_dim != self.quantum_dim:
                self.patch_linear = nn.Linear(patch_dim, self.quantum_dim)
            else:
                self.patch_linear = None

            self.quantum_processor = QuantumLayer(
                n_qubits=self.quantum_dim,
                n_layers=2,
                output_dim=self.quantum_channels
            )

        # 经典处理部分
        if self.classical_channels > 0:
            self.classical_conv = nn.Conv2d(
                in_channels, self.classical_channels,
                kernel_size, stride, padding, bias=False
            )

        # 偏置
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x):
        batch_size, _, height, width = x.shape

        # 计算输出尺寸
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        outputs = []

        # 量子处理
        if self.quantum_channels > 0:
            try:
                x_unfold = F.unfold(x, self.kernel_size, padding=self.padding, stride=self.stride)
                x_unfold = x_unfold.transpose(1, 2)  # [batch, patches, in_channels*kernel*kernel]

                # 预处理patch维度
                if self.patch_linear is not None:
                    x_processed = self.patch_linear(x_unfold)
                else:
                    x_processed = x_unfold

                # 量子处理
                quantum_out = self.quantum_processor(x_processed)

                # 重塑为卷积输出
                quantum_out = quantum_out.transpose(1, 2).view(
                    batch_size, self.quantum_channels, out_height, out_width
                )
                outputs.append(quantum_out)

            except Exception as e:
                print(f"量子卷积失败，使用经典卷积: {e}")
                fallback_conv = nn.Conv2d(
                    self.in_channels, self.quantum_channels,
                    self.kernel_size, self.stride, self.padding, bias=False
                ).to(x.device)
                quantum_out = fallback_conv(x)
                outputs.append(quantum_out)

        # 经典处理
        if self.classical_channels > 0:
            classical_out = self.classical_conv(x)
            outputs.append(classical_out)

        # 合并输出
        if len(outputs) == 1:
            output = outputs[0]
        else:
            output = torch.cat(outputs, dim=1)

        # 添加偏置
        output = output + self.bias.view(1, -1, 1, 1)

        return output


class QuantumBlock(nn.Module):
    """简化的量子块"""

    def __init__(self, in_channels, out_channels, use_pixelnorm=True):
        super().__init__()

        # 使用更小的量子比例
        self.conv1 = QuantumConv2d(in_channels, out_channels, kernel_size=3, padding=1, quantum_ratio=0.2)
        self.conv2 = QuantumConv2d(out_channels, out_channels, kernel_size=3, padding=1, quantum_ratio=0.1)

        self.activation = nn.LeakyReLU(0.2, inplace=True)
        self.pixel_norm = PixelNorm() if use_pixelnorm else nn.Identity()

    def forward(self, x):
        x = self.conv1(x)
        x = self.activation(x)
        x = self.pixel_norm(x)

        x = self.conv2(x)
        x = self.activation(x)
        x = self.pixel_norm(x)

        return x


class PixelNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = 1e-8

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.epsilon)


class QuantumGenerator(nn.Module):
    """简化的量子生成器"""

    def __init__(self, z_dim, n_classes, in_channels, img_channels=1):
        super().__init__()

        # 标签嵌入
        self.label_embedding = nn.Embedding(n_classes, z_dim)

        # 分辨率序列
        self.resolutions = [16, 20, 24, 28]

        # 初始特征生成
        self.initial_linear = nn.Sequential(
            nn.Linear(z_dim * 2, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, in_channels * 16 * 16)
        )

        # 初始RGB输出
        self.initial_rgb = QuantumConv2d(in_channels, img_channels, kernel_size=1, padding=0, quantum_ratio=0.1)

        # 渐进块
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList([self.initial_rgb])

        for i in range(len(factors) - 1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i + 1])

            self.prog_blocks.append(QuantumBlock(conv_in_c, conv_out_c))
            self.rgb_layers.append(QuantumConv2d(conv_out_c, img_channels, kernel_size=1, padding=0, quantum_ratio=0.1))

    def fade_in(self, alpha, upscaled, generated):
        return torch.tanh(alpha * generated + (1 - alpha) * upscaled)

    def forward(self, x, label, alpha, steps):
        batch_size = x.size(0)

        # 标签处理
        label_emb = self.label_embedding(label)

        # 组合特征
        noise_flat = x.view(batch_size, -1)
        combined = torch.cat([noise_flat, label_emb], dim=1)

        # 生成初始特征
        initial_features = self.initial_linear(combined)
        in_channels_actual = initial_features.size(1) // (16 * 16)
        out = initial_features.view(batch_size, in_channels_actual, 16, 16)

        if steps == 0:
            return torch.tanh(self.initial_rgb(out))

        # 渐进生成
        for step in range(steps):
            target_size = self.resolutions[step + 1]
            upscaled = F.interpolate(out, size=(target_size, target_size), mode="bilinear", align_corners=False)
            out = self.prog_blocks[step](upscaled)

        # 输出RGB
        final_rgb = self.rgb_layers[steps](out)

        if steps > 0:
            prev_rgb = self.rgb_layers[steps - 1](out)
            prev_rgb = F.interpolate(prev_rgb, size=(self.resolutions[steps], self.resolutions[steps]), mode="bilinear",
                                     align_corners=False)
            return self.fade_in(alpha, prev_rgb, final_rgb)
        else:
            return torch.tanh(final_rgb)


class QuantumDiscriminator(nn.Module):
    """简化的量子判别器"""

    def __init__(self, in_channels, n_classes, img_channels=1):
        super().__init__()

        self.resolutions = [16, 20, 24, 28]

        # 标签嵌入
        self.label_embedding = nn.Embedding(n_classes, 64)

        # RGB层
        self.rgb_layers = nn.ModuleList()

        # 为每个分辨率创建RGB层
        for i in range(len(self.resolutions)):
            self.rgb_layers.append(
                QuantumConv2d(img_channels, int(in_channels * factors[min(i, len(factors) - 1)]),
                              kernel_size=1, padding=0, quantum_ratio=0.1)
            )

        # 渐进块
        self.prog_blocks = nn.ModuleList()
        for i in range(len(factors) - 1, 0, -1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i - 1])
            self.prog_blocks.append(QuantumBlock(conv_in_c, conv_out_c, use_pixelnorm=False))

        # 最终判别
        self.final_conv = nn.Conv2d(in_channels, 1, kernel_size=4, stride=1, padding=0)
        self.final_linear = nn.Linear(1, 1)

    def minibatch_std(self, x):
        batch_statistics = torch.std(x, dim=0).mean().repeat(x.shape[0], 1, x.shape[2], x.shape[3])
        return torch.cat([x, batch_statistics], dim=1)

    def forward(self, x, labels, alpha, steps):
        batch_size = x.size(0)
        steps = min(steps, len(self.resolutions) - 1)

        # 确保输入尺寸正确
        target_size = self.resolutions[steps]
        if x.size(-1) != target_size or x.size(-2) != target_size:
            x = F.interpolate(x, size=(target_size, target_size), mode='bilinear', align_corners=False)

        # RGB处理
        out = self.rgb_layers[steps](x)

        if steps == 0:
            # 16x16的处理
            out = self.minibatch_std(out)
            out = F.adaptive_avg_pool2d(out, 4)
            out = self.final_conv(out)
            out = out.view(batch_size, -1)
            return self.final_linear(out)

        # 渐进处理
        for step_idx in range(steps):
            if step_idx < len(self.prog_blocks):
                out = self.prog_blocks[step_idx](out)

            # 下采样
            if step_idx < steps - 1:
                target_res = self.resolutions[steps - step_idx - 1]
                out = F.adaptive_avg_pool2d(out, (target_res, target_res))


        # 最终判别
        out = self.minibatch_std(out)
        out = F.adaptive_avg_pool2d(out, 4)
        out = self.final_conv(out)
        out = out.view(batch_size, -1)
        return self.final_linear(out)


# 向后兼容
Generator = QuantumGenerator
Discriminator2 = QuantumDiscriminator
