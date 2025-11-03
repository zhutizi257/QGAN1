import pennylane as qml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 新的 factors (9个分辨率)
factors = [1, 1, 1, 1, 1/2, 1/2, 1/2, 1/4, 1/4]  # 对应 4, 6, 8, 10, 12, 16, 20, 24, 28
# factors = [1, 1, 1, 1/2, 1/2, 1/4, 1/4]  # 对应 4, 8, 12, 16, 20, 24, 28


def activation_func(activation):
    """
    根据字符串选择激活函数
    relu, leaky_relu, selu，或 none（Identity）
    """
    return nn.ModuleDict([
        ['relu', nn.ReLU(inplace=True)],
        ['leaky_relu', nn.LeakyReLU(negative_slope=0.01, inplace=True)],
        ['selu', nn.SELU(inplace=True)],
        ['none', nn.Identity()]
    ])[activation]

class Dense_block(nn.Module):
    """
    完整的全连接-归一化（可选）-激活构件
    """
    def __init__(self, input_dim, output_dim, activation, normalization=True):
        super().__init__()
        self.normalization = normalization
        self.dense = nn.Linear(input_dim, output_dim)
        if self.normalization:
            self.norm = nn.BatchNorm1d(output_dim)
        self.activate = activation_func(activation)

    def forward(self, x):
        x = self.dense(x)
        if self.normalization:
            x = self.norm(x)
        x = self.activate(x)
        return x

class WSConv2d(nn.Module):
    """
    Weight-Scaled Convolution: 对卷积核权重进行动态缩放，以稳定训练并实现“Equalized Learning Rate”机制
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, gain=2):
        super().__init__()
        # 标准 Conv2d 层
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        # 计算缩放因子：c = sqrt(gain / (in_channels * kernel_size**2))
        self.scale = (gain / (in_channels * kernel_size**2))**0.5
        # 保留 bias，移除 conv.bias，在 forward 中手动添加
        self.bias = self.conv.bias
        self.conv.bias = None

        # 初始化：卷积权重正态初始化、bias 置零
        nn.init.normal_(self.conv.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        # 在每次 forward 时对输入乘以 scale（等效对权重除以 c），再卷积，加上 bias
        return self.conv(x * self.scale) + self.bias.view(1, -1, 1, 1)

class PixelNorm(nn.Module):
    """
    像素级归一化，每个像素 × 通道，避免激活值爆炸
    """
    def __init__(self):
        super().__init__()
        self.epsilon = 1e-8

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x**2, dim=1, keepdim=True) + self.epsilon)

class ConvBlock(nn.Module):
    """
    GAN 中的标准 ConvBlock：两个 WSConv2d + LeakyReLU，可选 PixelNorm
    """
    def __init__(self, in_channels, out_channels, use_pixelnorm=True):
        super().__init__()
        self.conv1 = WSConv2d(in_channels, out_channels)
        self.conv2 = WSConv2d(out_channels, out_channels)
        # Leaky ReLU 是一种改进的 ReLU（Rectified Linear Unit）激活函数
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

class QuantumLayer(nn.Module):
    def __init__(self, in_features, spectrum_layer):
        super().__init__()

        self.in_features = in_features
        self.n_layer = spectrum_layer

        def _circuit(inputs, weights1, weights2):
            for i in range(self.n_layer):
                qml.StronglyEntanglingLayers(weights1[i], wires=range(self.in_features), imprimitive=qml.ops.CZ)
                for j in range(self.in_features):
                    qml.RZ(inputs[j], wires=j)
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
        orgin_shape = list(x.shape[0:-1]) + [-1]
        if len(orgin_shape) > 2:
            x = x.reshape((-1, self.in_features))
        out = self.qnn(x)
        return out.reshape(orgin_shape)

# class Generator(nn.Module):
#     def __init__(self, z_dim, n_classes, in_channels, img_channels=1):
#         super().__init__()
#         self.label_emb = nn.Embedding(n_classes, z_dim)
#
#         # 初始层保持不变
#         self.initial = nn.Sequential(
#             PixelNorm(),
#             nn.ConvTranspose2d(z_dim * 2, in_channels, 4, 1, 0),
#             nn.LeakyReLU(0.2),
#             WSConv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
#             nn.LeakyReLU(0.2),
#             PixelNorm()
#         )
#         self.initial_rgb = WSConv2d(in_channels, img_channels, kernel_size=1, padding=0)
#
#         # 创建更多的 progressive blocks
#         self.prog_blocks, self.rgb_layers = nn.ModuleList(), nn.ModuleList([self.initial_rgb])
#         for i in range(len(factors) - 1):  # 现在是6个blocks
#             conv_in_c = int(in_channels * factors[i])
#             conv_out_c = int(in_channels * factors[i + 1])
#             self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c))
#             self.rgb_layers.append(WSConv2d(conv_out_c, img_channels, kernel_size=1, padding=0))
#
#         # 量子层保持不变
#         self.quantum_layers = nn.ModuleList([
#             QuantumLayer(5, 3) for _ in range(15)  # 增加到15个以支持更多步骤
#         ])
#
#         # 更新量子配置 - 7个步骤
#         self.quantum_config = {
#             0: {'n_layers': 4, 'target_features': 20, 'size': 4},  # 4x4, 16通道
#             1: {'n_layers': 5, 'target_features': 25, 'size': 8},  # 8x8, 16通道
#             2: {'n_layers': 6, 'target_features': 30, 'size': 12},  # 12x12, 16通道
#             3: {'n_layers': 7, 'target_features': 35, 'size': 16},  # 16x16, 8通道
#             4: {'n_layers': 8, 'target_features': 40, 'size': 20},  # 20x20, 8通道
#             5: {'n_layers': 10, 'target_features': 50, 'size': 24},  # 24x24, 4通道
#             6: {'n_layers': 12, 'target_features': 60, 'size': 28}  # 28x28, 4通道
#         }
#
#         # 重新创建特征调整层
#         self.feature_adjust_layers = nn.ModuleDict()
#         self.feature_restore_layers = nn.ModuleDict()
#
#         for step, config in self.quantum_config.items():
#             step_str = str(step)
#             target_features = config['target_features']
#             target_size = config['size']
#
#             # 根据step确定通道数
#             if step < len(factors):
#                 channels = int(in_channels * factors[step])
#             else:
#                 channels = int(in_channels * factors[-1])
#
#             # 特征调整层
#             self.feature_adjust_layers[step_str] = nn.Sequential(
#                 nn.AdaptiveAvgPool2d((1, 1)),
#                 nn.Flatten(),
#                 nn.Linear(channels, target_features),
#                 nn.LeakyReLU(0.2)
#             )
#
#             # 特征恢复层
#             total_features = channels * target_size * target_size
#             self.feature_restore_layers[step_str] = nn.Sequential(
#                 nn.Linear(target_features, total_features),
#                 nn.LeakyReLU(0.2)
#             )
#
#     def forward(self, x, label, alpha, steps):
#         # 噪声和标签拼接
#         label_embedding = self.label_emb(label).unsqueeze(2).unsqueeze(3)
#         x = torch.cat([x, label_embedding], dim=1)
#
#         out = self.initial(x)  # [batch_size, 16, 4, 4]
#
#         # 应用量子处理
#         out = self.apply_quantum_processing(out, 0)
#
#         if steps == 0:
#             return self.initial_rgb(out)
#
#         # Progressive步骤 - 修改目标尺寸计算
#         resolutions = [4, 8, 12, 16, 20, 24, 28]
#
#         for step in range(steps):
#             target_size = resolutions[step + 1]  # 下一个分辨率
#             upscaled = F.interpolate(out, size=(target_size, target_size), mode="nearest")
#             out = self.prog_blocks[step](upscaled)
#
#         # 最终量子处理
#         out = self.apply_quantum_processing(out, steps)
#
#         # 输出RGB
#         target_size = resolutions[steps]
#         final_upscaled = F.interpolate(
#             self.rgb_layers[steps - 1](F.interpolate(out, size=(target_size, target_size), mode="nearest")),
#             size=(target_size, target_size),
#             mode="nearest"
#         )
#         final_out = self.rgb_layers[steps](out)
#         return self.fade_in(alpha, final_upscaled, final_out)

# class Generator(nn.Module):
#     """
#     Progressive GAN Generator，支持 ACGAN 多分类条件 - 更新到9个分辨率步骤
#     """
#
#     def __init__(self, z_dim, n_classes, in_channels, img_channels=1):
#         super().__init__()
#         self.label_emb = nn.Embedding(n_classes, z_dim)
#
#         # 初始层：将 noise+label 做 transpose conv 放大到 4×4
#         self.initial = nn.Sequential(
#             PixelNorm(),
#             nn.ConvTranspose2d(z_dim * 2, in_channels, 4, 1, 0),
#             nn.LeakyReLU(0.2),
#             WSConv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
#             nn.LeakyReLU(0.2),
#             PixelNorm()
#         )
#         self.initial_rgb = WSConv2d(in_channels, img_channels, kernel_size=1, padding=0)
#
#         # 创建 progressive block 列表和对应的 rgb 输出
#         self.prog_blocks, self.rgb_layers = nn.ModuleList(), nn.ModuleList([self.initial_rgb])
#         for i in range(len(factors) - 1):  # 现在是8个blocks
#             conv_in_c = int(in_channels * factors[i])
#             conv_out_c = int(in_channels * factors[i + 1])
#             self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c))
#             self.rgb_layers.append(WSConv2d(conv_out_c, img_channels, kernel_size=1, padding=0))
#
#         # 创建量子子生成器列表 - 增加数量以支持更多步骤
#         self.quantum_layers = nn.ModuleList([
#             QuantumLayer(5, 3) for _ in range(20)  # 增加到20个以支持9个步骤
#         ])
#
#         # 定义每个step的配置 - 更新到9个步骤
#         self.quantum_config = {
#             0: {'n_layers': 3, 'target_features': 15, 'size': 4},  # 4x4, 16通道
#             1: {'n_layers': 4, 'target_features': 20, 'size': 6},  # 6x6, 16通道
#             2: {'n_layers': 4, 'target_features': 20, 'size': 8},  # 8x8, 16通道
#             3: {'n_layers': 5, 'target_features': 25, 'size': 10},  # 10x10, 16通道
#             4: {'n_layers': 6, 'target_features': 30, 'size': 12},  # 12x12, 16通道
#             5: {'n_layers': 7, 'target_features': 35, 'size': 16},  # 16x16, 8通道
#             6: {'n_layers': 8, 'target_features': 40, 'size': 20},  # 20x20, 8通道
#             7: {'n_layers': 9, 'target_features': 45, 'size': 24},  # 24x24, 8通道
#             8: {'n_layers': 10, 'target_features': 50, 'size': 28}  # 28x28, 4通道
#         }
#
#         # 为每个step创建特征调整层
#         self.feature_adjust_layers = nn.ModuleDict()
#         self.feature_restore_layers = nn.ModuleDict()
#
#         for step, config in self.quantum_config.items():
#             step_str = str(step)
#             target_features = config['target_features']
#             target_size = config['size']
#
#             # 根据step确定通道数
#             if step < len(factors):
#                 channels = int(in_channels * factors[step])
#             else:
#                 channels = int(in_channels * factors[-1])
#
#             print(
#                 f"Generator Step {step}: channels={channels}, size={target_size}x{target_size}, target_features={target_features}")
#
#             # 特征调整层：将特征图调整到目标特征数
#             self.feature_adjust_layers[step_str] = nn.Sequential(
#                 nn.AdaptiveAvgPool2d((1, 1)),
#                 nn.Flatten(),
#                 nn.Linear(channels, target_features),
#                 nn.LeakyReLU(0.2)
#             )
#
#             # 特征恢复层：将量子处理后的特征恢复到特征图
#             total_features = channels * target_size * target_size
#             self.feature_restore_layers[step_str] = nn.Sequential(
#                 nn.Linear(target_features, total_features),
#                 nn.LeakyReLU(0.2)
#             )
#
#     def apply_quantum_processing(self, x, step):
#         """
#         应用量子层处理
#         """
#         batch_size, channels, height, width = x.shape
#         step_str = str(step)
#
#         # 确保step在配置范围内
#         if step not in self.quantum_config:
#             print(f"Warning: step {step} not in quantum_config, using step 0")
#             step = 0
#             step_str = "0"
#
#         config = self.quantum_config[step]
#         n_quantum_layers = config['n_layers']
#         target_size = config['size']
#
#         # 调整特征到目标维度
#         adjusted_features = self.feature_adjust_layers[step_str](x)
#
#         # 量子层处理
#         quantum_outputs = []
#         for i in range(n_quantum_layers):
#             if i >= len(self.quantum_layers):
#                 break
#             start_idx = i * 5
#             end_idx = start_idx + 5
#             if end_idx <= adjusted_features.shape[1]:
#                 quantum_input = adjusted_features[:, start_idx:end_idx]
#                 quantum_output = self.quantum_layers[i](quantum_input)
#                 quantum_outputs.append(quantum_output)
#             else:
#                 # 如果特征不够，用零填充
#                 remaining_features = adjusted_features.shape[1] - start_idx
#                 if remaining_features > 0:
#                     quantum_input = torch.cat([
#                         adjusted_features[:, start_idx:],
#                         torch.zeros(batch_size, 5 - remaining_features).to(x.device)
#                     ], dim=1)
#                     quantum_output = self.quantum_layers[i](quantum_input)
#                     quantum_outputs.append(quantum_output)
#
#         # 合并量子输出
#         if quantum_outputs:
#             processed_features = torch.cat(quantum_outputs, dim=1)
#             # 确保特征数量正确
#             target_features = config['target_features']
#             if processed_features.shape[1] > target_features:
#                 processed_features = processed_features[:, :target_features]
#             elif processed_features.shape[1] < target_features:
#                 padding = target_features - processed_features.shape[1]
#                 processed_features = torch.cat([
#                     processed_features,
#                     torch.zeros(batch_size, padding).to(x.device)
#                 ], dim=1)
#         else:
#             processed_features = adjusted_features
#
#         # 恢复到特征图
#         restored_features = self.feature_restore_layers[step_str](processed_features)
#
#         # 恢复形状
#         target_shape = (batch_size, channels, target_size, target_size)
#         result = restored_features.view(target_shape)
#
#         return result
#
#     def fade_in(self, alpha, upscaled, generated):
#         return torch.tanh(alpha * generated + (1 - alpha) * upscaled)
#
#     def forward(self, x, label, alpha, steps):
#         # 噪声和标签拼接
#         label_embedding = self.label_emb(label).unsqueeze(2).unsqueeze(3)
#         x = torch.cat([x, label_embedding], dim=1)  # [batch_size, 32, 1, 1]
#
#         out = self.initial(x)  # [batch_size, 16, 4, 4]
#
#         if steps == 0:
#             # 只在初始步骤应用量子处理
#             out = self.apply_quantum_processing(out, 0)
#             return self.initial_rgb(out)
#
#         # Progressive步骤 - 更新分辨率序列
#         resolutions = [4, 6, 8, 10, 12, 16, 20, 24, 28]
#
#         # 记录上一步的输出用于fade_in
#         prev_out = out
#
#         for step in range(steps):
#             target_size = resolutions[step + 1]
#             upscaled = F.interpolate(out, size=(target_size, target_size), mode="nearest")
#             out = self.prog_blocks[step](upscaled)
#
#             # 在每个progressive步骤后应用量子处理
#             out = self.apply_quantum_processing(out, step + 1)
#
#         # 输出RGB - 实现fade_in
#         current_size = resolutions[steps]
#
#         # 计算upscaled路径 - 将上一步的输出直接转换为RGB
#         if steps > 0:
#             # 将prev_out上采样到当前尺寸
#             prev_upscaled = F.interpolate(prev_out, size=(current_size, current_size), mode="nearest")
#             final_upscaled = self.rgb_layers[steps - 1](prev_upscaled)
#         else:
#             final_upscaled = self.rgb_layers[0](out)
#
#         # 当前路径的RGB输出
#         final_out = self.rgb_layers[steps](out)
#
#         # Fade-in融合
#         return self.fade_in(alpha, final_upscaled, final_out)

class Generator(nn.Module):
    def __init__(self, z_dim, n_classes, in_channels, img_channels=1):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, z_dim)
        self.in_channels = in_channels  # 保存原始通道数

        # 初始层保持不变
        self.initial = nn.Sequential(
            PixelNorm(),
            nn.ConvTranspose2d(z_dim * 2, in_channels, 4, 1, 0),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            PixelNorm()
        )
        self.initial_rgb = WSConv2d(in_channels, img_channels, kernel_size=1, padding=0)

        # 修复progressive块的创建逻辑
        self.prog_blocks, self.rgb_layers = nn.ModuleList(), nn.ModuleList([self.initial_rgb])

        # 计算每个步骤的实际通道数
        self.step_channels = []
        for i in range(len(factors)):
            channels = int(in_channels * factors[i])
            self.step_channels.append(channels)
            print(f"Step {i}: channels = {channels}, factor = {factors[i]}")

        # 创建progressive块时确保通道数匹配
        for i in range(len(factors) - 1):
            conv_in_c = self.step_channels[i]  # 当前步骤的通道数
            conv_out_c = self.step_channels[i + 1]  # 下一步骤的通道数

            print(f"Progressive block {i}: {conv_in_c} -> {conv_out_c}")

            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c))
            self.rgb_layers.append(WSConv2d(conv_out_c, img_channels, kernel_size=1, padding=0))

        # 创建量子层
        self.quantum_layers = nn.ModuleList([
            QuantumLayer(5, 3) for _ in range(20)
        ])

        # 更新量子配置，确保通道数一致
        self.quantum_config = {}
        resolutions = [4, 6, 8, 10, 12, 16, 20, 24, 28]
        for i in range(9):
            self.quantum_config[i] = {
                'n_layers': 3 + i,
                'target_features': 15 + i * 5,
                'size': resolutions[i],
                'channels': self.step_channels[i] if i < len(self.step_channels) else self.step_channels[-1]
            }
            print(f"Quantum config step {i}: channels = {self.quantum_config[i]['channels']}")

        # 创建特征调整层
        self.feature_adjust_layers = nn.ModuleDict()
        self.feature_restore_layers = nn.ModuleDict()

        for step, config in self.quantum_config.items():
            step_str = str(step)
            target_features = config['target_features']
            target_size = config['size']
            channels = config['channels']

            # 特征调整层
            self.feature_adjust_layers[step_str] = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(channels, target_features),
                nn.LeakyReLU(0.2)
            )

            # 特征恢复层 - 确保输出正确的通道数
            total_features = channels * target_size * target_size
            self.feature_restore_layers[step_str] = nn.Sequential(
                nn.Linear(target_features, total_features),
                nn.LeakyReLU(0.2)
            )

    def apply_quantum_processing(self, x, step):
        """修复的量子处理函数"""
        batch_size, input_channels, height, width = x.shape
        step_str = str(step)

        # 确保step在配置范围内
        if step not in self.quantum_config:
            print(f"Warning: step {step} not in quantum_config, skipping quantum processing")
            return x

        config = self.quantum_config[step]
        expected_channels = config['channels']
        target_size = config['size']

        print(f"Quantum processing step {step}: input_channels={input_channels}, expected_channels={expected_channels}")

        # 如果输入通道数不匹配，进行调整
        if input_channels != expected_channels:
            print(f"Channel mismatch at step {step}: {input_channels} -> {expected_channels}")

            if input_channels > expected_channels:
                # 使用1x1卷积降维
                if not hasattr(self, f'channel_adjust_{step}'):
                    adjust_conv = WSConv2d(input_channels, expected_channels, kernel_size=1, padding=0)
                    setattr(self, f'channel_adjust_{step}', adjust_conv.to(x.device))

                channel_adjuster = getattr(self, f'channel_adjust_{step}')
                x = channel_adjuster(x)
                print(f"Adjusted channels from {input_channels} to {x.shape[1]}")
            else:
                # 使用1x1卷积升维
                if not hasattr(self, f'channel_expand_{step}'):
                    expand_conv = WSConv2d(input_channels, expected_channels, kernel_size=1, padding=0)
                    setattr(self, f'channel_expand_{step}', expand_conv.to(x.device))

                channel_expander = getattr(self, f'channel_expand_{step}')
                x = channel_expander(x)
                print(f"Expanded channels from {input_channels} to {x.shape[1]}")

        # 调整特征到目标维度
        adjusted_features = self.feature_adjust_layers[step_str](x)

        # 量子层处理
        n_quantum_layers = config['n_layers']
        quantum_outputs = []

        for i in range(n_quantum_layers):
            if i >= len(self.quantum_layers):
                break
            start_idx = i * 5
            end_idx = start_idx + 5
            if end_idx <= adjusted_features.shape[1]:
                quantum_input = adjusted_features[:, start_idx:end_idx]
                quantum_output = self.quantum_layers[i](quantum_input)
                quantum_outputs.append(quantum_output)
            else:
                remaining_features = adjusted_features.shape[1] - start_idx
                if remaining_features > 0:
                    quantum_input = torch.cat([
                        adjusted_features[:, start_idx:],
                        torch.zeros(batch_size, 5 - remaining_features).to(x.device)
                    ], dim=1)
                    quantum_output = self.quantum_layers[i](quantum_input)
                    quantum_outputs.append(quantum_output)

        # 合并量子输出
        if quantum_outputs:
            processed_features = torch.cat(quantum_outputs, dim=1)
            target_features = config['target_features']
            if processed_features.shape[1] > target_features:
                processed_features = processed_features[:, :target_features]
            elif processed_features.shape[1] < target_features:
                padding = target_features - processed_features.shape[1]
                processed_features = torch.cat([
                    processed_features,
                    torch.zeros(batch_size, padding).to(x.device)
                ], dim=1)
        else:
            processed_features = adjusted_features

        # 恢复到特征图
        restored_features = self.feature_restore_layers[step_str](processed_features)

        # 恢复形状 - 使用正确的通道数
        target_shape = (batch_size, expected_channels, target_size, target_size)
        result = restored_features.view(target_shape)

        print(f"Quantum processing output shape: {result.shape}")
        return result

    def forward(self, x, label, alpha, steps):
        # 噪声和标签拼接
        label_embedding = self.label_emb(label).unsqueeze(2).unsqueeze(3)
        x = torch.cat([x, label_embedding], dim=1)

        out = self.initial(x)  # [batch_size, 16, 4, 4]
        print(f"Initial output shape: {out.shape}")

        if steps == 0:
            out = self.apply_quantum_processing(out, 0)
            return self.initial_rgb(out)

        # Progressive步骤
        resolutions = [4, 6, 8, 10, 12, 16, 20, 24, 28]
        prev_out = out

        for step in range(steps):
            target_size = resolutions[step + 1]
            upscaled = F.interpolate(out, size=(target_size, target_size), mode="nearest")
            print(f"Step {step}, upscaled shape: {upscaled.shape}")

            # 应用progressive块
            out = self.prog_blocks[step](upscaled)
            print(f"Step {step}, after prog_block shape: {out.shape}")

            # 应用量子处理
            out = self.apply_quantum_processing(out, step + 1)
            print(f"Step {step}, after quantum processing shape: {out.shape}")

        # 输出RGB
        current_size = resolutions[steps]

        # 计算fade_in路径
        if steps > 0:
            prev_upscaled = F.interpolate(prev_out, size=(current_size, current_size), mode="nearest")
            final_upscaled = self.rgb_layers[steps - 1](prev_upscaled)
        else:
            final_upscaled = self.rgb_layers[0](out)

        # 当前路径的RGB输出
        print(
            f"RGB layer {steps} expects input shape with channels: {self.step_channels[steps] if steps < len(self.step_channels) else 'unknown'}")
        print(f"Actual input shape: {out.shape}")

        final_out = self.rgb_layers[steps](out)

        return self.fade_in(alpha, final_upscaled, final_out)


class Discriminator2(nn.Module):
    def __init__(self, in_channels, n_classes, img_channels=1):
        super().__init__()
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList()
        self.embeddings = nn.ModuleList()
        self.leaky = nn.LeakyReLU(0.2)

        # 更新分辨率序列 - 9个分辨率
        self.resolutions = [4, 6, 8, 10, 12, 16, 20, 24, 28]

        # 为每个分辨率创建embedding
        for res in self.resolutions:
            self.embeddings.append(nn.Embedding(n_classes, res * res))

        # 创建progressive conv块 (从高分辨率到低分辨率)
        for i in range(len(factors) - 1, 0, -1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i - 1])
            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c, use_pixelnorm=False))
            self.rgb_layers.append(WSConv2d(img_channels + 1, conv_in_c, kernel_size=1, padding=0))

        # 最小分辨率的RGB层 (4x4)
        self.initial_rgb = WSConv2d(img_channels + 1, in_channels, kernel_size=1, padding=0)
        self.rgb_layers.append(self.initial_rgb)

        # 为所有可能的尺寸转换创建自适应池化
        self.adaptive_pools = nn.ModuleDict()
        for i in range(len(self.resolutions) - 1):
            from_size = self.resolutions[-(i + 1)]  # 从大到小
            to_size = self.resolutions[-(i + 2)]
            key = f'{from_size}_to_{to_size}'
            self.adaptive_pools[key] = nn.AdaptiveAvgPool2d((to_size, to_size))
            print(f"Discriminator: Created pool {key}")

        # 最终处理块
        self.final_block = nn.Sequential(
            WSConv2d(in_channels + 1, in_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=4, padding=0, stride=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, 1, kernel_size=1, padding=0)
        )

    def get_pooling_layer(self, from_size, to_size):
        """根据尺寸变化选择合适的池化方式"""
        key = f'{from_size}_to_{to_size}'
        if key in self.adaptive_pools:
            return self.adaptive_pools[key]
        else:
            return nn.AdaptiveAvgPool2d((to_size, to_size))

    def fade_in(self, alpha, downscaled, out):
        """判别器 fade-in：融合来自上一级的特征和当前级输出"""
        return alpha * out + (1 - alpha) * downscaled

    def minibatch_std(self, x):
        """minibatch 统计特征，增强判别器对模式崩溃的鲁棒性"""
        batch_statistics = torch.std(x, dim=0).mean().repeat(x.shape[0], 1, x.shape[2], x.shape[3])
        return torch.cat([x, batch_statistics], dim=1)

    def forward(self, x, labels, alpha, steps):
        # 确保steps在有效范围内
        steps = min(steps, len(self.resolutions) - 1)

        # 嵌入标签
        embeddings = self.embeddings[steps](labels)
        res = self.resolutions[steps]
        embeddings = embeddings.view(labels.size(0), 1, res, res)

        # 确保输入尺寸正确
        if x.size(-1) != res or x.size(-2) != res:
            x = F.interpolate(x, size=(res, res), mode='bilinear', align_corners=False)

        x = torch.cat([x, embeddings], dim=1)

        # 当前步骤对应的rgb layer索引 (倒序)
        cur_step = len(self.prog_blocks) - steps

        # 确保索引在有效范围内
        cur_step = min(cur_step, len(self.rgb_layers) - 1)
        cur_step = max(cur_step, 0)

        out = self.leaky(self.rgb_layers[cur_step](x))

        if steps == 0:  # 4x4
            out = self.minibatch_std(out)
            out = self.final_block(out).view(out.size(0), -1)
            return out

        # Progressive处理
        current_res = self.resolutions[steps]
        next_res = self.resolutions[steps - 1]

        # 应用progressive block
        if cur_step < len(self.prog_blocks):
            out = self.prog_blocks[cur_step](out)

        # 下采样到下一个分辨率
        pool_layer = self.get_pooling_layer(current_res, next_res)
        out = pool_layer(out)

        # 跨连接路径 - 确保索引有效
        skip_rgb_idx = min(cur_step + 1, len(self.rgb_layers) - 1)
        downscaled_input = pool_layer(x)
        downscaled = self.leaky(self.rgb_layers[skip_rgb_idx](downscaled_input))

        # Fade-in融合
        out = self.fade_in(alpha, downscaled, out)

        # 继续处理后续块
        remaining_steps = steps - 1
        current_block_idx = cur_step + 1

        while remaining_steps > 0 and current_block_idx < len(self.prog_blocks):
            out = self.prog_blocks[current_block_idx](out)

            if remaining_steps > 1:
                # 需要继续下采样
                current_res_idx = remaining_steps - 1
                if current_res_idx > 0:
                    from_res = self.resolutions[current_res_idx]
                    to_res = self.resolutions[current_res_idx - 1]
                    pool_layer = self.get_pooling_layer(from_res, to_res)
                    out = pool_layer(out)

            remaining_steps -= 1
            current_block_idx += 1

        # 最终处理
        out = self.minibatch_std(out)
        out = self.final_block(out).view(out.size(0), -1)
        return out

















