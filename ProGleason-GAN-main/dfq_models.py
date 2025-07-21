import pennylane as qml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 用于控制通道数扩大的因子，决定每一级输出通道的缩减比例
factors = [1, 1, 1 / 2, 1 / 4]  # 对应 4x4, 8x8, 16x16, 28x28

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
#     """
#     Progressive GAN Generator，支持 ACGAN 多分类条件
#     """
#
#     def __init__(self, z_dim, n_classes, in_channels, img_channels=3):
#         super().__init__()
#         # 将离散标签（如 0 到 9）转换成与噪声向量同样形状、可学习的连续 向量，然后将它们结合在一起，告诉 Generator 你想生成哪一类图像
#         self.label_emb = nn.Embedding(n_classes, z_dim)  # 标签映射到 z 维度
#
#         # 初始层：将 noise+label 做 transpose conv 放大到 4×4
#         self.initial = nn.Sequential(
#             PixelNorm(),
#             # 是一个 逆卷积（Transposed Convolution）层，用于在生成器中将低维特征图 上采样 到更大的空间尺寸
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
#         for i in range(len(factors) - 1):
#             conv_in_c = int(in_channels * factors[i])
#             conv_out_c = int(in_channels * factors[i + 1])
#             self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c))
#             self.rgb_layers.append(WSConv2d(conv_out_c, img_channels, kernel_size=1, padding=0))
#
#         # 创建量子子生成器列表
#         self.quantum_layers = nn.ModuleList([
#             QuantumLayer(5, 3) for _ in range(10)  # 最多10个子生成器
#         ])
#
#         # 定义每个step使用的量子子生成器数量和对应的特征维度调整
#         self.quantum_config = {
#             0: {'n_layers': 4, 'target_features': 20},  # step=0: 4x4 -> 4个子生成器 -> 20个特征
#             1: {'n_layers': 6, 'target_features': 30},  # step=1: 8x8 -> 6个子生成器 -> 30个特征
#             2: {'n_layers': 8, 'target_features': 40},  # step=2: 16x16 -> 8个子生成器 -> 40个特征
#             3: {'n_layers': 10, 'target_features': 50}  # step=3: 28x28 -> 10个子生成器 -> 50个特征
#         }
#
#         # 为每个step创建特征调整层
#         self.feature_adjust_layers = nn.ModuleDict()
#         self.feature_restore_layers = nn.ModuleDict()
#
#         for step, config in self.quantum_config.items():
#             step_str = str(step)
#             target_features = config['target_features']
#
#             # 特征调整层：将任意尺寸调整到目标特征数
#             self.feature_adjust_layers[step_str] = nn.Sequential(
#                 nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化到1x1
#                 nn.Flatten(),  # 展平
#                 nn.Linear(in_channels if step == 0 else int(in_channels * factors[min(step - 1, len(factors) - 1)]),
#                           target_features),
#                 nn.LeakyReLU(0.2)
#             )
#
#             # 特征恢复层：将量子处理后的特征恢复到合适尺寸
#             if step == 0:
#                 target_size = (4, 4)
#                 target_channels = in_channels
#             else:
#                 target_size = (4 * (2 ** step), 4 * (2 ** step))
#                 target_channels = int(in_channels * factors[min(step - 1, len(factors) - 1)])
#
#             self.feature_restore_layers[step_str] = nn.Sequential(
#                 nn.Linear(target_features, target_channels * target_size[0] * target_size[1]),
#                 nn.LeakyReLU(0.2)
#             )
#
#     def apply_quantum_processing(self, x, step):
#         """
#         应用量子层处理
#         x: 输入特征图 [batch_size, channels, height, width]
#         step: 当前步骤
#         """
#         batch_size = x.shape[0]
#         step_str = str(step)
#         config = self.quantum_config[step]
#         n_quantum_layers = config['n_layers']
#         target_features = config['target_features']
#
#         # 调整特征到目标尺寸
#         adjusted_features = self.feature_adjust_layers[step_str](x)  # [batch_size, target_features]
#
#         # 将特征分配给量子层，每个量子层5个特征
#         quantum_outputs = []
#         for i in range(n_quantum_layers):
#             start_idx = i * 5
#             end_idx = start_idx + 5
#             quantum_input = adjusted_features[:, start_idx:end_idx]  # [batch_size, 5]
#
#             # 通过量子层处理
#             quantum_output = self.quantum_layers[i](quantum_input)  # [batch_size, 5]
#             quantum_outputs.append(quantum_output)
#
#         # 合并所有量子层输出
#         processed_features = torch.cat(quantum_outputs, dim=1)  # [batch_size, target_features]
#
#         # 恢复到合适的特征图尺寸
#         restored_features = self.feature_restore_layers[step_str](processed_features)
#
#         # 恢复到原始特征图形状
#         if step == 0:
#             target_shape = (batch_size, x.shape[1], 4, 4)
#         else:
#             target_channels = int(x.shape[1])  # 保持通道数一致
#             target_size = int(4 * (2 ** step))
#             target_shape = (batch_size, target_channels, target_size, target_size)
#             # 如果恢复层输出的特征数与目标不匹配，需要调整
#             expected_total = target_channels * target_size * target_size
#             if restored_features.shape[1] != expected_total:
#                 # 使用线性层调整
#                 if not hasattr(self, f'adjust_layer_{step}'):
#                     setattr(self, f'adjust_layer_{step}',
#                             nn.Linear(restored_features.shape[1], expected_total).to(restored_features.device))
#                 adjust_layer = getattr(self, f'adjust_layer_{step}')
#                 restored_features = adjust_layer(restored_features)
#
#         return restored_features.view(target_shape)
#
#     def fade_in(self, alpha, upscaled, generated):
#         """
#         用于渐进阶段平滑过渡，从低分辨率 upscaled 到高分辨率生成图
#         """
#         return torch.tanh(alpha * generated + (1 - alpha) * upscaled)
#
#     def forward(self, x, label, alpha, steps):
#         # 噪声和 label embedding 拼接
#         label_embedding = self.label_emb(label).unsqueeze(2).unsqueeze(3)
#         x = torch.cat([x, label_embedding], dim=1)
#
#         out = self.initial(x)  # 初步生成 4×4 特征图 [64, channels, 4, 4]
#
#         # 应用量子层处理
#         out = self.apply_quantum_processing(out, steps)
#
#         if steps == 0:  # 还未进入 progressive 扩展阶段
#             return self.initial_rgb(out)  # [64, img_channels, 4, 4]
#
#         # 逐步 upsample + conv block
#         for step in range(steps):
#             # 将输入张量的空间尺寸（高度和宽度）放大2倍
#             upscaled = F.interpolate(out, scale_factor=2, mode="nearest")
#             out = self.prog_blocks[step](upscaled)
#
#         # 在最后应用一次量子处理
#         out = self.apply_quantum_processing(out, steps)
#
#         # 输出生成图（融合跳跃和平滑融合）
#         final_upscaled = self.rgb_layers[steps - 1](upscaled)
#         final_out = self.rgb_layers[steps](out)
#         return self.fade_in(alpha, final_upscaled, final_out)

class Generator(nn.Module):
    """
    Progressive GAN Generator，支持 ACGAN 多分类条件
    """

    def __init__(self, z_dim, n_classes, in_channels, img_channels=1):  # 默认改为1
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, z_dim)  # 标签映射到 z 维度

        # 初始层：将 noise+label 做 transpose conv 放大到 4×4
        self.initial = nn.Sequential(
            PixelNorm(),
            # z_dim=16, z_dim*2=32 -> in_channels=16
            nn.ConvTranspose2d(z_dim * 2, in_channels, 4, 1, 0),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            PixelNorm()
        )
        self.initial_rgb = WSConv2d(in_channels, img_channels, kernel_size=1, padding=0)

        # 创建 progressive block 列表和对应的 rgb 输出
        self.prog_blocks, self.rgb_layers = nn.ModuleList(), nn.ModuleList([self.initial_rgb])
        for i in range(len(factors) - 1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i + 1])
            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c))
            self.rgb_layers.append(WSConv2d(conv_out_c, img_channels, kernel_size=1, padding=0))

        # 创建量子子生成器列表
        self.quantum_layers = nn.ModuleList([
            QuantumLayer(5, 3) for _ in range(10)
        ])

        # 定义每个step的配置
        self.quantum_config = {
            0: {'n_layers': 4, 'target_features': 20, 'size': 4},  # 16通道
            1: {'n_layers': 6, 'target_features': 30, 'size': 8},  # 16通道
            2: {'n_layers': 8, 'target_features': 40, 'size': 16},  # 8通道
            3: {'n_layers': 10, 'target_features': 50, 'size': 28}  # 4通道
        }

        # 为每个step创建特征调整层
        self.feature_adjust_layers = nn.ModuleDict()
        self.feature_restore_layers = nn.ModuleDict()

        for step, config in self.quantum_config.items():
            step_str = str(step)
            target_features = config['target_features'] # 20
            target_size = config['size'] # 4

            # 根据step确定通道数
            if step < len(factors):
                channels = int(in_channels * factors[step]) # [16,16,8,4]
            else:
                channels = int(in_channels * factors[-1])

            print(f"Step {step}: channels={channels}, size={target_size}x{target_size}")

            # 特征调整层：将特征图调整到目标特征数
            self.feature_adjust_layers[step_str] = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化到1x1
                nn.Flatten(),  # [batch_size, channels]
                nn.Linear(channels, target_features),
                nn.LeakyReLU(0.2)
            )

            # 特征恢复层：将量子处理后的特征恢复到特征图
            total_features = channels * target_size * target_size
            self.feature_restore_layers[step_str] = nn.Sequential(
                nn.Linear(target_features, total_features),
                nn.LeakyReLU(0.2)
            )

    def apply_quantum_processing(self, x, step):
        """
        应用量子层处理
        """
        batch_size, channels, height, width = x.shape
        step_str = str(step)
        config = self.quantum_config[step]
        n_quantum_layers = config['n_layers']
        target_size = config['size']

        # print(f"Input shape: {x.shape}")

        # 调整特征到目标维度
        adjusted_features = self.feature_adjust_layers[step_str](x) # [batch_size, 20]
        # print(f"Adjusted features shape: {adjusted_features.shape}")

        # 量子层处理
        quantum_outputs = []
        for i in range(n_quantum_layers):
            start_idx = i * 5
            end_idx = start_idx + 5
            quantum_input = adjusted_features[:, start_idx:end_idx]
            quantum_output = self.quantum_layers[i](quantum_input)
            quantum_outputs.append(quantum_output)

        # 合并量子输出
        processed_features = torch.cat(quantum_outputs, dim=1)
        # print(f"Processed features shape: {processed_features.shape}")

        # 恢复到特征图
        restored_features = self.feature_restore_layers[step_str](processed_features)
        # print(f"Restored features shape: {restored_features.shape}")

        # 恢复形状
        target_shape = (batch_size, channels, target_size, target_size)
        result = restored_features.view(target_shape)
        # print(f"Final shape: {result.shape}")

        return result

    def fade_in(self, alpha, upscaled, generated):
        return torch.tanh(alpha * generated + (1 - alpha) * upscaled)

    def forward(self, x, label, alpha, steps):
        # 噪声和标签拼接
        label_embedding = self.label_emb(label).unsqueeze(2).unsqueeze(3)
        x = torch.cat([x, label_embedding], dim=1)  # [batch_size, 32, 1, 1]

        out = self.initial(x)  # [batch_size, 16, 4, 4]
        # print(f"After initial: {out.shape}")

        # 应用量子处理
        out = self.apply_quantum_processing(out, 0)

        if steps == 0:
            return self.initial_rgb(out)  # [batch_size, 1, 4, 4]

        # Progressive步骤
        for step in range(steps):
            # 确定目标尺寸
            if step == 0:  # 4x4 -> 8x8
                target_size = 8
            elif step == 1:  # 8x8 -> 16x16
                target_size = 16
            elif step == 2:  # 16x16 -> 28x28
                target_size = 28
            else:
                target_size = out.shape[-1] * 2

            upscaled = F.interpolate(out, size=(target_size, target_size), mode="nearest")
            out = self.prog_blocks[step](upscaled)
            # print(f"After prog_block {step}: {out.shape}")

        # 最终量子处理
        out = self.apply_quantum_processing(out, steps)

        # 输出RGB
        final_upscaled = self.rgb_layers[steps - 1](upscaled)
        final_out = self.rgb_layers[steps](out)
        return self.fade_in(alpha, final_upscaled, final_out)

class Discriminator2(nn.Module):
    """
    Progressive GAN Discriminator，支持 ACGAN 批处理、标签判断
    对应修改后的Generator (4x4, 8x8, 16x16, 28x28)
    纯经典版本，无量子层
    """

    def __init__(self, in_channels, n_classes, img_channels=1):
        super().__init__()
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList()
        self.embeddings = nn.ModuleList()
        self.leaky = nn.LeakyReLU(0.2)

        # 定义分辨率序列 (对应Generator的输出)
        self.resolutions = [4, 8, 16, 28]  # 对应step 0,1,2,3

        # 为每个分辨率定义标签 embedding
        for res in self.resolutions:
            self.embeddings.append(nn.Embedding(n_classes, res * res))

        # 创建 progressive conv 块 (从高分辨率到低分辨率)
        # Discriminator处理顺序：28x28 -> 16x16 -> 8x8 -> 4x4
        for i in range(len(factors) - 1, 0, -1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i - 1])
            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c, use_pixelnorm=False))
            # +1是因为要拼接label embedding
            self.rgb_layers.append(WSConv2d(img_channels + 1, conv_in_c, kernel_size=1, padding=0))

        # 最小分辨率的RGB层 (4x4)
        self.initial_rgb = WSConv2d(img_channels + 1, in_channels, kernel_size=1, padding=0)
        self.rgb_layers.append(self.initial_rgb)

        # 平均池化
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # 处理28x28->16x16的特殊情况 (非2倍关系)
        self.special_pool_28_to_16 = nn.AdaptiveAvgPool2d((16, 16))

        # 最终下采样和输出判别值
        self.final_block = nn.Sequential(
            WSConv2d(in_channels + 1, in_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=4, padding=0, stride=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, 1, kernel_size=1, padding=0)
        )

    def fade_in(self, alpha, downscaled, out):
        """判别器 fade-in：融合来自上一级的特征和当前级输出"""
        return alpha * out + (1 - alpha) * downscaled

    def minibatch_std(self, x):
        """minibatch 统计特征，增强判别器对模式崩溃的鲁棒性"""
        batch_statistics = torch.std(x, dim=0).mean().repeat(x.shape[0], 1, x.shape[2], x.shape[3])
        return torch.cat([x, batch_statistics], dim=1)

    def forward(self, x, labels, alpha, steps):
        # 嵌入标签，并与图像通道拼接
        embeddings = self.embeddings[steps](labels)  # [batch, res*res]
        res = self.resolutions[steps]
        embeddings = embeddings.view(labels.size(0), 1, res, res)  # [batch, 1, res, res]
        x = torch.cat([x, embeddings], dim=1)  # [batch, 2, res, res]

        # print(f"Input with embeddings: {x.shape}")

        # 选择当前对应的 rgb layer
        # steps: 0->4x4, 1->8x8, 2->16x16, 3->28x28
        # rgb_layers顺序: [28x28, 16x16, 8x8, 4x4] (逆序)
        cur_step = len(self.prog_blocks) - steps
        out = self.leaky(self.rgb_layers[cur_step](x))
        # print(f"After RGB layer: {out.shape}")

        if steps == 0:  # 4x4，最小分辨率
            out = self.minibatch_std(out)
            out = self.final_block(out).view(out.size(0), -1)
            return out

        # Progressive 下采样处理
        # 处理当前分辨率
        if steps == 3:  # 28x28 -> 16x16 (特殊处理)
            out = self.prog_blocks[cur_step](out)
            out = self.special_pool_28_to_16(out)
        else:
            out = self.prog_blocks[cur_step](out)
            out = self.avg_pool(out)

        # print(f"After prog_block and pooling: {out.shape}")

        # 处理跨连接路径
        if steps == 3:  # 28x28的跨连接
            downscaled = self.leaky(self.rgb_layers[cur_step + 1](self.special_pool_28_to_16(x)))
        else:
            downscaled = self.leaky(self.rgb_layers[cur_step + 1](self.avg_pool(x)))

        # print(f"Downscaled: {downscaled.shape}")

        # 融合两条路径
        out = self.fade_in(alpha, downscaled, out)
        # print(f"After fade_in: {out.shape}")

        # 继续后续的progressive块
        for step in range(cur_step + 1, len(self.prog_blocks)):
            out = self.prog_blocks[step](out)
            if step < len(self.prog_blocks) - 1:  # 不是最后一层
                out = self.avg_pool(out)
            # print(f"After prog_block {step}: {out.shape}")

        # 最终处理
        out = self.minibatch_std(out)
        out = self.final_block(out).view(out.size(0), -1)

        return out

class Discriminator1(nn.Module):
    """
    Progressive GAN Discriminator，支持 ACGAN 批处理、标签判断
    对应修改后的Generator (4x4, 8x8, 16x16, 28x28)
    """

    def __init__(self, in_channels, n_classes, img_channels=1):
        super().__init__()
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList()
        self.embeddings = nn.ModuleList()
        self.leaky = nn.LeakyReLU(0.2)

        # 定义分辨率序列 (对应Generator的输出)
        self.resolutions = [4, 8, 16, 28]  # 对应step 0,1,2,3

        # 为每个分辨率定义标签 embedding
        for res in self.resolutions:
            self.embeddings.append(nn.Embedding(n_classes, res * res))

        # 创建 progressive conv 块 (从高分辨率到低分辨率)
        # Discriminator处理顺序：28x28 -> 16x16 -> 8x8 -> 4x4
        for i in range(len(factors) - 1, 0, -1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i - 1])
            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c, use_pixelnorm=False))
            # +1是因为要拼接label embedding
            self.rgb_layers.append(WSConv2d(img_channels + 1, conv_in_c, kernel_size=1, padding=0))

        # 最小分辨率的RGB层 (4x4)
        self.initial_rgb = WSConv2d(img_channels + 1, in_channels, kernel_size=1, padding=0)
        self.rgb_layers.append(self.initial_rgb)

        # 平均池化
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # 处理28x28->16x16的特殊情况 (非2倍关系)
        self.special_pool_28_to_16 = nn.AdaptiveAvgPool2d((16, 16))

        # 最终下采样和输出判别值
        self.final_block = nn.Sequential(
            WSConv2d(in_channels + 1, in_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=4, padding=0, stride=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, 1, kernel_size=1, padding=0)
        )

        # 创建量子层 (对应Generator)
        self.quantum_layers = nn.ModuleList([
            QuantumLayer(5, 3) for _ in range(10)
        ])

        # 量子处理配置 (与Generator相同)
        self.quantum_config = {
            0: {'n_layers': 4, 'target_features': 20},  # 4x4
            1: {'n_layers': 6, 'target_features': 30},  # 8x8
            2: {'n_layers': 8, 'target_features': 40},  # 16x16
            3: {'n_layers': 10, 'target_features': 50}  # 28x28
        }

        # 量子处理的特征调整层
        self.quantum_adjust_layers = nn.ModuleDict()
        self.quantum_restore_layers = nn.ModuleDict()

        for step, config in self.quantum_config.items():
            step_str = str(step)
            target_features = config['target_features']

            # Discriminator中的通道数 (逆序)
            if step == 0:  # 4x4
                channels = in_channels  # 16
            else:
                factor_idx = len(factors) - 1 - step
                if factor_idx >= 0:
                    channels = int(in_channels * factors[factor_idx])
                else:
                    channels = int(in_channels * factors[0])

            # 量子特征调整层
            self.quantum_adjust_layers[step_str] = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(channels, target_features),
                nn.LeakyReLU(0.2)
            )

            # 量子特征恢复层
            res = self.resolutions[step]
            total_features = channels * res * res
            self.quantum_restore_layers[step_str] = nn.Sequential(
                nn.Linear(target_features, total_features),
                nn.LeakyReLU(0.2)
            )

    def apply_quantum_processing(self, x, step):
        """应用量子层处理"""
        batch_size = x.shape[0]
        step_str = str(step)
        config = self.quantum_config[step]
        n_quantum_layers = config['n_layers']

        # 调整特征
        adjusted_features = self.quantum_adjust_layers[step_str](x)

        # 量子层处理
        quantum_outputs = []
        for i in range(n_quantum_layers):
            start_idx = i * 5
            end_idx = start_idx + 5
            quantum_input = adjusted_features[:, start_idx:end_idx]
            quantum_output = self.quantum_layers[i](quantum_input)
            quantum_outputs.append(quantum_output)

        # 合并输出
        processed_features = torch.cat(quantum_outputs, dim=1)

        # 恢复特征图
        restored_features = self.quantum_restore_layers[step_str](processed_features)

        # 恢复形状
        res = self.resolutions[step]
        target_shape = (batch_size, x.shape[1], res, res)
        return restored_features.view(target_shape)

    def fade_in(self, alpha, downscaled, out):
        """判别器 fade-in：融合来自上一级的特征和当前级输出"""
        return alpha * out + (1 - alpha) * downscaled

    def minibatch_std(self, x):
        """minibatch 统计特征，增强判别器对模式崩溃的鲁棒性"""
        batch_statistics = torch.std(x, dim=0).mean().repeat(x.shape[0], 1, x.shape[2], x.shape[3])
        return torch.cat([x, batch_statistics], dim=1)

    def forward(self, x, labels, alpha, steps):
        # 嵌入标签，并与图像通道拼接
        embeddings = self.embeddings[steps](labels)  # [batch, res*res]
        res = self.resolutions[steps]
        embeddings = embeddings.view(labels.size(0), 1, res, res)  # [batch, 1, res, res]
        x = torch.cat([x, embeddings], dim=1)  # [batch, 2, res, res]

        # print(f"Input with embeddings: {x.shape}")

        # 应用量子处理
        x = self.apply_quantum_processing(x, steps)
        # print(f"After quantum processing: {x.shape}")

        # 选择当前对应的 rgb layer
        # steps: 0->4x4, 1->8x8, 2->16x16, 3->28x28
        # rgb_layers顺序: [28x28, 16x16, 8x8, 4x4] (逆序)
        cur_step = len(self.prog_blocks) - steps
        out = self.leaky(self.rgb_layers[cur_step](x))
        # print(f"After RGB layer: {out.shape}")

        if steps == 0:  # 4x4，最小分辨率
            out = self.minibatch_std(out)
            out = self.final_block(out).view(out.size(0), -1)
            return out

        # Progressive 下采样处理
        # 处理当前分辨率
        if steps == 3:  # 28x28 -> 16x16 (特殊处理)
            out = self.prog_blocks[cur_step](out)
            out = self.special_pool_28_to_16(out)
        else:
            out = self.prog_blocks[cur_step](out)
            out = self.avg_pool(out)

        # print(f"After prog_block and pooling: {out.shape}")

        # 处理跨连接路径
        if steps == 3:  # 28x28的跨连接
            downscaled = self.leaky(self.rgb_layers[cur_step + 1](self.special_pool_28_to_16(x)))
        else:
            downscaled = self.leaky(self.rgb_layers[cur_step + 1](self.avg_pool(x)))

        # print(f"Downscaled: {downscaled.shape}")

        # 融合两条路径
        out = self.fade_in(alpha, downscaled, out)
        # print(f"After fade_in: {out.shape}")

        # 继续后续的progressive块
        for step in range(cur_step + 1, len(self.prog_blocks)):
            out = self.prog_blocks[step](out)
            if step < len(self.prog_blocks) - 1:  # 不是最后一层
                out = self.avg_pool(out)
            # print(f"After prog_block {step}: {out.shape}")

        # 最终处理
        out = self.minibatch_std(out)
        out = self.final_block(out).view(out.size(0), -1)

        return out




if __name__ == '__main__':
    # 初始化生成器
    generator = Generator(
        z_dim=16,
        n_classes=10,  # 根据你的分类数调整
        in_channels=16,
        img_channels=1
    )

























