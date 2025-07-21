import pennylane as qml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 用于控制通道数扩大的因子，决定每一级输出通道的缩减比例
factors = [1, 1, 1, 1, 1/2, 1/4, 1/8, 1/16, 1/32]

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
class Generator(nn.Module):
    """
    Progressive GAN Generator，支持 ACGAN 多分类条件
    """
    def __init__(self, z_dim, n_classes, in_channels, img_channels=3):
        super().__init__()
        # 将离散标签（如 0 到 9）转换成与噪声向量同样形状、可学习的连续 向量，然后将它们结合在一起，告诉 Generator 你想生成哪一类图像
        self.label_emb = nn.Embedding(n_classes, z_dim)  # 标签映射到 z 维度

        # 初始层：将 noise+label 做 transpose conv 放大到 4×4
        self.initial = nn.Sequential(
            PixelNorm(),
            # 是一个 逆卷积（Transposed Convolution） 层，用于在生成器中将低维特征图 上采样 到更大的空间尺寸
            nn.ConvTranspose2d(z_dim*2, in_channels, 4, 1, 0),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            PixelNorm()
        )
        self.initial_rgb = WSConv2d(in_channels, img_channels, kernel_size=1, padding=0)

        # 创建 progressive block 列表和对应的 rgb 输出
        self.prog_blocks, self.rgb_layers = nn.ModuleList(), nn.ModuleList([self.initial_rgb])
        for i in range(len(factors)-1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i+1])
            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c))
            self.rgb_layers.append(WSConv2d(conv_out_c, img_channels, kernel_size=1, padding=0))

        # self.qlayer1 = QuantumLayer(5, 3)
        # self.qlayer2 = QuantumLayer(5, 3)
        # self.qlayer3 = QuantumLayer(5, 3)
        # self.qlayer4 = QuantumLayer(5, 3)
        # self.qlayer5 = QuantumLayer(5, 3)
        # self.qlayer6 = QuantumLayer(5, 3)
        # self.qlayer7 = QuantumLayer(5, 3)
        # self.qlayer8 = QuantumLayer(5, 3)
        # self.qlayer9 = QuantumLayer(5, 3)
        # self.qlayer10 = QuantumLayer(5, 3)
        self.qmodules = nn.ModuleList([QuantumLayer(in_features=5, spectrum_layer=3) for _ in range(10)])

    def fade_in(self, alpha, upscaled, generated):
        """
        用于渐进阶段平滑过渡，从低分辨率 upscaled 到高分辨率生成图
        """
        return torch.tanh(alpha * generated + (1-alpha) * upscaled)

    def forward(self, x, label, alpha, steps):
        # 噪声和 label embedding 拼接
        label_embedding = self.label_emb(label).unsqueeze(2).unsqueeze(3)
        x = torch.cat([x, label_embedding], dim=1)

        out = self.initial(x)  # 初步生成 4×4 特征图 [64, 512, 4, 4]

        if steps == 0:  # 还未进入 progressive 扩展阶段
            return self.initial_rgb(out) # [64, 1, 4, 4]

        # 逐步 upsample + conv block
        for step in range(steps):
            # 将输入张量的空间尺寸（高度和宽度）放大2倍
            upscaled = F.interpolate(out, scale_factor=2, mode="nearest")
            out = self.prog_blocks[step](upscaled)

        # 输出生成图（融合跳跃和平滑融合）
        final_upscaled = self.rgb_layers[steps - 1](upscaled)
        final_out = self.rgb_layers[steps](out)
        return self.fade_in(alpha, final_upscaled, final_out)


class Discriminator(nn.Module):
    """
    Progressive GAN Discriminator，支持 ACGAN 批处理、标签判断
    """
    def __init__(self, in_channels, n_classes, img_channels=3):
        super().__init__()
        self.prog_blocks = nn.ModuleList()
        self.rgb_layers = nn.ModuleList()
        self.embeddings = nn.ModuleList()
        self.leaky = nn.LeakyReLU(0.2)

        # 为每个分辨率定义标签 embedding
        resolutions = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
        for res in resolutions:
            self.embeddings.append(nn.Embedding(n_classes, res*res))

        # 创建 reverse order 的 progressive conv 块
        for i in range(len(factors)-1, 0, -1):
            conv_in_c = int(in_channels * factors[i])
            conv_out_c = int(in_channels * factors[i - 1])
            self.prog_blocks.append(ConvBlock(conv_in_c, conv_out_c, use_pixelnorm=False))
            self.rgb_layers.append(WSConv2d(img_channels+1, conv_in_c, kernel_size=1, padding=0))

        self.initial_rgb = WSConv2d(img_channels+1, in_channels, kernel_size=1, padding=0)
        self.rgb_layers.append(self.initial_rgb)
        # 池化操作仅在空间维度（H, W）上进行，通道数（channels）保持不变
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # 最终下采样和输出判别值
        self.final_block = nn.Sequential(
            WSConv2d(in_channels+1, in_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, in_channels, kernel_size=4, padding=0),
            nn.LeakyReLU(0.2),
            WSConv2d(in_channels, 1, kernel_size=1, padding=0)
        )

    def fade_in(self, alpha, downscaled, out):
        # 判别器 fade-in：融合来自上一级的特征和当前级输出
        return alpha * out + (1-alpha) * downscaled

    def minibatch_std(self, x):
        # minibatch 统计特征，增强判别器对模式崩溃的鲁棒性
        batch_statistics = torch.std(x, dim=0).mean().repeat(x.shape[0], 1, x.shape[2], x.shape[3])
        return torch.cat([x, batch_statistics], dim=1)

    def forward(self, x, labels, alpha, steps):
        # 嵌入标签，并与图像通道拼接
        embeddings = self.embeddings[steps](labels) # [64, 16]
        print('embeddings', embeddings.shape)
        embeddings = embeddings.view(labels.size(0), 1, x.size(2), x.size(3)) # [64, 1, 4, 4]
        print('embeddings', embeddings.shape)
        x = torch.cat([x, embeddings], dim=1) # [64, 2, 4, 4]
        print('x', x.shape)

        # 选当前对应的 rgb layer
        cur_step = len(self.prog_blocks) - steps # 8
        print('cur_step', cur_step)
        out = self.leaky(self.rgb_layers[cur_step](x)) # [64, 512, 4, 4] [64, 512, 8, 8]
        print('out', out.shape)

        if steps == 0:
            # 最底层直接进入 minibatch_std + final_block 输出
            out = self.minibatch_std(out) # [64, 513, 4, 4]
            out = self.final_block(out).view(out.size(0), -1) # [64, 1]
            # sys.exit()
            return out
        print('*************************')
        # 当前分辨率路径（主路径）
        out = self.avg_pool(self.prog_blocks[cur_step](out))  # 当前分辨率下采样
        print('out', out.shape)
        # 更低分辨率路径（跨连接路径）
        downscaled = self.leaky(self.rgb_layers[cur_step + 1](self.avg_pool(x)))  # 直接降采样到更低分辨率
        print('downscaled', downscaled.shape)
        # 融合两者
        out = self.fade_in(alpha, downscaled, out)
        print('out', out.shape)
        print('*************************')
        # 后续各级继续 conv 下采样
        for step in range(cur_step + 1, len(self.prog_blocks)):
            print('step', step)
            out = self.prog_blocks[step](out)
            print('out', out.shape)
            out = self.avg_pool(out)
            print('out', out.shape)
        print('++++++++++++++++++++++++')
        out = self.minibatch_std(out) # [64, 513, 4, 4]
        print('out', out.shape)
        out = self.final_block(out).view(out.size(0), -1) # [64, 1]
        print('out', out.shape)
        return out



























