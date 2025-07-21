import pennylane as qml  # 量子计算框架
import numpy as np       # 数值计算库
import torch             # PyTorch深度学习框架
import torch.nn as nn    # PyTorch神经网络模块
import torch.nn.functional as F  # PyTorch函数操作（如激活函数）

image_shape = 28  # 图像尺寸（MNIST为28x28）

class HybridLayer(nn.Module):
    """混合量子-经典神经网络层"""
    def __init__(self, in_features, out_features, spectrum_layer, use_noise, bias=True, idx=0):
        super().__init__()
        self.idx = idx
        self.clayer = nn.Linear(in_features, out_features, bias=bias)  # 经典线性层
        self.norm = nn.BatchNorm1d(out_features)  # 批归一化
        self.qlayer = QuantumLayer(out_features, spectrum_layer, use_noise)  # 量子层

    def forward(self, x):
        x1 = self.clayer(x)  # 经典线性变换
        out = self.qlayer(x1)  # 量子计算
        return out


class QuantumLayer(nn.Module):
    """量子神经网络层"""
    def __init__(self, in_features, spectrum_layer, use_noise):
        super().__init__()
        self.in_features = in_features  # 输入特征数（量子比特数）
        self.n_layer = spectrum_layer   # 量子电路层数
        self.use_noise = use_noise      # 是否添加噪声

        def _circuit(inputs, weights1, weights2):
            """定义量子电路"""
            # 多量子比特纠缠层
            for i in range(self.n_layer):
                qml.StronglyEntanglingLayers(weights1[i], wires=range(self.in_features), imprimitive=qml.ops.CZ)
                # 数据编码：用输入参数旋转量子比特
                for j in range(self.in_features):
                    qml.RZ(inputs[j], wires=j)
            # 最终纠缠层
            qml.StronglyEntanglingLayers(weights2, wires=range(self.in_features), imprimitive=qml.ops.CZ)

            # 可选：添加随机噪声
            if self.use_noise != 0:
                for i in range(self.in_features):
                    rand_angle = np.pi + self.use_noise * np.random.rand()
                    qml.RX(rand_angle, wires=i)

            # 测量所有量子比特的Pauli-Z期望值
            res = []
            for i in range(self.in_features):
                res.append(qml.expval(qml.PauliZ(i)))
            return res

        # 创建量子设备（使用默认模拟器）
        torch_device = qml.device('default.qubit', wires=in_features)
        # 定义可训练参数的形状
        weight_shape = {"weights1": (self.n_layer, 2, in_features, 3), "weights2": (2, in_features, 3)}

        # 将量子电路包装为可自动微分的QNode
        self.qnode = qml.QNode(_circuit, torch_device, diff_method="backprop", interface="torch")
        # 转换为PyTorch兼容的层
        self.qnn = qml.qnn.TorchLayer(self.qnode, weight_shape)

    def forward(self, x):
        orgin_shape = list(x.shape[0:-1]) + [-1]  # 保留原始形状（除最后一维）
        if len(orgin_shape) > 2:
            x = x.reshape((-1, self.in_features))  # 展平输入以适应量子比特数
        out = self.qnn(x)  # 执行量子计算
        return out.reshape(orgin_shape)  # 恢复原始形状


class PQWGAN_CC():
    """量子-经典混合WGAN模型（经典判别器）"""
    def __init__(self, image_size, channels, in_features, hidden_features, hidden_layers, out_features, spectrum_layer, use_noise, outermost_linear=True):
        self.image_shape = (channels, image_size, image_size)  # 图像形状（通道,高,宽）
        self.critic = self.ClassicalCritic(self.image_shape)  # 经典判别器
        self.generator = self.Hybridren(in_features, hidden_features, hidden_layers, out_features, spectrum_layer, use_noise, outermost_linear=True)  # 混合生成器

    class ClassicalCritic(nn.Module):
        """经典判别器（Critic）"""
        def __init__(self, image_shape):
            super().__init__()
            self.image_shape = image_shape
            # 全连接层定义
            self.fc1 = nn.Linear(int(np.prod(self.image_shape)), 512)  # 展平图像输入
            self.fc2 = nn.Linear(512, 256)
            self.fc3 = nn.Linear(256, 1)  # 输出标量分数（Wasserstein距离）

        def forward(self, x):
            x = x.view(x.shape[0], -1)  # 展平图像
            x = F.leaky_relu(self.fc1(x), 0.2)  # LeakyReLU激活
            x = F.leaky_relu(self.fc2(x), 0.2)
            return self.fc3(x)  # 输出未激活的分数

    class Hybridren(nn.Module):
        """混合量子-经典生成器"""
        def __init__(self, in_features, hidden_features, hidden_layers, out_features, spectrum_layer, use_noise, outermost_linear=True):
            super().__init__()
            self.net = []
            # 添加初始混合层
            self.net.append(HybridLayer(in_features, hidden_features, spectrum_layer, use_noise, idx=1))

            # 添加隐藏层
            for i in range(hidden_layers):
                self.net.append(HybridLayer(hidden_features, hidden_features, spectrum_layer, use_noise, idx=i + 2))

            # 输出层配置
            if outermost_linear:
                final_linear = nn.Linear(hidden_features, 128)  # 纯经典输出层
            else:
                final_linear = HybridLayer(hidden_features, out_features, spectrum_layer, use_noise)  # 混合输出层

            # 后续经典全连接层（扩展维度）
            final_linear_1 = nn.Linear(128, 512)
            final_linear_2 = nn.Linear(512, 256)
            final_linear_3 = nn.Linear(256, int(np.prod(image_shape*image_shape)))  # 输出展平图像
            self.net.append(final_linear)
            self.net.append(final_linear_1)
            self.net.append(final_linear_2)
            self.net.append(final_linear_3)
            self.net = nn.Sequential(*self.net)  # 组合所有层

        def forward(self, coords):
            coords = coords.clone().detach().requires_grad_(True)  # 保留输入梯度
            output = self.net(coords)  # 前向传播
            final_out_new = output.view(output.shape[0], 1, image_shape, image_shape)  # 重塑为图像格式
            return final_out_new


if __name__ == "__main__":
    # gan = PQWGAN_CC(image_size=28, channels=1, in_features=6, out_features=1,
    #                 hidden_features=6, hidden_layers=2,
    #                 spectrum_layer=2, use_noise=args.use_noise)

    # gan = PQWGAN_QC(image_size=28, channels=1, n_generators=4, n_gen_qubits=6,
    #                 n_ancillas=1, n_gen_layers=2, patch_shape=[None, None], n_critic_qubits=10,
    #                 n_critic_layers=175)
    # gan = PQWGAN_QC(image_size=image_size, channels=channels, n_generators=patches, n_gen_qubits=qubits,
    #                 n_ancillas=ancillas, n_gen_layers=layers, patch_shape=patch_shape, n_critic_qubits=10,
    #                 n_critic_layers=175)
    # 测试生成器的量子电路绘制
    gen = PQWGAN_CC(image_size=16, channels=1, n_generators=16, n_qubits=5, n_ancillas=1, n_layers=1).generator
    print(qml.draw(gen.qnode)(torch.rand(5), torch.rand(1, 5, 3)))  # 绘制量子电路图