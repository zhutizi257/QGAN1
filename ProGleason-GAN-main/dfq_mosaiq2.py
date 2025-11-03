# 库导入
import math
import os
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
from torchvision import datasets, transforms
from sklearn.decomposition import PCA
from PIL import Image
import matplotlib.pyplot as plt


# 创建运行目录
def create_run_directory():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"hierarchical_qgan_{timestamp}"
    os.makedirs(f"{run_dir}/models", exist_ok=True)
    os.makedirs(f"{run_dir}/logs", exist_ok=True)
    os.makedirs(f"{run_dir}/images", exist_ok=True)
    return run_dir


RUN_DIR = create_run_directory()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 量子设备
dev_global = qml.device("lightning.qubit", wires=8)
dev_local = qml.device("lightning.qubit", wires=12)
dev_attention = qml.device("lightning.qubit", wires=10)


# 1. 全局结构生成器
class QuantumStructureGenerator(nn.Module):
    def __init__(self, n_qubits=8, depth=4):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.params = nn.Parameter(torch.randn(depth, n_qubits) * 0.1)

    @qml.qnode(dev_global, interface="torch", diff_method="parameter-shift")
    def global_circuit(self, noise, params):
        # 噪声编码
        for i in range(self.n_qubits):
            qml.RY(noise[i], wires=i)

        # 全局结构层
        for layer in range(self.depth):
            # 全连接旋转
            for i in range(self.n_qubits):
                qml.RY(params[layer, i], wires=i)

            # 全局纠缠模式
            for i in range(self.n_qubits):
                qml.CNOT(wires=[i, (i + 1) % self.n_qubits])

        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def forward(self, noise):
        batch_outputs = []
        for n in noise:
            output = self.global_circuit(n, self.params)
            batch_outputs.append(torch.tensor(output, dtype=torch.float32))
        return torch.stack(batch_outputs)


# 2. 局部细节生成器
class QuantumDetailGenerator(nn.Module):
    def __init__(self, n_qubits=12, depth=6):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.params = nn.Parameter(torch.randn(depth, n_qubits) * 0.1)

    @qml.qnode(dev_local, interface="torch", diff_method="parameter-shift")
    def detail_circuit(self, combined_input, params):
        # 编码组合输入
        for i in range(min(len(combined_input), self.n_qubits)):
            qml.RY(combined_input[i], wires=i)

        # 细节生成层
        for layer in range(self.depth):
            # 局部旋转
            for i in range(self.n_qubits):
                qml.RY(params[layer, i], wires=i)
                qml.RZ(params[layer, i] * 0.5, wires=i)

            # 局部纠缠
            for i in range(0, self.n_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            for i in range(1, self.n_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])

        return [qml.expval(qml.PauliX(i)) for i in range(self.n_qubits)]

    def forward(self, combined_input):
        batch_outputs = []
        for inp in combined_input:
            output = self.detail_circuit(inp, self.params)
            batch_outputs.append(torch.tensor(output, dtype=torch.float32))
        return torch.stack(batch_outputs)


# 3. 量子注意力机制
class QuantumAttentionMechanism(nn.Module):
    def __init__(self, n_qubits=10):
        super().__init__()
        self.n_qubits = n_qubits
        self.attention_params = nn.Parameter(torch.randn(3, n_qubits) * 0.1)

    @qml.qnode(dev_attention, interface="torch", diff_method="parameter-shift")
    def attention_circuit(self, global_feat, local_feat, params):
        # 编码全局和局部特征
        n_global = min(len(global_feat), 4)
        n_local = min(len(local_feat), 4)

        for i in range(n_global):
            qml.RY(global_feat[i], wires=i)
        for i in range(n_local):
            qml.RY(local_feat[i], wires=i + 4)

        # 注意力计算层
        for layer in range(3):
            # 全局-局部交互
            for i in range(4):
                qml.CRY(params[layer, i], wires=[i, i + 4])

            # 自注意力
            for i in range(8):
                qml.RY(params[layer, i % self.n_qubits], wires=i)

            # 交叉注意力
            for i in range(4):
                qml.CNOT(wires=[i, i + 4])

        return [qml.expval(qml.PauliY(i)) for i in range(8)]

    def forward(self, global_features, local_features):
        batch_outputs = []
        for g_feat, l_feat in zip(global_features, local_features):
            attention_output = self.attention_circuit(g_feat, l_feat, self.attention_params)
            batch_outputs.append(torch.tensor(attention_output, dtype=torch.float32))
        return torch.stack(batch_outputs)


# 4. 分层量子生成器（主模型）
class HierarchicalQuantumGAN(nn.Module):
    def __init__(self, final_dim=40):
        super().__init__()
        # 三个量子组件
        self.global_generator = QuantumStructureGenerator(n_qubits=8, depth=4)
        self.local_generator = QuantumDetailGenerator(n_qubits=12, depth=6)
        self.quantum_attention = QuantumAttentionMechanism(n_qubits=10)

        # 经典后处理网络
        self.post_processor = nn.Sequential(
            nn.Linear(8, 64),  # 注意力输出维度是8
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, final_dim),
            nn.Tanh()
        )

    def forward(self, noise):
        # 第一阶段：全局结构生成
        global_features = self.global_generator(noise[:, :8])

        # 第二阶段：组合输入生成局部细节
        combined_input = torch.cat([noise[:, 8:20], global_features], dim=1)
        local_features = self.local_generator(combined_input)

        # 第三阶段：量子注意力融合
        attended_features = self.quantum_attention(global_features, local_features)

        # 第四阶段：经典后处理
        final_output = self.post_processor(attended_features)

        return final_output


# 5. 改进的判别器
class HierarchicalDiscriminator(nn.Module):
    def __init__(self, input_dim=40):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


# 训练函数
def train_hierarchical_qgan():
    print("开始训练分层量子生成对抗网络...")

    # 数据加载（以MNIST为例）
    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST('../mnist', download=True, train=True,
                       transform=transforms.Compose([
                           transforms.ToTensor(),
                           transforms.Lambda(torch.flatten),
                       ])),
        batch_size=10000, shuffle=True
    )

    # 提取特定类别数据
    train_data = []
    target_class = 5
    for (data, labels) in train_loader:
        for x, y in zip(data, labels):
            if y == target_class:
                train_data.append(x.numpy())

    # PCA降维
    train_data = np.array(train_data)
    pca = PCA(n_components=40)
    pca_data = pca.fit_transform(train_data)

    # 数据标准化
    pca_data = (pca_data - pca_data.mean()) / pca_data.std()

    dataloader = torch.utils.data.DataLoader(
        torch.tensor(pca_data, dtype=torch.float32),
        batch_size=8, shuffle=True, drop_last=True
    )

    # 初始化模型
    generator = HierarchicalQuantumGAN().to(device)
    discriminator = HierarchicalDiscriminator().to(device)

    # 优化器
    optG = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optD = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    criterion = nn.BCELoss()

    # 训练日志
    log_file = open(f"{RUN_DIR}/logs/training_log.txt", 'w')
    log_file.write("epoch,step,g_loss,d_loss\n")

    # 训练循环
    num_epochs = 100
    noise_dim = 20  # 8 for global + 12 for local details

    for epoch in range(num_epochs):
        for step, real_data in enumerate(dataloader):
            batch_size = real_data.size(0)
            real_data = real_data.to(device)

            # 训练判别器
            discriminator.zero_grad()

            # 真实数据
            real_labels = torch.ones(batch_size, 1, device=device)
            real_output = discriminator(real_data)
            d_loss_real = criterion(real_output, real_labels)

            # 生成数据
            noise = torch.randn(batch_size, noise_dim, device=device)
            fake_data = generator(noise)
            fake_labels = torch.zeros(batch_size, 1, device=device)
            fake_output = discriminator(fake_data.detach())
            d_loss_fake = criterion(fake_output, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optD.step()

            # 训练生成器
            generator.zero_grad()
            fake_output = discriminator(fake_data)
            g_loss = criterion(fake_output, real_labels)
            g_loss.backward()
            optG.step()

            # 记录日志
            log_file.write(f"{epoch},{step},{g_loss.item():.4f},{d_loss.item():.4f}\n")
            log_file.flush()

            if step % 50 == 0:
                print(f"Epoch {epoch}, Step {step}: G_Loss={g_loss.item():.4f}, D_Loss={d_loss.item():.4f}")

                # 保存生成的图像样本
                with torch.no_grad():
                    test_noise = torch.randn(1, noise_dim, device=device)
                    test_output = generator(test_noise).cpu().numpy()
                    test_image = pca.inverse_transform(test_output)
                    test_image = test_image.reshape(28, 28)
                    test_image = (test_image - test_image.min()) / (test_image.max() - test_image.min())

                    img = Image.fromarray((test_image * 255).astype(np.uint8))
                    img.save(f"{RUN_DIR}/images/epoch_{epoch}_step_{step}.png")


        # 保存模型检查点
        if epoch % 20 == 0:
            torch.save(generator.state_dict(), f"{RUN_DIR}/models/generator_epoch_{epoch}.pth")
            torch.save(discriminator.state_dict(), f"{RUN_DIR}/models/discriminator_epoch_{epoch}.pth")

    log_file.close()
    print(f"训练完成！结果保存在: {RUN_DIR}")


if __name__ == "__main__":
    train_hierarchical_qgan()
