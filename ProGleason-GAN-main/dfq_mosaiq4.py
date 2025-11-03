# 库导入
import math
import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pennylane as qml
from torchvision import datasets, transforms
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
from matplotlib import cm
from scipy.linalg import sqrtm
from sklearn.decomposition import PCA
import argparse
from torch.nn.utils import spectral_norm
from PIL import Image
import datetime
import json


# 参数解析器
parser = argparse.ArgumentParser()
parser.add_argument('--mode', dest='mode', type=str, default='train', help='运行模式：train或test')
parser.add_argument('--tr1', dest='trained_model1', type=str, default='None', help='第一个训练模型名称')
parser.add_argument('--tr2', dest='trained_model2', type=str, default='None', help='第二个训练模型名称')
parser.add_argument('--ds', dest='dataset', type=str, default='MNIST', help='数据集：MNIST或Fashion')
parser.add_argument('--ds_class', dest='ds_class', type=int, default=5, help='数据集类别')
parser.add_argument('--env', dest='env', type=str, default='simulation', help='环境：simulation或Real')
parser.add_argument('--epochs', dest='epochs', type=int, default=500, help='训练轮数')
parser.add_argument('--batch_size', dest='batch_size', type=int, default=8, help='批次大小')

args = parser.parse_args()


# 创建基于时间的运行目录
def create_run_directory():
    """创建基于当前时间的运行目录"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"run_{timestamp}_class_{args.ds_class}_{args.dataset}"

    # 创建子目录
    os.makedirs(f"{run_dir}/generated_images", exist_ok=True)
    os.makedirs(f"{run_dir}/models", exist_ok=True)
    os.makedirs(f"{run_dir}/logs", exist_ok=True)
    os.makedirs(f"{run_dir}/plots", exist_ok=True)

    return run_dir


# 创建运行目录
RUN_DIR = create_run_directory()
print(f"运行目录: {RUN_DIR}")


# 实时日志记录器
class RealTimeLogger:
    def __init__(self, run_dir, label_name):
        self.run_dir = run_dir
        self.label_name = label_name
        self.log_files = {}

        # 初始化日志文件
        self.init_log_files()

    def init_log_files(self):
        """初始化所有日志文件"""
        log_dir = f"{self.run_dir}/logs"

        # 训练损失日志
        self.log_files['gen_loss'] = open(f"{log_dir}/gen_loss_{self.label_name}.txt", 'w')
        self.log_files['disc_loss'] = open(f"{log_dir}/disc_loss_{self.label_name}.txt", 'w')

        # 噪声边界日志
        self.log_files['noise_bounds'] = open(f"{log_dir}/noise_bounds_{self.label_name}.txt", 'w')

        # 评估指标日志
        self.log_files['metrics'] = open(f"{log_dir}/metrics_{self.label_name}.txt", 'w')
        self.log_files['metrics'].write("epoch,step,fid,diversity,coverage,noise_bound\n")

        # 训练进度日志
        self.log_files['progress'] = open(f"{log_dir}/training_progress_{self.label_name}.txt", 'w')

        # 配置信息
        config_file = f"{log_dir}/config_{self.label_name}.json"
        config = {
            'dataset': args.dataset,
            'class': args.ds_class,
            'environment': args.env,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'timestamp': datetime.datetime.now().isoformat(),
            'n_qubits': 5,
            'q_depth': 6,
            'n_generators': 8,
            'pca_dims': 40
        }
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

    def log_loss(self, loss_type, loss_value, step):
        """记录损失值"""
        if loss_type in self.log_files:
            self.log_files[loss_type].write(f"{step},{loss_value}\n")
            self.log_files[loss_type].flush()

    def log_noise_bound(self, noise_bound, step):
        """记录噪声边界"""
        self.log_files['noise_bounds'].write(f"{step},{noise_bound}\n")
        self.log_files['noise_bounds'].flush()

    def log_metrics(self, epoch, step, fid, diversity, coverage, noise_bound):
        """记录评估指标"""
        self.log_files['metrics'].write(f"{epoch},{step},{fid},{diversity},{coverage},{noise_bound}\n")
        self.log_files['metrics'].flush()

    def log_progress(self, message):
        """记录训练进度信息"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.log_files['progress'].write(f"[{timestamp}] {message}\n")
        self.log_files['progress'].flush()

    def close_all(self):
        """关闭所有日志文件"""
        for file_handle in self.log_files.values():
            if hasattr(file_handle, 'close'):
                file_handle.close()


def scale_data(data, scale=None, dtype=np.float32):
    """将数据缩放到指定范围"""
    if scale is None:
        scale = [-1, 1]
    min_data, max_data = [float(np.min(data)), float(np.max(data))]
    min_scale, max_scale = [float(scale[0]), float(scale[1])]
    data = ((max_scale - min_scale) * (data - min_data) / (max_data - min_data)) + min_scale
    return data.astype(dtype)

def read_losses_from_file(file_path):
    """从txt文件读取损失数据"""
    losses = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 2:
                    losses.append(float(parts[1]))
        return losses
    except FileNotFoundError:
        print(f"找不到文件: {file_path}")
        return []


def read_metrics_from_file(file_path):
    """从txt文件读取评估指标"""
    metrics = []
    try:
        with open(file_path, 'r') as f:
            next(f)  # 跳过标题行
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 6:
                    metrics.append({
                        'epoch': int(parts[0]),
                        'step': int(parts[1]),
                        'fid': float(parts[2]),
                        'diversity': float(parts[3]),
                        'coverage': float(parts[4]),
                        'noise_bound': float(parts[5])
                    })
        return metrics
    except FileNotFoundError:
        print(f"找不到文件: {file_path}")
        return []


def plot_training_results(run_dir, label_name):
    """绘制训练结果"""
    log_dir = f"{run_dir}/logs"
    plot_dir = f"{run_dir}/plots"

    # 读取损失数据
    gen_losses = read_losses_from_file(f"{log_dir}/gen_loss_{label_name}.txt")
    disc_losses = read_losses_from_file(f"{log_dir}/disc_loss_{label_name}.txt")

    # 读取噪声边界数据
    noise_bounds = []
    try:
        with open(f"{log_dir}/noise_bounds_{label_name}.txt", 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 2:
                    noise_bounds.append(float(parts[1]))
    except FileNotFoundError:
        noise_bounds = []

    # 读取评估指标
    metrics = read_metrics_from_file(f"{log_dir}/metrics_{label_name}.txt")

    # 绘制训练曲线
    plt.figure(figsize=(15, 10))

    # 损失曲线
    plt.subplot(2, 3, 1)
    if gen_losses:
        plt.plot(gen_losses, label='生成器损失', alpha=0.7)
    if disc_losses:
        plt.plot(disc_losses, label='判别器损失', alpha=0.7)
    plt.xlabel('步骤')
    plt.ylabel('损失')
    plt.title('训练损失')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 噪声边界
    plt.subplot(2, 3, 2)
    if noise_bounds:
        plt.plot(noise_bounds)
    plt.xlabel('步骤')
    plt.ylabel('噪声上界')
    plt.title('自适应噪声边界')
    plt.grid(True, alpha=0.3)

    # FID分数
    plt.subplot(2, 3, 3)
    if metrics:
        fid_scores = [m['fid'] for m in metrics]
        steps = [m['step'] for m in metrics]
        plt.plot(steps, fid_scores, marker='o', markersize=3)
    plt.xlabel('步骤')
    plt.ylabel('FID分数')
    plt.title('FID分数随时间变化')
    plt.grid(True, alpha=0.3)

    # 多样性分数
    plt.subplot(2, 3, 4)
    if metrics:
        diversity_scores = [m['diversity'] for m in metrics]
        steps = [m['step'] for m in metrics]
        plt.plot(steps, diversity_scores, marker='o', markersize=3, color='green')
    plt.xlabel('步骤')
    plt.ylabel('多样性分数')
    plt.title('多样性分数随时间变化')
    plt.grid(True, alpha=0.3)

    # 覆盖率分数
    plt.subplot(2, 3, 5)
    if metrics:
        coverage_scores = [m['coverage'] for m in metrics]
        steps = [m['step'] for m in metrics]
        plt.plot(steps, coverage_scores, marker='o', markersize=3, color='red')
    plt.xlabel('步骤')
    plt.ylabel('覆盖率分数')
    plt.title('覆盖率分数随时间变化')
    plt.grid(True, alpha=0.3)

    # 损失分布
    plt.subplot(2, 3, 6)
    if gen_losses and disc_losses:
        plt.hist(gen_losses, bins=50, alpha=0.7, label='生成器损失', density=True)
        plt.hist(disc_losses, bins=50, alpha=0.7, label='判别器损失', density=True)
    plt.xlabel('损失值')
    plt.ylabel('密度')
    plt.title('损失分布')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{plot_dir}/training_results_{label_name}.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 保存总结统计
    summary_file = f"{log_dir}/training_summary_{label_name}.txt"
    with open(summary_file, 'w') as f:
        f.write("训练总结\n")
        f.write("=" * 30 + "\n")
        f.write(f"数据集: {args.dataset}\n")
        f.write(f"类别: {args.ds_class}\n")
        f.write(f"总训练步数: {len(gen_losses) if gen_losses else 0}\n")

        if gen_losses:
            f.write(f"最终生成器损失: {gen_losses[-1]:.4f}\n")
            f.write(f"平均生成器损失: {np.mean(gen_losses):.4f}\n")

        if disc_losses:
            f.write(f"最终判别器损失: {disc_losses[-1]:.4f}\n")
            f.write(f"平均判别器损失: {np.mean(disc_losses):.4f}\n")

        if metrics:
            best_fid = min(m['fid'] for m in metrics)
            f.write(f"最佳FID分数: {best_fid:.4f}\n")
            f.write(f"最终多样性分数: {metrics[-1]['diversity']:.4f}\n")
            f.write(f"最终覆盖率分数: {metrics[-1]['coverage']:.4f}\n")

        if noise_bounds:
            f.write(f"最终噪声边界: {noise_bounds[-1]:.4f}\n")

# 保存和加载工具函数
def save_model(model, model_type, epoch, run_dir, label_name, is_best=False):
    """保存模型"""
    model_dir = f"{run_dir}/models"
    if is_best:
        filename = f"best_{model_type}_{label_name}.pth"
    else:
        filename = f"{model_type}_{label_name}_epoch_{epoch}.pth"

    torch.save(model.state_dict(), f"{model_dir}/{filename}")


def save_generated_images(images, epoch, counter, run_dir, label_name):
    """保存生成的图像"""
    if len(images) == 0:
        return

    # 取批次中的第一张图像
    im = np.reshape(images[0], [28, 28])

    # 对图像进行阈值处理以便更好地可视化
    new_im = np.zeros([28, 28])
    for i in range(28):
        for j in range(28):
            new_im[i][j] = 1.0 if im[i][j] > 0.5 else 0.0

    # 保存为PNG
    pil_image = Image.fromarray(np.uint8(255 - (new_im * 255)))
    pil_image.save(f"{run_dir}/generated_images/{label_name}_epoch_{epoch}_step_{counter}.png")


def load_training_data(file_path):
    """从txt文件加载训练数据"""
    data = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) == 2:
                    data.append((int(parts[0]), float(parts[1])))
        return data
    except FileNotFoundError:
        return []

# 数据加载
if args.dataset == 'MNIST':
    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST('../mnist', download=True, train=True,
                       transform=transforms.Compose([
                           torchvision.transforms.ToTensor(),
                           transforms.Lambda(torch.flatten),
                       ])),
        batch_size=10000, shuffle=True
    )
elif args.dataset == 'Fashion':
    train_loader = torch.utils.data.DataLoader(
        datasets.FashionMNIST('../fashion', download=True, train=True,
                              transform=transforms.Compose([
                                  torchvision.transforms.ToTensor(),
                                  transforms.Lambda(torch.flatten),
                              ])),
        batch_size=10000, shuffle=True
    )

train_data = []
label_to_keep = args.ds_class
label_to_keep_name = str(label_to_keep)


def calculate_fid(act1, act2):
    """计算弗雷歇初始距离"""
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid


for (data, labels) in train_loader:
    for x, y in zip(data, labels):
        if y == label_to_keep:
            train_data.append(x.numpy())

# 数据预处理
train_data = scale_data(np.array(train_data), [0, 1])
image_size = 5
batch_size = args.batch_size
pca_dims = 40
n_qubits = 20  # 增加量子比特数以支持分层架构
q_depth = 6
n_generators = 8

# PCA变换
pca = PCA(n_components=pca_dims)
pca_data_full = pca.fit_transform(train_data)

# 改进的排序策略
ordering = []
for i in range(8):
    k = 4 * i
    l = [i, 39 - k, 38 - k, 37 - k, 36 - k]
    ordering.append(l)

pca_min, pca_max = np.min(pca_data_full), np.max(pca_data_full)
full_train_data = [(i, j) for i, j in zip(scale_data(pca_data_full), train_data)]

dataloader = torch.utils.data.DataLoader(
    scale_data(pca_data_full), batch_size=batch_size, shuffle=True, drop_last=True
)

# 设备设置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 创建不同的量子设备
global_dev = qml.device("lightning.qubit", wires=8)
local_dev = qml.device("lightning.qubit", wires=12)
attention_dev = qml.device("lightning.qubit", wires=10)
style_dev = qml.device("lightning.qubit", wires=6)


# 改进的判别器（使用谱归一化）
class ImprovedDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            spectral_norm(nn.Linear(pca_dims, 128)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(128, 64)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(64, 32)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(32, 1)),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)


# 全局结构量子生成器
class QuantumStructureGenerator(nn.Module):
    """全局结构生成器 - 生成低分辨率的全局特征"""

    def __init__(self, n_qubits=8, depth=4, output_dim=64):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.output_dim = output_dim

        # 量子参数
        self.q_params = nn.Parameter(
            torch.randn(depth, n_qubits) * 0.1,
            requires_grad=True
        )

        # 经典后处理网络
        self.post_process = nn.Sequential(
            nn.Linear(n_qubits, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
            nn.Tanh()
        )

    @qml.qnode(global_dev, interface="torch", diff_method="parameter-shift")
    def quantum_circuit(self, noise, params):
        """全局结构量子电路"""
        # 噪声编码
        for i in range(self.n_qubits):
            qml.RY(noise[i], wires=i)

        # 变分层 - 重点是全局纠缠
        for layer in range(self.depth):
            # 局部旋转
            for qubit in range(self.n_qubits):
                qml.RY(params[layer, qubit], wires=qubit)
                qml.RZ(params[layer, qubit] * 0.5, wires=qubit)

            # 全局纠缠模式 - 用于捕获全局结构
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    if (i + j) % 3 == 0:  # 稀疏连接避免过度纠缠
                        qml.CRY(params[layer, i] * 0.1, wires=[i, j])

        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def forward(self, noise):
        batch_size = noise.shape[0]
        quantum_outputs = []

        for i in range(batch_size):
            q_out = self.quantum_circuit(noise[i], self.q_params)
            quantum_outputs.append(torch.stack(q_out))

        quantum_batch = torch.stack(quantum_outputs)
        return self.post_process(quantum_batch)


# 局部细节量子生成器
class QuantumDetailGenerator(nn.Module):
    """局部细节生成器 - 基于全局特征生成高分辨率细节"""

    def __init__(self, n_qubits=12, depth=6, global_dim=64, output_dim=128):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.global_dim = global_dim

        # 量子参数
        self.q_params = nn.Parameter(
            torch.randn(depth, n_qubits) * 0.1,
            requires_grad=True
        )

        # 全局特征预处理
        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, n_qubits),
            nn.Tanh()
        )

        # 经典后处理网络
        self.post_process = nn.Sequential(
            nn.Linear(n_qubits, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

    @qml.qnode(local_dev, interface="torch", diff_method="parameter-shift")
    def quantum_circuit(self, noise, global_features, params):
        """局部细节量子电路"""
        # 噪声编码
        for i in range(len(noise)):
            qml.RY(noise[i], wires=i)

        # 全局特征编码
        for i in range(len(global_features)):
            qml.RZ(global_features[i], wires=i % self.n_qubits)

        # 变分层 - 重点是局部细节
        for layer in range(self.depth):
            # 局部旋转
            for qubit in range(self.n_qubits):
                qml.RY(params[layer, qubit], wires=qubit)
                qml.RX(params[layer, qubit] * 0.7, wires=qubit)

            # 局部纠缠模式 - 用于生成精细细节
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # 条件纠缠 - 基于全局特征
            if layer % 2 == 0:
                for i in range(0, self.n_qubits - 2, 2):
                    qml.CRZ(params[layer, i] * 0.3, wires=[i, i + 2])

        return [qml.expval(qml.PauliY(i)) for i in range(self.n_qubits)]

    def forward(self, noise_and_global):
        # 分离噪声和全局特征
        noise = noise_and_global[:, :self.n_qubits]
        global_features_raw = noise_and_global[:, self.n_qubits:]

        # 处理全局特征
        global_features = self.global_encoder(global_features_raw)

        batch_size = noise.shape[0]
        quantum_outputs = []

        for i in range(batch_size):
            q_out = self.quantum_circuit(noise[i], global_features[i], self.q_params)
            quantum_outputs.append(torch.stack(q_out))

        quantum_batch = torch.stack(quantum_outputs)
        return self.post_process(quantum_batch)


# 量子注意力机制
class QuantumAttentionMechanism(nn.Module):
    """基于量子纠缠的注意力机制"""

    def __init__(self, n_qubits=10, global_dim=64, local_dim=128):
        super().__init__()
        self.n_qubits = n_qubits
        self.global_dim = global_dim
        self.local_dim = local_dim

        # 量子注意力参数
        self.attention_params = nn.Parameter(
            torch.randn(3, n_qubits) * 0.1,
            requires_grad=True
        )

        # 特征投影层
        self.query_proj = nn.Linear(global_dim, n_qubits)
        self.key_proj = nn.Linear(local_dim, n_qubits)
        self.value_proj = nn.Linear(local_dim, n_qubits)

        # 输出处理
        self.output_proj = nn.Sequential(
            nn.Linear(n_qubits, local_dim),
            nn.LayerNorm(local_dim),
            nn.ReLU()
        )

    @qml.qnode(attention_dev, interface="torch", diff_method="parameter-shift")
    def attention_circuit(self, query, key, value, params):
        """量子注意力电路"""
        # 编码query, key, value到不同的量子比特组
        qubits_per_group = self.n_qubits // 3

        # Query编码
        for i in range(qubits_per_group):
            qml.RY(query[i], wires=i)

        # Key编码
        for i in range(qubits_per_group):
            qml.RY(key[i], wires=i + qubits_per_group)

        # Value编码
        for i in range(qubits_per_group):
            qml.RY(value[i], wires=i + 2 * qubits_per_group)

        # 量子注意力计算
        for layer in range(3):
            # Query-Key交互
            for i in range(qubits_per_group):
                qml.CRY(params[layer, i], wires=[i, i + qubits_per_group])

            # Key-Value交互
            for i in range(qubits_per_group):
                qml.CRY(params[layer, i + qubits_per_group],
                        wires=[i + qubits_per_group, i + 2 * qubits_per_group])

            # 全局纠缠
            for i in range(self.n_qubits - 1):
                if layer == 1:  # 只在中间层进行全局纠缠
                    qml.CRZ(params[layer, i] * 0.1, wires=[i, (i + 1) % self.n_qubits])

        # 测量所有量子比特
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def forward(self, global_features, local_features):
        # 特征投影
        query = torch.tanh(self.query_proj(global_features))
        key = torch.tanh(self.key_proj(local_features))
        value = torch.tanh(self.value_proj(local_features))

        batch_size = global_features.shape[0]
        attention_outputs = []

        for i in range(batch_size):
            att_out = self.attention_circuit(
                query[i], key[i], value[i], self.attention_params
            )
            attention_outputs.append(torch.stack(att_out))

        attention_batch = torch.stack(attention_outputs)

        # 输出处理和残差连接
        output = self.output_proj(attention_batch)
        return output + local_features  # 残差连接


# 量子风格转换生成器
class QuantumStyleTransfer(nn.Module):
    """量子风格转换生成器"""

    def __init__(self, n_qubits=6, depth=3, feature_dim=128, style_dim=32):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth

        # 风格编码网络
        self.style_encoder = nn.Sequential(
            nn.Linear(style_dim, n_qubits),
            nn.Tanh()
        )

        # 特征编码网络
        self.feature_encoder = nn.Sequential(
            nn.Linear(feature_dim, n_qubits),
            nn.Tanh()
        )

        # 量子参数
        self.style_params = nn.Parameter(
            torch.randn(depth, n_qubits) * 0.1,
            requires_grad=True
        )

        # 输出处理
        self.output_proj = nn.Sequential(
            nn.Linear(n_qubits, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )

    @qml.qnode(style_dev, interface="torch", diff_method="parameter-shift")
    def style_circuit(self, features, style, params):
        """风格转换量子电路"""
        # 特征编码
        for i in range(self.n_qubits):
            qml.RY(features[i], wires=i)

        # 风格转换层
        for layer in range(self.depth):
            # 风格调制
            for i in range(self.n_qubits):
                qml.RZ(style[i] * params[layer, i], wires=i)

            # 特征变换
            for i in range(self.n_qubits):
                qml.RY(params[layer, i], wires=i)

            # 风格纠缠
            for i in range(self.n_qubits - 1):
                qml.CRY(style[i] * 0.2, wires=[i, i + 1])

        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def forward(self, features, style_code):
        # 编码
        encoded_features = self.feature_encoder(features)
        encoded_style = self.style_encoder(style_code)

        batch_size = features.shape[0]
        style_outputs = []

        for i in range(batch_size):
            style_out = self.style_circuit(
                encoded_features[i], encoded_style[i], self.style_params
            )
            style_outputs.append(torch.stack(style_out))

        style_batch = torch.stack(style_outputs)

        # 输出处理和残差连接
        output = self.output_proj(style_batch)
        return output + features  # 残差连接


# 分层量子生成架构
class HierarchicalQuantumGAN(nn.Module):
    """分层量子生成架构：从粗粒度到细粒度逐层生成"""

    def __init__(self, noise_dim=20, style_dim=32, final_output_dim=40):
        super().__init__()
        self.noise_dim = noise_dim
        self.style_dim = style_dim

        # 第一层：全局结构生成器（低分辨率）
        self.global_generator = QuantumStructureGenerator(
            n_qubits=8, depth=4, output_dim=64
        )

        # 第二层：局部细节生成器（高分辨率）
        self.local_generator = QuantumDetailGenerator(
            n_qubits=12, depth=6, global_dim=64, output_dim=128
        )

        # 第三层：风格转换生成器
        self.style_generator = QuantumStyleTransfer(
            n_qubits=6, depth=3, feature_dim=128, style_dim=style_dim
        )

        # 量子纠缠感知的注意力机制
        self.quantum_attention = QuantumAttentionMechanism(
            n_qubits=10, global_dim=64, local_dim=128
        )

        # 最终输出层
        self.final_output = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, final_output_dim),
            nn.Tanh()
        )

    def forward(self, noise, style_code=None):
        # 第一阶段：生成全局结构
        global_features = self.global_generator(noise[:, :8])

        # 第二阶段：基于全局结构生成局部细节
        local_input = torch.cat([noise[:, 8:], global_features], dim=1)
        local_features = self.local_generator(local_input)

        # 第三阶段：应用量子注意力机制
        attended_features = self.quantum_attention(global_features, local_features)

        # 第四阶段：风格转换（如果提供）
        if style_code is not None:
            styled_features = self.style_generator(attended_features, style_code)
        else:
            styled_features = attended_features

        # 最终输出
        final_output = self.final_output(styled_features)

        return final_output


# 改进的原始量子生成器（保持兼容性）
@qml.qnode(qml.device("lightning.qubit", wires=5), interface="torch", diff_method="parameter-shift")
def improved_quantum_circuit(noise, weights):
    weights = weights.reshape(q_depth, 5)

    # 用噪声进行更好的初始化
    for i in range(5):
        qml.RY(noise[i], wires=i)
        qml.RX(noise[i] * 0.5, wires=i)

    # 更有表达力的参数化层
    for layer in range(q_depth):
        # 单量子比特旋转
        for qubit in range(5):
            qml.RY(weights[layer][qubit], wires=qubit)
            qml.RZ(weights[layer][qubit] * 0.5, wires=qubit)

        # 纠缠层
        for qubit in range(4):
            qml.CNOT(wires=[qubit, (qubit + 1)])

        # 奇数层的额外纠缠
        if layer % 2 == 1:
            for qubit in range(0, 4, 2):
                if qubit + 1 < 5:
                    qml.CRY(weights[layer][qubit] * 0.3, wires=[qubit, qubit + 1])

    # 混合测量策略
    observables = []
    for i in range(5):
        if i % 2 == 0:
            observables.append(qml.expval(qml.PauliX(i)))
        else:
            observables.append(qml.expval(qml.PauliY(i)))

    return observables


# 原始量子生成器
class ImprovedQuantumGenerator(nn.Module):
    def __init__(self, n_generators, q_delta=1):
        super().__init__()

        # 更好的参数初始化
        self.q_params = nn.ParameterList([
            nn.Parameter(
                torch.normal(0, q_delta / np.sqrt(q_depth * 5),
                             size=(q_depth, 5)),
                requires_grad=True
            ) for _ in range(n_generators)
        ])

        # 经典后处理网络
        self.post_process = nn.Sequential(
            nn.Linear(n_generators * 5, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, pca_dims),
            nn.Tanh()
        )

        self.n_generators = n_generators

    def forward(self, x):
        batch_outputs = []

        for elem in x:
            quantum_outputs = []
            for params in self.q_params:
                q_out = improved_quantum_circuit(elem, params)
                quantum_outputs.extend(q_out)

            # 经典后处理
            quantum_tensor = torch.tensor(quantum_outputs, dtype=torch.float32, device=device)
            processed_output = self.post_process(quantum_tensor)
            batch_outputs.append(processed_output)

        return torch.stack(batch_outputs)


# WGAN-GP风格训练的梯度惩罚
def gradient_penalty(discriminator, real_data, fake_data, device, lambda_gp=10):
    batch_size = real_data.size(0)
    alpha = torch.rand(batch_size, 1, device=device)

    interpolated = alpha * real_data + (1 - alpha) * fake_data
    interpolated.requires_grad_(True)

    d_interpolated = discriminator(interpolated)

    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradient_norm = gradients.norm(2, dim=1)
    penalty = lambda_gp * ((gradient_norm - 1) ** 2).mean()

    return penalty


# 自适应训练类
class AdaptiveTrainer:
    def __init__(self, generator, discriminator, device, logger):
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        self.logger = logger

        # 使用更好参数的Adam优化器
        self.optG = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.optD = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

        # 学习率调度器
        self.schedulerG = optim.lr_scheduler.ExponentialLR(self.optG, gamma=0.98)
        self.schedulerD = optim.lr_scheduler.ExponentialLR(self.optD, gamma=0.98)

        # 损失函数
        self.criterion = nn.BCELoss()

        # 自适应训练的损失历史
        self.loss_history = {'G': [], 'D': []}

    def should_train_generator(self):
        """判断是否应该训练生成器"""
        if len(self.loss_history['D']) < 10:
            return True

        recent_d_loss = np.mean(self.loss_history['D'][-10:])
        recent_g_loss = np.mean(self.loss_history['G'][-10:])

        return recent_d_loss < recent_g_loss * 0.5

    def should_train_discriminator(self):
        """判断是否应该训练判别器"""
        if len(self.loss_history['G']) < 10:
            return True

        recent_d_loss = np.mean(self.loss_history['D'][-10:])
        recent_g_loss = np.mean(self.loss_history['G'][-10:])

        return recent_g_loss < recent_d_loss * 0.5

    def train_discriminator_step(self, real_data, fake_data, step):
        """训练判别器一步"""
        self.discriminator.zero_grad()

        batch_size = real_data.size(0)
        real_labels = torch.full((batch_size,), 1.0, dtype=torch.float, device=self.device)
        fake_labels = torch.full((batch_size,), 0.0, dtype=torch.float, device=self.device)

        # 在真实数据上训练
        output_real = self.discriminator(real_data).view(-1)
        errD_real = self.criterion(output_real, real_labels)

        # 在虚假数据上训练
        output_fake = self.discriminator(fake_data.detach()).view(-1)
        errD_fake = self.criterion(output_fake, fake_labels)

        # 梯度惩罚
        gp = gradient_penalty(self.discriminator, real_data, fake_data, self.device)

        # 判别器总损失
        errD = errD_real + errD_fake + gp
        errD.backward()
        self.optD.step()

        self.loss_history['D'].append(errD.item())
        # 实时记录损失
        self.logger.log_loss('disc_loss', errD.item(), step)
        return errD.item()

    def train_generator_step(self, fake_data, step):
        """训练生成器一步"""
        self.generator.zero_grad()

        batch_size = fake_data.size(0)
        real_labels = torch.full((batch_size,), 1.0, dtype=torch.float, device=self.device)

        output = self.discriminator(fake_data).view(-1)
        errG = self.criterion(output, real_labels)

        errG.backward()
        self.optG.step()

        self.loss_history['G'].append(errG.item())
        # 实时记录损失
        self.logger.log_loss('gen_loss', errG.item(), step)
        return errG.item()

    def step_schedulers(self):
        """步进学习率调度器"""
        self.schedulerG.step()
        self.schedulerD.step()


# 综合评估器
class QGANEvaluator:
    def __init__(self, pca, train_data):
        self.pca = pca
        self.train_data = train_data

    def comprehensive_evaluation(self, generator, noise_bound, n_samples=500):
        """综合评估模型性能"""
        with torch.no_grad():
            # 为分层架构生成更复杂的噪声
            if isinstance(generator, HierarchicalQuantumGAN):
                noise = torch.rand(n_samples, n_qubits, device=device) * noise_bound
            else:
                noise = torch.rand(n_samples, 5, device=device) * noise_bound

            generated_samples = generator(noise).detach().cpu().numpy()
            generated_images = self.pca.inverse_transform(generated_samples)

            metrics = {}

            # FID分数
            sample_size = min(n_samples, len(self.train_data))
            metrics['fid'] = calculate_fid(
                generated_images[:sample_size],
                self.train_data[:sample_size]
            )

            # 多样性分数
            metrics['diversity'] = self.calculate_diversity(generated_images)

            # 覆盖率（数据空间覆盖度）
            metrics['coverage'] = self.calculate_coverage(generated_images)

            return metrics

    def calculate_diversity(self, images):
        """计算生成图像的多样性"""
        if len(images) < 2:
            return 0

        pairwise_distances = []
        sample_size = min(100, len(images))  # 为了效率而采样
        indices = np.random.choice(len(images), sample_size, replace=False)

        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                dist = np.linalg.norm(images[indices[i]] - images[indices[j]])
                pairwise_distances.append(dist)

        return np.mean(pairwise_distances) if pairwise_distances else 0

    def calculate_coverage(self, generated_images):
        """计算生成图像对训练数据空间的覆盖程度"""
        # 使用基于最近邻的简单覆盖度量
        from sklearn.neighbors import NearestNeighbors

        # 在训练数据上拟合
        nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(self.train_data)

        # 为每个生成样本找到最近训练样本的距离
        distances, _ = nbrs.kneighbors(generated_images)

        # 覆盖率是平均距离的倒数（越接近训练数据 = 覆盖率越好）
        return 1.0 / (1.0 + np.mean(distances))


# 自适应噪声边界函数
def relu(x):
    """ReLU激活函数"""
    return x * (x > 0)


def get_noise_upper_bound(gen_loss, disc_loss, original_ratio, base_bound=math.pi / 8):
    """获取自适应噪声上界"""
    if original_ratio is None or original_ratio == 0:
        return base_bound

    R = disc_loss / (gen_loss + 1e-8)  # 添加小epsilon避免除零
    adaptive_component = (5 * math.pi / 8) * relu(np.tanh((R - original_ratio)))
    return base_bound + adaptive_component


# 主训练函数
def train_qgan():
    print("开始QGAN训练...")
    print(f"数据集: {args.dataset}, 类别: {args.ds_class}")
    print(f"设备: {device}, 环境: {args.env}")
    print(f"运行目录: {RUN_DIR}")

    # 初始化日志记录器
    logger = RealTimeLogger(RUN_DIR, label_to_keep_name)
    logger.log_progress(f"开始训练 - 数据集: {args.dataset}, 类别: {args.ds_class}")

    # 选择生成器类型
    use_hierarchical = getattr(args, 'use_hierarchical', False)

    if use_hierarchical:
        print("使用分层量子生成架构...")
        generator = HierarchicalQuantumGAN(
            noise_dim=n_qubits,
            style_dim=32,
            final_output_dim=pca_dims
        ).to(device)
    else:
        print("使用原始量子生成器...")
        generator = ImprovedQuantumGenerator(n_generators).to(device)

    discriminator = ImprovedDiscriminator().to(device)

    # 初始化训练器和评估器
    trainer = AdaptiveTrainer(generator, discriminator, device, logger)
    evaluator = QGANEvaluator(pca, train_data)

    # 训练参数
    num_iter = args.epochs
    noise_upper_bound = math.pi / 8
    original_ratio = None

    # 跟踪变量
    counter = 0

    # 最佳模型跟踪
    best_fid = float('inf')
    patience = 100
    patience_counter = 0

    logger.log_progress(f"开始训练{num_iter}轮...")

    try:
        for epoch in tqdm(range(num_iter), desc="训练进度"):
            epoch_g_losses = []
            epoch_d_losses = []

            for i, pca_data in enumerate(dataloader):
                real_data = pca_data.to(device).to(torch.float32)

                # 生成噪声和虚假数据
                if use_hierarchical:
                    # 为分层架构生成更多维度的噪声
                    noise = torch.rand(batch_size, n_qubits, device=device) * noise_upper_bound

                    # 50%概率添加风格代码
                    if np.random.random() > 0.5:
                        style_code = torch.randn(batch_size, 32, device=device)
                        fake_data = generator(noise, style_code)
                    else:
                        fake_data = generator(noise)
                else:
                    # 原始架构使用5维噪声
                    noise = torch.rand(batch_size, 5, device=device) * noise_upper_bound
                    fake_data = generator(noise)

                # 训练判别器
                if trainer.should_train_discriminator():
                    d_loss = trainer.train_discriminator_step(real_data, fake_data, counter)
                    epoch_d_losses.append(d_loss)

                # 训练生成器
                if trainer.should_train_generator():
                    # 为生成器训练生成新的虚假数据
                    if use_hierarchical:
                        noise = torch.rand(batch_size, n_qubits, device=device) * noise_upper_bound

                        # 50%概率添加风格代码
                        if np.random.random() > 0.5:
                            style_code = torch.randn(batch_size, 32, device=device)
                            fake_data = generator(noise, style_code)
                        else:
                            fake_data = generator(noise)
                    else:
                        noise = torch.rand(batch_size, 5, device=device) * noise_upper_bound
                        fake_data = generator(noise)

                    g_loss = trainer.train_generator_step(fake_data, counter)
                    epoch_g_losses.append(g_loss)

                counter += 1

                # 更新噪声边界
                if epoch_g_losses and epoch_d_losses:
                    current_g_loss = epoch_g_losses[-1]
                    current_d_loss = epoch_d_losses[-1]

                    if original_ratio is None:
                        original_ratio = current_d_loss / (current_g_loss + 1e-8)

                    noise_upper_bound = get_noise_upper_bound(
                        current_g_loss, current_d_loss, original_ratio
                    )
                    # 实时记录噪声边界
                    logger.log_noise_bound(noise_upper_bound, counter)

                # 定期评估和保存
                if counter % 50 == 0 and counter > 0:
                    # 评估模型
                    metrics = evaluator.comprehensive_evaluation(generator, noise_upper_bound)

                    # 记录评估指标
                    logger.log_metrics(
                        epoch, counter,
                        metrics['fid'], metrics['diversity'],
                        metrics['coverage'], noise_upper_bound
                    )

                    print(f"\n轮次 {epoch}, 步骤 {counter}:")
                    print(f"FID: {metrics['fid']:.4f}, 多样性: {metrics['diversity']:.4f}")
                    print(f"覆盖率: {metrics['coverage']:.4f}")
                    print(f"噪声边界: {noise_upper_bound:.4f}")

                    logger.log_progress(
                        f"轮次 {epoch}, 步骤 {counter} - FID: {metrics['fid']:.4f}, "
                        f"多样性: {metrics['diversity']:.4f}, 覆盖率: {metrics['coverage']:.4f}"
                    )

                    # 检查最佳模型
                    if metrics['fid'] < best_fid:
                        best_fid = metrics['fid']
                        patience_counter = 0

                        # 保存最佳模型
                        save_model(generator, 'generator', epoch, RUN_DIR, label_to_keep_name, is_best=True)
                        save_model(discriminator, 'discriminator', epoch, RUN_DIR, label_to_keep_name, is_best=True)

                        print(f"新的最佳FID: {best_fid:.4f} - 模型已保存!")
                        logger.log_progress(f"新的最佳FID: {best_fid:.4f} - 模型已保存!")
                    else:
                        patience_counter += 1

                    # 生成并保存样本图像
                    with torch.no_grad():
                        if use_hierarchical:
                            test_noise = torch.rand(batch_size, n_qubits, device=device) * noise_upper_bound
                            # 测试时也使用风格代码
                            test_style = torch.randn(batch_size, 32, device=device)
                            test_images = generator(test_noise, test_style).detach().cpu().numpy()
                        else:
                            test_noise = torch.rand(batch_size, 5, device=device) * noise_upper_bound
                            test_images = generator(test_noise).detach().cpu().numpy()

                        test_images = pca.inverse_transform(test_images)
                        test_images = scale_data(test_images, [0, 1])
                        save_generated_images(test_images, epoch, counter, RUN_DIR, label_to_keep_name)

                    # 定期保存当前模型
                    if counter % 200 == 0:
                        save_model(generator, 'generator', epoch, RUN_DIR, label_to_keep_name, is_best=False)
                        save_model(discriminator, 'discriminator', epoch, RUN_DIR, label_to_keep_name, is_best=False)

                    # 早停检查
                    if patience_counter >= patience:
                        print(f"在{patience}步没有改进后触发早停")
                        logger.log_progress(f"在{patience}步没有改进后触发早停")
                        logger.close_all()
                        return generator, discriminator

            # 步进学习率调度器
            trainer.step_schedulers()

            # 打印轮次总结
            if epoch % 10 == 0:
                avg_g_loss = np.mean(epoch_g_losses) if epoch_g_losses else 0
                avg_d_loss = np.mean(epoch_d_losses) if epoch_d_losses else 0
                print(f"轮次 {epoch}: 平均生成器损失: {avg_g_loss:.4f}, 平均判别器损失: {avg_d_loss:.4f}")
                logger.log_progress(f"轮次 {epoch}: 平均生成器损失: {avg_g_loss:.4f}, 平均判别器损失: {avg_d_loss:.4f}")

    except KeyboardInterrupt:
        print("\n训练被用户中断")
        logger.log_progress("训练被用户中断")
    except Exception as e:
        print(f"\n训练因错误中断: {str(e)}")
        logger.log_progress(f"训练因错误中断: {str(e)}")
        import traceback
        traceback.print_exc()

    # 最终保存
    save_model(generator, 'generator', num_iter, RUN_DIR, label_to_keep_name, is_best=False)
    save_model(discriminator, 'discriminator', num_iter, RUN_DIR, label_to_keep_name, is_best=False)

    print("训练完成!")
    logger.log_progress("训练完成!")
    logger.close_all()

    return generator, discriminator


# 分层架构训练函数
def train_hierarchical_qgan():
    """专用的分层架构训练函数"""
    print("开始分层量子GAN训练...")
    print(f"数据集: {args.dataset}, 类别: {args.ds_class}")
    print(f"设备: {device}, 环境: {args.env}")
    print(f"运行目录: {RUN_DIR}")

    # 初始化日志记录器
    logger = RealTimeLogger(RUN_DIR, label_to_keep_name)
    logger.log_progress(f"开始分层训练 - 数据集: {args.dataset}, 类别: {args.ds_class}")

    # 初始化分层模型
    generator = HierarchicalQuantumGAN(
        noise_dim=n_qubits,
        style_dim=32,
        final_output_dim=pca_dims
    ).to(device)
    discriminator = ImprovedDiscriminator().to(device)

    # 初始化训练器和评估器
    trainer = AdaptiveTrainer(generator, discriminator, device, logger)
    evaluator = QGANEvaluator(pca, train_data)

    # 训练参数
    num_iter = args.epochs
    noise_upper_bound = math.pi / 8
    original_ratio = None

    # 跟踪变量
    counter = 0
    best_fid = float('inf')
    patience = 100
    patience_counter = 0

    logger.log_progress(f"开始分层训练{num_iter}轮...")

    try:
        for epoch in tqdm(range(num_iter), desc="分层训练进度"):
            epoch_g_losses = []
            epoch_d_losses = []

            for i, pca_data in enumerate(dataloader):
                real_data = pca_data.to(device).to(torch.float32)

                # 生成噪声和虚假数据
                noise = torch.rand(batch_size, n_qubits, device=device) * noise_upper_bound

                # 随机决定是否使用风格代码
                use_style = np.random.random() > 0.3  # 70%概率使用风格
                if use_style:
                    style_code = torch.randn(batch_size, 32, device=device)
                    fake_data = generator(noise, style_code)
                else:
                    fake_data = generator(noise)

                # 训练判别器
                if trainer.should_train_discriminator():
                    d_loss = trainer.train_discriminator_step(real_data, fake_data, counter)
                    epoch_d_losses.append(d_loss)

                # 训练生成器
                if trainer.should_train_generator():
                    # 为生成器训练生成新的虚假数据
                    noise = torch.rand(batch_size, n_qubits, device=device) * noise_upper_bound

                    if use_style:
                        style_code = torch.randn(batch_size, 32, device=device)
                        fake_data = generator(noise, style_code)
                    else:
                        fake_data = generator(noise)

                    g_loss = trainer.train_generator_step(fake_data, counter)
                    epoch_g_losses.append(g_loss)

                counter += 1

                # 更新噪声边界
                if epoch_g_losses and epoch_d_losses:
                    current_g_loss = epoch_g_losses[-1]
                    current_d_loss = epoch_d_losses[-1]

                    if original_ratio is None:
                        original_ratio = current_d_loss / (current_g_loss + 1e-8)

                    noise_upper_bound = get_noise_upper_bound(
                        current_g_loss, current_d_loss, original_ratio
                    )
                    logger.log_noise_bound(noise_upper_bound, counter)

                # 定期评估和保存
                if counter % 50 == 0 and counter > 0:
                    # 评估模型
                    metrics = evaluator.comprehensive_evaluation(generator, noise_upper_bound)

                    # 记录评估指标
                    logger.log_metrics(
                        epoch, counter,
                        metrics['fid'], metrics['diversity'],
                        metrics['coverage'], noise_upper_bound
                    )

                    print(f"\n分层轮次 {epoch}, 步骤 {counter}:")
                    print(f"FID: {metrics['fid']:.4f}, 多样性: {metrics['diversity']:.4f}")
                    print(f"覆盖率: {metrics['coverage']:.4f}")
                    print(f"噪声边界: {noise_upper_bound:.4f}")

                    logger.log_progress(
                        f"分层轮次 {epoch}, 步骤 {counter} - FID: {metrics['fid']:.4f}, "
                        f"多样性: {metrics['diversity']:.4f}, 覆盖率: {metrics['coverage']:.4f}"
                    )

                    # 检查最佳模型
                    if metrics['fid'] < best_fid:
                        best_fid = metrics['fid']
                        patience_counter = 0

                        # 保存最佳模型
                        save_model(generator, 'hierarchical_generator', epoch, RUN_DIR, label_to_keep_name,
                                   is_best=True)
                        save_model(discriminator, 'hierarchical_discriminator', epoch, RUN_DIR, label_to_keep_name,
                                   is_best=True)

                        print(f"新的最佳FID: {best_fid:.4f} - 分层模型已保存!")
                        logger.log_progress(f"新的最佳FID: {best_fid:.4f} - 分层模型已保存!")
                    else:
                        patience_counter += 1

                    # 生成并保存样本图像（包括风格变换）
                    with torch.no_grad():
                        test_noise = torch.rand(batch_size, n_qubits, device=device) * noise_upper_bound

                        # 生成无风格样本
                        test_images_no_style = generator(test_noise).detach().cpu().numpy()
                        test_images_no_style = pca.inverse_transform(test_images_no_style)
                        test_images_no_style = scale_data(test_images_no_style, [0, 1])
                        save_generated_images(test_images_no_style, epoch, counter, RUN_DIR,
                                              f"{label_to_keep_name}_no_style")

                        # 生成有风格样本
                        test_style = torch.randn(batch_size, 32, device=device)
                        test_images_with_style = generator(test_noise, test_style).detach().cpu().numpy()
                        test_images_with_style = pca.inverse_transform(test_images_with_style)
                        test_images_with_style = scale_data(test_images_with_style, [0, 1])
                        save_generated_images(test_images_with_style, epoch, counter, RUN_DIR,
                                              f"{label_to_keep_name}_with_style")

                    # 定期保存当前模型
                    if counter % 200 == 0:
                        save_model(generator, 'hierarchical_generator', epoch, RUN_DIR, label_to_keep_name,
                                   is_best=False)
                        save_model(discriminator, 'hierarchical_discriminator', epoch, RUN_DIR, label_to_keep_name,
                                   is_best=False)

                    # 早停检查
                    if patience_counter >= patience:
                        print(f"在{patience}步没有改进后触发早停")
                        logger.log_progress(f"在{patience}步没有改进后触发早停")
                        logger.close_all()
                        return generator, discriminator

            # 步进学习率调度器
            trainer.step_schedulers()

            # 打印轮次总结
            if epoch % 10 == 0:
                avg_g_loss = np.mean(epoch_g_losses) if epoch_g_losses else 0
                avg_d_loss = np.mean(epoch_d_losses) if epoch_d_losses else 0
                print(f"分层轮次 {epoch}: 平均生成器损失: {avg_g_loss:.4f}, 平均判别器损失: {avg_d_loss:.4f}")
                logger.log_progress(
                    f"分层轮次 {epoch}: 平均生成器损失: {avg_g_loss:.4f}, 平均判别器损失: {avg_d_loss:.4f}")

    except KeyboardInterrupt:
        print("\n分层训练被用户中断")
        logger.log_progress("分层训练被用户中断")
    except Exception as e:
        print(f"\n分层训练因错误中断: {str(e)}")
        logger.log_progress(f"分层训练因错误中断: {str(e)}")
        import traceback
        traceback.print_exc()

    # 最终保存
    save_model(generator, 'hierarchical_generator', num_iter, RUN_DIR, label_to_keep_name, is_best=False)
    save_model(discriminator, 'hierarchical_discriminator', num_iter, RUN_DIR, label_to_keep_name, is_best=False)

    print("分层训练完成!")
    logger.log_progress("分层训练完成!")
    logger.close_all()

    return generator, discriminator


# 主执行函数
if __name__ == "__main__":
    print("改进的量子生成对抗网络")
    print("=" * 50)

    if args.mode == 'train':
        # 检查是否使用分层架构
        if getattr(args, 'use_hierarchical', False):
            print("启用分层量子生成架构...")
            generator, discriminator = train_hierarchical_qgan()
        else:
            print("使用标准量子生成架构...")
            generator, discriminator = train_qgan()

        # 绘制训练结果
        plot_training_results(RUN_DIR, label_to_keep_name)

        print(f"训练完成！所有结果已保存到: {RUN_DIR}")

    else:
        print(f"未知模式: {args.mode}")
        print("可用模式: 'train'（训练）, 'test'（测试）")
        print("使用 --use_hierarchical 标志启用分层架构")
















