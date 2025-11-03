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
parser.add_argument('--ds_class', dest='ds_class', type=int, default=2, help='数据集类别')
parser.add_argument('--env', dest='env', type=str, default='simulation', help='环境：simulation或Real')
parser.add_argument('--epochs', dest='epochs', type=int, default=500, help='训练轮数')
parser.add_argument('--batch_size', dest='batch_size', type=int, default=32, help='批次大小')  # 增加到32
parser.add_argument('--use_hierarchical', action='store_true', help='使用分层架构')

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
        self.init_log_files()

    def init_log_files(self):
        """初始化所有日志文件"""
        log_dir = f"{self.run_dir}/logs"
        self.log_files['gen_loss'] = open(f"{log_dir}/gen_loss_{self.label_name}.txt", 'w')
        self.log_files['disc_loss'] = open(f"{log_dir}/disc_loss_{self.label_name}.txt", 'w')
        self.log_files['noise_bounds'] = open(f"{log_dir}/noise_bounds_{self.label_name}.txt", 'w')
        self.log_files['metrics'] = open(f"{log_dir}/metrics_{self.label_name}.txt", 'w')
        self.log_files['metrics'].write("epoch,step,fid,diversity,coverage,noise_bound\n")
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
            'n_qubits': 6,  # 简化
            'q_depth': 3,  # 简化
            'n_generators': 4,  # 简化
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

    if max_data == min_data:
        return np.full_like(data, (min_scale + max_scale) / 2, dtype=dtype)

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
    plt.close()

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
    """计算弗雷歇初始距离 - 改进版本"""
    if len(act1) == 0 or len(act2) == 0:
        return float('inf')

    try:
        # 确保输入是numpy数组
        act1 = np.array(act1)
        act2 = np.array(act2)

        # 如果样本数量不足，返回一个高FID值
        if act1.shape[0] < 2 or act2.shape[0] < 2:
            return 100.0

        # 计算均值和协方差
        mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
        mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)

        # 添加正则化项防止奇异矩阵
        sigma1 += np.eye(sigma1.shape[0]) * 1e-6
        sigma2 += np.eye(sigma2.shape[0]) * 1e-6

        # 计算差值
        ssdiff = np.sum((mu1 - mu2) ** 2.0)

        # 计算协方差矩阵的平方根
        try:
            covmean = sqrtm(sigma1.dot(sigma2))
            if np.iscomplexobj(covmean):
                covmean = covmean.real
            fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
        except:
            # 如果矩阵运算失败，使用简化版本
            fid = ssdiff + np.trace(sigma1) + np.trace(sigma2)

        return max(0.0, float(fid))  # 确保FID非负
    except Exception as e:
        print(f"FID计算错误: {e}")
        return 100.0


for (data, labels) in train_loader:
    for x, y in zip(data, labels):
        if y == label_to_keep:
            train_data.append(x.numpy())

# 数据预处理
train_data = scale_data(np.array(train_data), [0, 1])
image_size = 5
batch_size = args.batch_size
pca_dims = 40
n_qubits = 6  # 简化：从20减少到6
q_depth = 3  # 简化：从6减少到3
n_generators = 4  # 简化：从8减少到4

# PCA变换
pca = PCA(n_components=pca_dims)
pca_data_full = pca.fit_transform(train_data)

# 改进的排序策略
ordering = []
for i in range(4):  # 改为4
    k = 4 * i
    l = [i, 39 - k, 38 - k, 37 - k, 36 - k]
    ordering.append(l)

pca_min, pca_max = np.min(pca_data_full), np.max(pca_data_full)
full_train_data = [(i, j) for i, j in zip(scale_data(pca_data_full), train_data)]

dataloader = torch.utils.data.DataLoader(
    scale_data(pca_data_full, [-1, 1]), batch_size=batch_size, shuffle=True, drop_last=True
)

# 设备设置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 简化的量子设备
quantum_device = qml.device("default.qubit", wires=6)


# 简化的判别器
class ImprovedDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(pca_dims, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)


# 简化的量子生成器
class QuantumStructureGenerator(nn.Module):
    """简化的量子结构生成器"""

    def __init__(self, n_qubits=6, depth=3, output_dim=64):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.output_dim = output_dim

        # 量子参数 - 更小的初始化
        self.q_params = nn.Parameter(
            torch.randn(depth, n_qubits) * 0.01,
            requires_grad=True
        )

        # 经典后处理网络 - 修复BatchNorm问题
        self.post_process = nn.Sequential(
            nn.Linear(n_qubits, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, output_dim),
            nn.Tanh()
        )

        # 创建量子节点
        self.qnode = qml.QNode(self.quantum_circuit, quantum_device, interface="torch")

    def quantum_circuit(self, noise, params):
        """简化的量子电路"""
        # 噪声编码
        for i in range(self.n_qubits):
            qml.RY(noise[i], wires=i)

        # 变分层
        for layer in range(self.depth):
            # 局部旋转
            for qubit in range(self.n_qubits):
                qml.RY(params[layer, qubit], wires=qubit)

            # 简单的纠缠层
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def forward(self, noise):
        batch_size = noise.shape[0]
        quantum_outputs = []

        for i in range(batch_size):
            q_out = self.qnode(noise[i], self.q_params)
            quantum_outputs.append(torch.stack(q_out))

        quantum_batch = torch.stack(quantum_outputs)
        return self.post_process(quantum_batch)


# 简化的分层架构
class HierarchicalQuantumGAN(nn.Module):
    """简化的分层量子生成架构"""

    def __init__(self, noise_dim=6, style_dim=16, final_output_dim=40):
        super().__init__()
        self.noise_dim = noise_dim
        self.style_dim = style_dim

        # 第一层：全局结构生成器
        self.global_generator = QuantumStructureGenerator(
            n_qubits=6, depth=3, output_dim=32
        )

        # 最终输出层 - 移除BatchNorm
        self.final_output = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, final_output_dim),
            nn.Tanh()
        )

    def forward(self, noise, style_code=None):
        # 生成全局结构
        global_features = self.global_generator(noise)

        # 最终输出
        final_output = self.final_output(global_features)
        return final_output


# 改进的原始量子生成器
@qml.qnode(quantum_device, interface="torch", diff_method="parameter-shift")
def improved_quantum_circuit(noise, weights):
    weights = weights.reshape(q_depth, 5)

    # 用噪声进行初始化
    for i in range(5):
        qml.RY(noise[i], wires=i)

    # 参数化层
    for layer in range(q_depth):
        # 单量子比特旋转
        for qubit in range(5):
            qml.RY(weights[layer][qubit], wires=qubit)

        # 纠缠层
        for qubit in range(4):
            qml.CNOT(wires=[qubit, (qubit + 1)])

    # 测量
    observables = []
    for i in range(5):
        observables.append(qml.expval(qml.PauliZ(i)))

    return observables


# 原始量子生成器
# 修复后的原始量子生成器
class ImprovedQuantumGenerator(nn.Module):
    def __init__(self, n_generators, q_delta=0.1):
        super().__init__()

        # 更好的参数初始化
        self.q_params = nn.ParameterList([
            nn.Parameter(
                torch.randn(q_depth, 5) * q_delta,
                requires_grad=True
            ) for _ in range(n_generators)
        ])

        # 经典后处理网络 - 移除BatchNorm1d
        self.post_process = nn.Sequential(
            nn.Linear(n_generators * 5, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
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

            # 经典后处理 - 确保是正确的张量形状
            quantum_tensor = torch.stack([torch.tensor(q, dtype=torch.float32) for q in quantum_outputs]).to(device)
            processed_output = self.post_process(quantum_tensor)
            batch_outputs.append(processed_output)

        return torch.stack(batch_outputs)


# 简化的训练器
class AdaptiveTrainer:
    def __init__(self, generator, discriminator, device, logger):
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        self.logger = logger

        # 优化器
        self.optG = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.optD = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

        # 损失函数
        self.criterion = nn.BCELoss()

        # 损失历史
        self.loss_history = {'G': [], 'D': []}

    def should_train_generator(self):
        """简化的训练决策"""
        return True  # 总是训练生成器

    def should_train_discriminator(self):
        """简化的训练决策"""
        return True  # 总是训练判别器

    def train_discriminator_step(self, real_data, fake_data, step):
        """训练判别器一步"""
        self.discriminator.zero_grad()

        batch_size = real_data.size(0)
        real_labels = torch.ones(batch_size, 1, device=self.device) * 0.9
        fake_labels = torch.zeros(batch_size, 1, device=self.device) + 0.1

        # 真实数据
        output_real = self.discriminator(real_data)
        errD_real = self.criterion(output_real, real_labels)

        # 虚假数据
        output_fake = self.discriminator(fake_data.detach())
        errD_fake = self.criterion(output_fake, fake_labels)

        # 总损失
        errD = errD_real + errD_fake
        errD.backward()
        self.optD.step()

        self.loss_history['D'].append(errD.item())
        self.logger.log_loss('disc_loss', errD.item(), step)
        return errD.item()

    def train_generator_step(self, fake_data, step):
        """训练生成器一步"""
        self.generator.zero_grad()

        batch_size = fake_data.size(0)
        real_labels = torch.ones(batch_size, 1, device=self.device)

        output = self.discriminator(fake_data)
        errG = self.criterion(output, real_labels)

        errG.backward()
        self.optG.step()

        self.loss_history['G'].append(errG.item())
        self.logger.log_loss('gen_loss', errG.item(), step)
        return errG.item()

    def step_schedulers(self):
        """空实现，保持兼容性"""
        pass


# 简化的评估器
class QGANEvaluator:
    def __init__(self, pca, train_data):
        self.pca = pca
        self.train_data = train_data

    def comprehensive_evaluation(self, generator, noise_bound, n_samples=200):
        """综合评估模型性能"""
        with torch.no_grad():
            # 根据生成器类型生成噪声
            if isinstance(generator, HierarchicalQuantumGAN):
                noise = torch.randn(n_samples, generator.noise_dim, device=device) * noise_bound
            else:
                noise = torch.randn(n_samples, 5, device=device) * noise_bound

            generated_samples = generator(noise).detach().cpu().numpy()
            generated_images = self.pca.inverse_transform(generated_samples)

            metrics = {}

            # FID分数
            sample_size = min(n_samples, len(self.train_data))
            metrics['fid'] = calculate_fid(
                self.train_data[:sample_size],
                generated_images[:sample_size]
            )

            # 多样性分数
            metrics['diversity'] = self.calculate_diversity(generated_images)

            # 覆盖率
            metrics['coverage'] = self.calculate_coverage(generated_images)

            return metrics

    def calculate_diversity(self, images):
        """计算生成图像的多样性"""
        if len(images) < 2:
            return 0

        # 简化的多样性计算
        return float(np.std(images.flatten()))

    def calculate_coverage(self, generated_images):
        """计算覆盖率"""
        try:
            from sklearn.neighbors import NearestNeighbors

            if len(generated_images) == 0 or len(self.train_data) == 0:
                return 0.0

            # 在训练数据上拟合
            nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(self.train_data)
            distances, _ = nbrs.kneighbors(generated_images)
            return float(1.0 / (1.0 + np.mean(distances)))
        except:
            return 0.5  # 默认值


# 简化的噪声边界函数
def relu(x):
    """ReLU激活函数"""
    return max(0, x)


def get_noise_upper_bound(gen_loss, disc_loss, original_ratio, base_bound=math.pi):
    """获取自适应噪声上界 - 简化版本"""
    return base_bound  # 使用固定边界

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
            style_dim=16,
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
    noise_upper_bound = math.pi
    original_ratio = None

    # 跟踪变量
    counter = 0
    best_fid = float('inf')
    patience = 50  # 减少patience
    patience_counter = 0

    logger.log_progress(f"开始训练{num_iter}轮...")

    try:
        for epoch in tqdm(range(num_iter), desc="训练进度"):
            epoch_g_losses = []
            epoch_d_losses = []

            for i, pca_data in enumerate(dataloader):
                real_data = pca_data.to(device).to(torch.float32)
                current_batch_size = real_data.size(0)

                # 生成噪声和虚假数据
                if use_hierarchical:
                    noise = torch.randn(current_batch_size, n_qubits, device=device) * noise_upper_bound
                    fake_data = generator(noise)
                else:
                    noise = torch.randn(current_batch_size, 5, device=device) * noise_upper_bound
                    fake_data = generator(noise)

                # 训练判别器
                d_loss = trainer.train_discriminator_step(real_data, fake_data, counter)
                epoch_d_losses.append(d_loss)

                # 训练生成器（每2次判别器训练后训练1次）
                if i % 2 == 0:
                    if use_hierarchical:
                        noise = torch.randn(current_batch_size, n_qubits, device=device) * noise_upper_bound
                        fake_data = generator(noise)
                    else:
                        noise = torch.randn(current_batch_size, 5, device=device) * noise_upper_bound
                        fake_data = generator(noise)

                    g_loss = trainer.train_generator_step(fake_data, counter)
                    epoch_g_losses.append(g_loss)

                counter += 1

                # 记录噪声边界
                logger.log_noise_bound(noise_upper_bound, counter)

                # 定期评估和保存
                if counter % 100 == 0 and counter > 0:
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
                            test_noise = torch.randn(batch_size, n_qubits, device=device) * noise_upper_bound
                            test_images = generator(test_noise).detach().cpu().numpy()
                        else:
                            test_noise = torch.randn(batch_size, 5, device=device) * noise_upper_bound
                            test_images = generator(test_noise).detach().cpu().numpy()

                        test_images = pca.inverse_transform(test_images)
                        test_images = scale_data(test_images, [0, 1])
                        save_generated_images(test_images, epoch, counter, RUN_DIR, label_to_keep_name)

                    # 定期保存当前模型
                    if counter % 500 == 0:
                        save_model(generator, 'generator', epoch, RUN_DIR, label_to_keep_name, is_best=False)
                        save_model(discriminator, 'discriminator', epoch, RUN_DIR, label_to_keep_name, is_best=False)

                    # 早停检查
                    # if patience_counter >= patience:
                    #     print(f"在{patience}步没有改进后触发早停")
                    #     logger.log_progress(f"在{patience}步没有改进后触发早停")
                    #     logger.close_all()
                    #     return generator, discriminator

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
        style_dim=16,
        final_output_dim=pca_dims
    ).to(device)
    discriminator = ImprovedDiscriminator().to(device)

    # 初始化训练器和评估器
    trainer = AdaptiveTrainer(generator, discriminator, device, logger)
    evaluator = QGANEvaluator(pca, train_data)

    # 训练参数
    num_iter = args.epochs
    noise_upper_bound = math.pi
    original_ratio = None

    # 跟踪变量
    counter = 0
    best_fid = float('inf')
    patience = 50
    patience_counter = 0

    logger.log_progress(f"开始分层训练{num_iter}轮...")

    try:
        for epoch in tqdm(range(num_iter), desc="分层训练进度"):
            epoch_g_losses = []
            epoch_d_losses = []

            for i, pca_data in enumerate(dataloader):
                real_data = pca_data.to(device).to(torch.float32)
                current_batch_size = real_data.size(0)

                # 生成噪声和虚假数据
                noise = torch.randn(current_batch_size, n_qubits, device=device) * noise_upper_bound
                fake_data = generator(noise)

                # 训练判别器
                d_loss = trainer.train_discriminator_step(real_data, fake_data, counter)
                epoch_d_losses.append(d_loss)

                # 训练生成器
                if i % 2 == 0:
                    noise = torch.randn(current_batch_size, n_qubits, device=device) * noise_upper_bound
                    fake_data = generator(noise)
                    g_loss = trainer.train_generator_step(fake_data, counter)
                    epoch_g_losses.append(g_loss)

                counter += 1
                logger.log_noise_bound(noise_upper_bound, counter)

                # 定期评估和保存
                if counter % 100 == 0 and counter > 0:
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

                    # 生成并保存样本图像
                    with torch.no_grad():
                        test_noise = torch.randn(batch_size, n_qubits, device=device) * noise_upper_bound
                        test_images = generator(test_noise).detach().cpu().numpy()
                        test_images = pca.inverse_transform(test_images)
                        test_images = scale_data(test_images, [0, 1])
                        save_generated_images(test_images, epoch, counter, RUN_DIR, label_to_keep_name)

                    # 定期保存当前模型
                    if counter % 500 == 0:
                        save_model(generator, 'hierarchical_generator', epoch, RUN_DIR, label_to_keep_name,
                                   is_best=False)
                        save_model(discriminator, 'hierarchical_discriminator', epoch, RUN_DIR, label_to_keep_name,
                                   is_best=False)

                    # 早停检查
                    # if patience_counter >= patience:
                    #     print(f"在{patience}步没有改进后触发早停")
                    #     logger.log_progress(f"在{patience}步没有改进后触发早停")
                    #     logger.close_all()
                    #     return generator, discriminator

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
