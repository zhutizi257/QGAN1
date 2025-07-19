# ==================== 库导入部分 ====================
# 基础数学和系统库
import math  # 数学运算
import os  # 操作系统接口
import random  # 随机数生成
import sys

# 数据处理和科学计算
import numpy as np  # 数值计算
import pandas as pd  # 数据分析
import matplotlib.pyplot as plt  # 绘图
import matplotlib.gridspec as gridspec  # 复杂子图布局

# 量子计算框架
import pennylane as qml  # 量子机器学习库

# PyTorch相关
from torchvision import datasets, transforms  # 数据集和预处理
import torch  # 深度学习框架
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器
import torchvision  # 计算机视觉工具
import torchvision.transforms as transforms  # 数据变换

# 其他工具
from tqdm import tqdm  # 进度条显示
from matplotlib import cm  # 颜色映射
from scipy.linalg import sqrtm  # 矩阵平方根(FID计算)
from sklearn.decomposition import PCA  # 主成分分析
import argparse  # 命令行参数解析

# ==================== 参数解析 ====================
parser = argparse.ArgumentParser()
# 运行模式：train训练/test测试
parser.add_argument('--mode', dest='mode', type=str, default='train')
# 测试时比较的两个模型路径
parser.add_argument('--tr1', dest='trained_model1', type=str, default='None')
parser.add_argument('--tr2', dest='trained_model2', type=str, default='None')
# 数据集选择：MNIST或Fashion
parser.add_argument('--ds', dest='dataset', type=str, default='MNIST')
# 指定生成的目标类别(0-9)
parser.add_argument('--ds_class', dest='ds_class', type=int, default=5)
# 运行环境：simulation模拟/Real真实量子设备
parser.add_argument('--env', dest='env', type=str, default='simulation')

args = parser.parse_args()  # 解析命令行参数

# ==================== 工具函数 ====================
def scale_data(data, scale=None, dtype=np.float32):
    """数据归一化到指定范围"""
    if scale is None:
        scale = [-1, 1]  # 默认归一化到[-1,1]
    # 计算数据最小最大值
    min_data, max_data = [float(np.min(data)), float(np.max(data))]
    min_scale, max_scale = [float(scale[0]), float(scale[1])]  # 目标范围
    # 线性归一化公式
    data = ((max_scale - min_scale) * (data - min_data) / (max_data - min_data)) + min_scale
    return data.astype(dtype)  # 返回指定类型的数据

# ==================== 数据加载和预处理 ====================
if args.dataset == 'MNIST':
    # MNIST数据集加载器
    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST('../mnist', download=True, train=True,
                     transform=transforms.Compose([
                         transforms.ToTensor(),  # 转为张量
                         transforms.Lambda(torch.flatten),  # 展平为1D向量
                     ])),
        batch_size=10000, shuffle=True)  # 每批10000个样本
elif args.dataset == 'Fashion':
    # FashionMNIST数据集加载器
    train_loader = torch.utils.data.DataLoader(
        datasets.FashionMNIST('../fashion', download=True, train=True,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Lambda(torch.flatten),
                            ])),
        batch_size=10000, shuffle=True)

# 提取指定类别的数据
train_data = []
label_to_keep = args.ds_class  # 目标类别
label_to_keep_name = str(label_to_keep)  # 用于文件名
for (data, labels) in train_loader:
    for x, y in zip(data, labels):
        if y == label_to_keep:  # 只保留目标类别
            train_data.append(x.numpy())  # 转为numpy数组

# FID计算函数(评估生成质量)
def calculate_fid(act1, act2):
    """计算Frechet Inception Distance"""
    # 计算均值和协方差
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    # 均值差的平方和
    ssdiff = np.sum((mu1 - mu2)**2.0)
    # 协方差矩阵几何平均
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real  # 取实数部分
    # FID计算公式
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid

# 数据归一化到[0,1]范围
train_data = scale_data(np.array(train_data), [0,1])

# ==================== 模型参数 ====================
image_size = 5  # 生成图像块大小
batch_size = 8  # 训练批次大小
pca_dims = 40  # PCA降维后的维度
n_qubits = 5  # 量子比特数
q_depth = 6  # 量子电路深度
n_generators = 8  # 并行生成器数量

# PCA降维处理
pca = PCA(n_components=pca_dims)
print("pca",pca)

pca_data_full = pca.fit_transform(train_data)  # 拟合PCA模型并转换数据
print("pca_data_full",pca_data_full)

# 定义量子电路输出到PCA分量的映射顺序
ordering = []
for i in range(8):
    k = 4 * i
    ordering.append([i, 39-k, 38-k, 37-k, 36-k])  # 特定的排序规则

print(ordering)
# [[0, 39, 38, 37, 36], [1, 35, 34, 33, 32], [2, 31, 30, 29, 28], [3, 27, 26, 25, 24],
# [4, 23, 22, 21, 20], [5, 19, 18, 17, 16], [6, 15, 14, 13, 12], [7, 11, 10, 9, 8]]

# 数据归一化范围记录
pca_min, pca_max = np.min(pca_data_full), np.max(pca_data_full)

# 创建完整训练数据集(PCA特征+原始图像)
full_train_data = [(i,j) for i,j in zip(scale_data(pca_data_full), train_data)]

# print('scale_data(pca_data_full)', scale_data(pca_data_full))
# print(scale_data(pca_data_full).shape) # (5421, 40)
#
# print('train_data',train_data)
# print(train_data.shape) # (5421, 784)
#
# print('full_train_data',full_train_data)
# print(full_train_data.shape)

# sys.exit()

# 数据加载器
dataloader = torch.utils.data.DataLoader(
    scale_data(pca_data_full), batch_size=batch_size, shuffle=True, drop_last=True
)

for i, train_pair in enumerate(dataloader):
    # 1. 准备数据
    pca_data = train_pair
    print('pca_data',pca_data.shape)
    data = pca_data.reshape(batch_size, pca_dims)
    print('data', data.shape)
    break

# sys.exit()
# ==================== 判别器模型 ====================
class Discriminator(nn.Module):
    """经典判别器神经网络"""
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(pca_dims, 64),  # 输入层
            nn.ReLU(),  # 激活函数
            nn.Linear(64, 16),  # 隐藏层
            nn.ReLU(),
            nn.Linear(16, 1),  # 输出层
            nn.Sigmoid()  # 二分类输出
        )

    def forward(self, x):
        return self.model(x)  # 前向传播

# ==================== 量子电路定义 ====================
# 量子设备设置(默认使用PennyLane的模拟器)
dev = qml.device("lightning.qubit", wires=n_qubits)
# 选择设备(优先GPU)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 量子电路定义(使用参数偏移法求导)
@qml.qnode(dev, interface="torch", diff_method="parameter-shift")
def quantum_circuit(noise, weights):
    """参数化量子电路"""
    weights = weights.reshape(q_depth, n_qubits)  # 重塑参数形状
    # 初始旋转门
    for i in range(n_qubits):
        qml.RY(noise[i], wires=i)  # Y轴旋转
        qml.RX(noise[i], wires=i)  # X轴旋转
    # 变分层
    for i in range(q_depth):
        for y in range(n_qubits):
            qml.RY(weights[i][y], wires=y)  # 参数化旋转
        # 线性纠缠结构
        for y in range(n_qubits - 1):
            qml.CZ(wires=[y, y + 1])  # 控制Z门
    # 测量Pauli-X期望值
    return [qml.expval(qml.PauliX(i)) for i in range(n_qubits)]

# (注释掉的真实量子设备接口)
#@qml.qnode(qml.device(name='qiskit.ibmq', wires=5, backend='ibmq_jakarta', ibmqx_token="ibm_token_here"))
def quantum_cirtui_real_machine(noise, weights):
    """真实量子设备上的电路(结构与模拟器相同)"""
    # ... (实现与quantum_circuit相同)

# ==================== 量子生成器 ====================
class QuantumGenerator(nn.Module):
    """量子生成器模型"""
    def __init__(self, n_generators, q_delta=1):
        super().__init__()
        # 为每个生成器初始化可训练参数
        self.q_params = nn.ParameterList([
            nn.Parameter(q_delta * torch.rand(q_depth, n_qubits), requires_grad=True)
            for _ in range(n_generators)
        ])
        self.n_generators = n_generators

    # x指的是噪声 torch.Size([8, 5])
    def forward(self, x):
        """前向传播:
        1. 将噪声输入量子电路
        2. 重组输出为图像块
        3. 拼接多个生成器的结果"""

        print('x')
        print(x)  # tensor([ 0.1223,  0.1914,  0.1845, -0.1351,  0.2158], dtype=torch.float64)
        print(x.shape)  # torch.Size([8, 5])
        sys.exit()

        images = torch.Tensor(x.size(0), 0).to(device)  # 初始化输出张量
        print('images', images)
        print(images.shape) # torch.Size([8, 0])

        print('self.q_params')
        print(self.q_params) # 8 * 6 * 5
        # print(self.q_params.shape)

        for params in self.q_params:  # 遍历每个生成器
            patches = torch.Tensor(0, image_size).to(device)  # 初始化图像块

            print('patches')
            print(patches)
            print(patches.shape) # torch.Size([0, 5])

            # 循环8次，因为batch_size = 8
            for elem in x:  # 处理批次中的每个样本
                print('elem')
                print(elem)
                print(elem.shape) # torch.Size([5])

                print('params')
                print(params)
                print(params.shape) # torch.Size([6, 5])

                # 运行量子电路
                f = quantum_circuit(elem, params)
                if args.env == 'Real':  # 真实设备分支
                    f = quantum_cirtui_real_machine(elem, params)
                f = torch.tensor(f)

                print('f')
                print(f) # tensor([ 0.1223,  0.1914,  0.1845, -0.1351,  0.2158], dtype=torch.float64)
                print(f.shape) # torch.Size([5])

                q_out = f.float().unsqueeze(0)  # 调整形状

                print('q_out')
                print(q_out) # tensor([[ 0.1223,  0.1914,  0.1845, -0.1351,  0.2158]])
                print(q_out.shape) # torch.Size([1, 5])

                patches = torch.cat((patches, q_out))  # 拼接结果

                print('patches')
                print(patches)
                print(patches.shape)
                # torch.Size([1, 5]) torch.Size([2, 5]) ... torch.Size([8, 5])

            # 按预定顺序重组输出
            flattened_order = [j for sub in ordering for j in sub]

            print('flattened_order')
            print(flattened_order)
            # [0, 39, 38, 37, 36, 1, 35, 34, 33, 32, 2, 31, 30, 29, 28, 3, 27, 26, 25, 24, 4, 23, 22, 21, 20, 5, 19, 18, 17, 16, 6, 15, 14, 13, 12, 7, 11, 10, 9, 8]

            patches = torch.flatten(patches)[flattened_order]

            print('patches')
            print(patches)
            print(patches.shape) # # torch.Size([40])

            patches = patches.reshape(batch_size, image_size)

            print('patches')
            print(patches)
            print(patches.shape) # torch.Size([8, 5])

            images = torch.cat((images, patches), 1)  # 拼接生成器输出

            print('images')
            print(images)
            print(images.shape) # torch.Size([8, 5]) torch.Size([8, 10]) ... torch.Size([8, 40])

        return images

# ==================== 训练配置 ====================
lrG = 0.3  # 生成器学习率
lrD = 0.05  # 判别器学习率
num_iter = 500  # 训练迭代次数

# 初始化模型和优化器
gen_losses = []  # 生成器损失记录
disc_losses = []  # 判别器损失记录
discriminator = Discriminator().to(device)  # 判别器实例化
generator = QuantumGenerator(n_generators).to(device)  # 生成器实例化
criterion = nn.BCELoss()  # 二元交叉熵损失
optD = optim.SGD(discriminator.parameters(), lr=lrD)  # 判别器优化器
optG = optim.SGD(generator.parameters(), lr=lrG)  # 生成器优化器

# 标签定义
real_labels = torch.full((batch_size,), 1.0, dtype=torch.float, device=device)  # 真实样本标签
fake_labels = torch.full((batch_size,), 0.0, dtype=torch.float, device=device)  # 生成样本标签

print('real_labels',real_labels)
print('fake_labels',fake_labels)

# sys.exit()

counter = 0  # 训练步数计数器

# ==================== 动态噪声调节 ====================
noise_upper_bound = math.pi/8  # 初始噪声上限

def relu(x):
    """ReLU激活函数"""
    return x * (x > 0)

def get_noise_upper_bound(gen_loss, disc_loss, original_ratio):
    """根据损失比动态调整噪声范围"""
    R = disc_loss.detach().numpy()/gen_loss.detach().numpy()  # 损失比
    return math.pi/8 + (5*math.pi/8) * relu(np.tanh((R - (original_ratio))))

original_ratio = None  # 初始损失比
upper_bounds = [math.pi/8]  # 噪声边界记录
results = []  # 结果记录
generated_images = []  # 生成图像记录

# ==================== 训练循环 ====================
if args.mode == 'train':
    print('Training...')
    for e in tqdm(range(num_iter)):  # 进度条显示
        for i, train_pair in enumerate(dataloader):
            # 1. 准备数据
            pca_data = train_pair # [8, 40]
            data = pca_data.reshape(batch_size, pca_dims) # [8, 40]
            real_data = data.to(device).to(torch.float32)  # 真实数据
            noise = torch.rand(batch_size, n_qubits, device=device) * noise_upper_bound  # 生成噪声
            print('noise' ,noise)
            print(noise.shape) # torch.Size([8, 5])
            fake_data = generator(noise)  # 生成假数据

            # sys.exit()

            # 2. 训练判别器
            discriminator.zero_grad()  # 清零梯度
            # 判别器对真实数据的输出
            outD_real = discriminator(real_data).view(-1)
            # 判别器对生成数据的输出
            outD_fake = discriminator(fake_data.detach()).view(-1)
            # 计算损失
            errD_real = criterion(outD_real, real_labels)
            errD_fake = criterion(outD_fake, fake_labels)
            errD = errD_real + errD_fake  # 总判别器损失
            errD.backward()  # 反向传播
            optD.step()  # 更新参数

            # 3. 训练生成器
            generator.zero_grad()
            outD_fake = discriminator(fake_data).view(-1)
            errG = criterion(outD_fake, real_labels)  # 生成器试图欺骗判别器
            errG.backward()
            optG.step()

            # 4. 记录和调整
            if original_ratio is None:  # 初始化损失比
                original_ratio = errD.detach().numpy()/errG.detach().numpy()
            # 动态调整噪声范围
            noise_upper_bound = get_noise_upper_bound(errG, errD, original_ratio)
            upper_bounds.append(noise_upper_bound)  # 记录噪声边界
            np.save(f'upper_bounds_{label_to_keep_name}', upper_bounds)  # 保存噪声边界

            counter += 1
            # 定期保存结果
            if counter % 20 == 0:
                # 生成测试图像
                test_images = generator(noise).detach().numpy()
                test_images = pca.inverse_transform(test_images)  # PCA逆变换
                # 计算FID指标
                fid = calculate_fid(test_images.reshape([batch_size, 784]), train_data)
                test_images = scale_data(test_images,[0,1])  # 归一化
                from PIL import Image

                # 保存生成图像
                im = np.reshape(test_images[0], [28, 28])  # 重塑为图像
                new_im = np.zeros([28,28])
                # 二值化处理
                for i in range(28):
                    for j in range(28):
                        if im[i][j] > .5:
                            new_im[i][j] = 0.0
                        else:
                            new_im[i][j] = 1.0
                # 保存为PNG
                im = Image.fromarray(np.uint8(255-(new_im*255)))
                im.save(os.path.join("gen_images_dist",f"{label_to_keep_name}_{counter}.png"))

                # 保存模型和损失
                torch.save(generator.state_dict(), f"generator_{label_to_keep_name}")
                torch.save(discriminator.state_dict(), f"disc_{label_to_keep_name}")
                np.save(f'gen_loss_{label_to_keep_name}', gen_losses)
                np.save(f'disc_loss_{label_to_keep_name}', disc_losses)

# ==================== 测试模式 ====================
if args.mode =='test':
    print('测试模式哦~')
    vars = []  # 方差记录
    # 比较两个模型
    for label in [args.tr1, args.tr2]:
        var = []
        label_to_keep_name = label
        # 加载预训练生成器
        generator.load_state_dict(torch.load(f"generator_{label_to_keep_name}"))
        outputs = np.zeros([25, 8, 784])  # 初始化输出存储

        # 加载对应噪声边界
        noise_max = np.load(f'upper_bounds_{label_to_keep_name}.npy')

        # 生成多组样本
        for i in range(25):
            noise = torch.rand(8, n_qubits, device=device) * noise_max
            output = pca.inverse_transform(generator(noise).detach().numpy())
            outputs[i] = output

        # 计算方差分布
        outputs = outputs.reshape([200, 784])  # 展平
        mean = np.mean(outputs, axis=0)  # 计算均值
        # 计算每个样本的方差
        for i in range(outputs.shape[0]):
            var.append(np.sum(np.square(outputs[i] - mean)))

        # 准备绘图数据
        x = np.sort(var)
        y = np.arange(200) / float(200)
        vars.append((x,y))

    # 绘制对比曲线
    plt.plot(vars[0][0], vars[0][1], marker='o', label='No ADJ')
    plt.plot(vars[1][0], vars[1][1], marker='o', label='ADJ')
    np.save('vars', vars)  # 保存方差数据
    plt.legend()
    plt.show()