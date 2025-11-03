# import os
# import argparse
# import math
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader, Subset
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# from torchvision.utils import save_image
# from tqdm import tqdm
# from skimage.metrics import structural_similarity, peak_signal_noise_ratio
#
# from dfq_models.txt import Generator, Discriminator2
#
#
# def select_class_data(dataset, target_class, max_samples=500):
#     """选择特定类别的数据"""
#     indices = []
#     class_count = 0
#
#     for idx, (_, label) in enumerate(dataset):
#         if label == target_class and class_count < max_samples:
#             indices.append(idx)
#             class_count += 1
#
#     return Subset(dataset, indices)
#
#
# def gradient_penalty_ACGAN(critic, real, fake, alpha, step, labels, device="cpu"):
#     """梯度惩罚"""
#     BATCH_SIZE, C, H, W = real.shape
#     epsilon = torch.rand((BATCH_SIZE, 1, 1, 1)).repeat(1, C, H, W).to(device)
#     interpolated = real * epsilon + fake.detach() * (1 - epsilon)
#     interpolated.requires_grad_(True)
#
#     mixed_scores = critic(interpolated, labels, alpha, step)
#
#     gradient = torch.autograd.grad(
#         inputs=interpolated,
#         outputs=mixed_scores,
#         grad_outputs=torch.ones_like(mixed_scores),
#         create_graph=True,
#         retain_graph=True,
#     )[0]
#
#     gradient = gradient.view(gradient.shape[0], -1)
#     gradient_norm = gradient.norm(2, dim=1)
#     gradient_penalty = torch.mean((gradient_norm - 1) ** 2)
#     return gradient_penalty
#
#
# def calculate_fid_simple(fake_images, real_images):
#     """简化FID计算"""
#     fake_flat = fake_images.detach().cpu().numpy().reshape(fake_images.shape[0], -1)
#     real_flat = real_images.reshape(real_images.shape[0], -1)
#
#     mu_fake = np.mean(fake_flat, axis=0)
#     mu_real = np.mean(real_flat, axis=0)
#
#     diff = mu_fake - mu_real
#     fid = np.sum(diff ** 2)
#     return fid
#
#
# def denorm(x):
#     """反归一化"""
#     return (x + 1) / 2
#
#
# def train_single_class(target_class, args):
#     """训练单个类别"""
#     print(f"\n{'=' * 60}")
#     print(f"Training for Class {target_class}")
#     print(f"{'=' * 60}")
#
#     device = args.device
#
#     # 创建输出目录
#     class_out_dir = os.path.join(args.out_dir, f'class_{target_class}')
#     os.makedirs(class_out_dir, exist_ok=True)
#
#     # 初始化模型
#     gen = Generator(
#         z_dim=args.z_dim,
#         n_classes=args.n_classes,
#         in_channels=args.in_channels,
#         img_channels=args.img_channels
#     ).to(device)
#
#     critic = Discriminator2(
#         in_channels=args.in_channels,
#         n_classes=args.n_classes,
#         img_channels=args.img_channels
#     ).to(device)
#
#     # 优化器
#     opt_gen = optim.Adam(gen.parameters(), lr=args.lr_gen, betas=(0.0, 0.9))
#     opt_critic = optim.Adam(critic.parameters(), lr=args.lr_critic, betas=(0.0, 0.9))
#
#     # 混合精度
#     scaler_gen = torch.cuda.amp.GradScaler()
#     scaler_critic = torch.cuda.amp.GradScaler()
#
#     # 记录指标
#     all_fid = []
#     all_d_loss = []
#     all_g_loss = []
#     all_ssim = []
#     all_psnr = []
#     wasserstein_distance_history = []
#
#     # Progressive训练
#     resolutions = [4, 8, 16, 28]
#     batch_sizes = [args.batch_size, args.batch_size, max(1, args.batch_size // 2), max(1, args.batch_size // 4)]
#
#     for step in range(len(resolutions)):
#         img_size = resolutions[step]
#         batch_size = batch_sizes[step]
#
#         print(f"\nStep {step}: Training {img_size}x{img_size} resolution")
#
#         # 获取当前类别的数据
#         transform = transforms.Compose([
#             transforms.Resize((img_size, img_size)),
#             transforms.ToTensor(),
#             transforms.Normalize([0.5], [0.5])
#         ])
#
#         if args.dataset == "mnist":
#             full_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
#         elif args.dataset == "fmnist":
#             full_dataset = datasets.FashionMNIST(root="./data", train=True, transform=transform, download=True)
#
#         # 选择当前类别的数据
#         class_dataset = select_class_data(full_dataset, target_class, args.max_samples_per_class)
#         dataloader = DataLoader(class_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
#
#         # 收集真实数据用于评估
#         real_data_for_eval = []
#         for batch_idx, (data, _) in enumerate(dataloader):
#             real_data_for_eval.append(data.cpu().numpy())
#             if len(real_data_for_eval) >= 20:  # 限制评估数据量
#                 break
#         if real_data_for_eval:
#             real_data_for_eval = np.concatenate(real_data_for_eval, axis=0)
#
#         # 固定噪声和标签
#         if args.noise_type == "normal":
#             fixed_z = torch.randn(batch_size, args.z_dim, 1, 1).to(device)
#         else:
#             fixed_z = torch.rand(batch_size, args.z_dim, 1, 1).to(device)
#
#         fixed_labels = torch.full((batch_size,), target_class, dtype=torch.long).to(device)
#
#         # 训练当前分辨率
#         alpha = 1e-5
#         total_iterations = 0
#
#         for epoch in range(args.epochs_per_step):
#             print(f"Epoch [{epoch + 1}/{args.epochs_per_step}] - Class {target_class}, Step {step}")
#
#             # 更新alpha
#             alpha = min(1.0, (epoch + 1) / (args.epochs_per_step * 0.5))
#
#             loop = tqdm(dataloader, desc=f"Class {target_class}, Step {step}, Epoch {epoch + 1}")
#
#             for batch_idx, (real_images, labels) in enumerate(loop):
#                 real_images = real_images.to(device)
#                 # 所有标签都是当前类别
#                 labels = torch.full((real_images.shape[0],), target_class, dtype=torch.long).to(device)
#                 cur_batch_size = real_images.shape[0]
#
#                 # 训练判别器
#                 for _ in range(args.n_critic):
#                     if args.noise_type == "normal":
#                         z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(device)
#                     else:
#                         z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(device)
#
#                     with torch.cuda.amp.autocast():
#                         fake_images = gen(z, labels, alpha, step)
#                         real_validity = critic(real_images, labels, alpha, step)
#                         fake_validity = critic(fake_images.detach(), labels, alpha, step)
#
#                         # 梯度惩罚
#                         gp = gradient_penalty_ACGAN(critic, real_images, fake_images, alpha, step, labels, device)
#
#                         # WGAN-GP损失
#                         d_loss = (
#                                 -(torch.mean(real_validity) - torch.mean(fake_validity))
#                                 + args.lambda_gp * gp
#                                 + 0.001 * torch.mean(real_validity ** 2)
#                         )
#
#                         wasserstein_distance = torch.mean(real_validity) - torch.mean(fake_validity)
#
#                     opt_critic.zero_grad()
#                     scaler_critic.scale(d_loss).backward()
#                     scaler_critic.step(opt_critic)
#                     scaler_critic.update()
#
#                 # 训练生成器
#                 for _ in range(args.n_gen):
#                     with torch.cuda.amp.autocast():
#                         fake_images = gen(z, labels, alpha, step)
#                         fake_validity = critic(fake_images, labels, alpha, step)
#                         g_loss = -torch.mean(fake_validity)
#
#                     opt_gen.zero_grad()
#                     scaler_gen.scale(g_loss).backward()
#                     scaler_gen.step(opt_gen)
#                     scaler_gen.update()
#
#                 # 记录指标
#                 wasserstein_distance_history.append(wasserstein_distance.item())
#
#                 # 更新进度条
#                 loop.set_postfix({
#                     'D_loss': f'{d_loss.item():.4f}',
#                     'G_loss': f'{g_loss.item():.4f}',
#                     'W_dist': f'{wasserstein_distance.item():.4f}',
#                     'Alpha': f'{alpha:.3f}'
#                 })
#
#                 total_iterations += 1
#
#                 # 定期评估和保存
#                 if total_iterations % args.sample_interval == 0:
#                     gen.eval()
#                     with torch.no_grad():
#                         fake_images = gen(fixed_z, fixed_labels, alpha, step)
#
#                         # 保存图像
#                         save_image(
#                             denorm(fake_images),
#                             os.path.join(class_out_dir,
#                                          f'class_{target_class}_step_{step}_iter_{total_iterations}.png'),
#                             nrow=int(math.sqrt(batch_size)),
#                             normalize=True
#                         )
#
#                         # 计算评估指标
#                         if len(real_data_for_eval) > 0:
#                             fid = calculate_fid_simple(fake_images, real_data_for_eval)
#                             all_fid.append(fid)
#
#                             # SSIM和PSNR
#                             if fake_images.shape[0] > 0 and len(real_data_for_eval) > 0:
#                                 fake_np = fake_images[0].cpu().numpy().squeeze()
#                                 real_np = real_data_for_eval[0].squeeze()
#                                 ssim = structural_similarity(fake_np, real_np, data_range=2.0)
#                                 psnr = peak_signal_noise_ratio(real_np, fake_np, data_range=2.0)
#                                 all_ssim.append(ssim)
#                                 all_psnr.append(psnr)
#
#                     gen.train()
#
#                     all_g_loss.append(g_loss.item())
#                     all_d_loss.append(d_loss.item())
#
#                 # 达到最大迭代次数就停止
#                 if total_iterations >= args.max_iterations_per_step:
#                     break
#
#             if total_iterations >= args.max_iterations_per_step:
#                 break
#
#         print(f"Completed Step {step} for Class {target_class}")
#
#     # 保存最终结果
#     np.save(os.path.join(class_out_dir, f'FID_class_{target_class}.npy'), all_fid)
#     np.save(os.path.join(class_out_dir, f'g_loss_class_{target_class}.npy'), all_g_loss)
#     np.save(os.path.join(class_out_dir, f'd_loss_class_{target_class}.npy'), all_d_loss)
#     np.save(os.path.join(class_out_dir, f'ssim_class_{target_class}.npy'), all_ssim)
#     np.save(os.path.join(class_out_dir, f'psnr_class_{target_class}.npy'), all_psnr)
#     np.save(os.path.join(class_out_dir, f'wasserstein_distance_class_{target_class}.npy'), wasserstein_distance_history)
#
#     print(f"Class {target_class} training completed!")
#     return all_fid, all_g_loss, all_d_loss
#
#
# def main():
#     parser = argparse.ArgumentParser()
#
#     # 基本参数
#     parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'fmnist'])
#     parser.add_argument('--batch_size', type=int, default=16)
#     parser.add_argument('--epochs_per_step', type=int, default=20)
#     parser.add_argument('--max_iterations_per_step', type=int, default=2000)
#     parser.add_argument('--max_samples_per_class', type=int, default=500)
#     parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
#
#     # 模型参数
#     parser.add_argument('--z_dim', type=int, default=16)
#     parser.add_argument('--n_classes', type=int, default=10)
#     parser.add_argument('--in_channels', type=int, default=16)
#     parser.add_argument('--img_channels', type=int, default=1)
#
#     # 训练参数
#     parser.add_argument('--lr_gen', type=float, default=1e-5)
#     parser.add_argument('--lr_critic', type=float, default=1.2e-4)
#     parser.add_argument('--lambda_gp', type=float, default=10.0)
#     parser.add_argument('--n_critic', type=int, default=1)
#     parser.add_argument('--n_gen', type=int, default=1)
#     parser.add_argument('--noise_type', type=str, default='normal', choices=['normal', 'uniform'])
#
#     # 输出参数
#     parser.add_argument('--out_dir', type=str, default='./single_class_results')
#     parser.add_argument('--sample_interval', type=int, default=100)
#
#     # 训练哪些类别
#     parser.add_argument('--train_classes', type=int, nargs='+', default=list(range(10)),
#                         help='Which classes to train (default: all 0-9)')
#
#     args = parser.parse_args()
#
#     # 创建输出目录
#     timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
#     args.out_dir = os.path.join(args.out_dir, f'{args.dataset}_{timestamp}')
#     os.makedirs(args.out_dir, exist_ok=True)
#
#     print(f"Training on device: {args.device}")
#     print(f"Dataset: {args.dataset}")
#     print(f"Classes to train: {args.train_classes}")
#     print(f"Output directory: {args.out_dir}")
#
#     # 依次训练每个类别
#     for class_id in args.train_classes:
#         try:
#             train_single_class(class_id, args)
#             print(f"✓ Class {class_id} completed successfully")
#         except Exception as e:
#             print(f"✗ Class {class_id} failed with error: {e}")
#             continue
#
#     print("\n" + "=" * 60)
#     print("ALL CLASSES TRAINING COMPLETED!")
#     print("=" * 60)
#
#
# if __name__ == "__main__":
#     main()
#
# # 训练所有类别
# # python train_single_class.py --dataset mnist --batch_size 16
#
# # 只训练特定类别
# # python train_single_class.py --dataset mnist --train_classes 0 1 2
#
# # 使用uniform噪声
# # python train_single_class.py --dataset mnist --noise_type uniform

import os
import argparse
import json
import csv
import math
import sys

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

from dfq_models import Generator, Discriminator2

from scipy.linalg import sqrtm


class DataManager:
    """数据管理器 - 封装所有数据加载相关功能"""

    def __init__(self, dataset_name="mnist", root_dir="./data"):
        self.dataset_name = dataset_name
        self.root_dir = root_dir

    def get_full_dataset(self, img_size, download=True):
        """获取完整数据集"""
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # 归一化到[-1, 1]
        ])

        if self.dataset_name == "mnist":
            return datasets.MNIST(
                root=self.root_dir,
                train=True,
                transform=transform,
                download=download
            )
        elif self.dataset_name == "fmnist":
            return datasets.FashionMNIST(
                root=self.root_dir,
                train=True,
                transform=transform,
                download=download
            )
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")

    def get_class_dataset(self, img_size, target_class, max_samples=500):
        """获取特定类别的数据集"""
        full_dataset = self.get_full_dataset(img_size)

        # 找到目标类别的所有索引
        indices = []
        for idx, (_, label) in enumerate(full_dataset):
            if label == target_class and len(indices) < max_samples:
                indices.append(idx)

        print(f"Found {len(indices)} samples for class {target_class}")
        return Subset(full_dataset, indices)

    def get_class_dataloader(self, img_size, target_class, batch_size, max_samples=500):
        """获取特定类别的数据加载器"""
        dataset = self.get_class_dataset(img_size, target_class, max_samples)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        ), dataset


class MetricsTracker:
    """训练指标跟踪器"""

    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.metrics = {
            'step': [],
            'epoch': [],
            'iteration': [],
            'g_loss': [],
            'd_loss': [],
            'wasserstein_distance': [],
            'alpha': [],
            'fid': [],
            'ssim': [],
            'psnr': [],
            'cos_similarity': []
        }

    def add_record(self, **kwargs):
        """添加一条记录"""
        for key, value in kwargs.items():
            if key in self.metrics:
                self.metrics[key].append(value)

    def save_to_csv(self, filename="training_metrics.csv"):
        """保存到CSV文件"""
        filepath = os.path.join(self.save_dir, filename)

        # 确保所有列表长度一致
        max_len = max(len(v) for v in self.metrics.values() if v)
        for key in self.metrics:
            while len(self.metrics[key]) < max_len:
                self.metrics[key].append(None)

        df = pd.DataFrame(self.metrics)
        df.to_csv(filepath, index=False)
        print(f"Metrics saved to {filepath}")

    def plot_training_curves(self, filename="training_curves.png"):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Training Metrics', fontsize=16)

        # 损失曲线
        if self.metrics['g_loss'] and self.metrics['d_loss']:
            axes[0, 0].plot(self.metrics['g_loss'], label='Generator Loss', alpha=0.7)
            axes[0, 0].plot(self.metrics['d_loss'], label='Discriminator Loss', alpha=0.7)
            axes[0, 0].set_title('Loss Curves')
            axes[0, 0].set_xlabel('Iteration')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # Wasserstein距离
        if self.metrics['wasserstein_distance']:
            axes[0, 1].plot(self.metrics['wasserstein_distance'], color='green', alpha=0.7)
            axes[0, 1].set_title('Wasserstein Distance')
            axes[0, 1].set_xlabel('Iteration')
            axes[0, 1].set_ylabel('Distance')
            axes[0, 1].grid(True, alpha=0.3)

        # FID分数
        if self.metrics['fid']:
            axes[0, 2].plot(self.metrics['fid'], color='red', alpha=0.7)
            axes[0, 2].set_title('FID Score (Lower is Better)')
            axes[0, 2].set_xlabel('Evaluation Point')
            axes[0, 2].set_ylabel('FID')
            axes[0, 2].grid(True, alpha=0.3)

        # SSIM
        if self.metrics['ssim']:
            axes[1, 0].plot(self.metrics['ssim'], color='blue', alpha=0.7)
            axes[1, 0].set_title('SSIM (Higher is Better)')
            axes[1, 0].set_xlabel('Evaluation Point')
            axes[1, 0].set_ylabel('SSIM')
            axes[1, 0].grid(True, alpha=0.3)

        # PSNR
        if self.metrics['psnr']:
            axes[1, 1].plot(self.metrics['psnr'], color='orange', alpha=0.7)
            axes[1, 1].set_title('PSNR (Higher is Better)')
            axes[1, 1].set_xlabel('Evaluation Point')
            axes[1, 1].set_ylabel('PSNR (dB)')
            axes[1, 1].grid(True, alpha=0.3)

        # Alpha值变化
        if self.metrics['alpha']:
            axes[1, 2].plot(self.metrics['alpha'], color='purple', alpha=0.7)
            axes[1, 2].set_title('Alpha (Fade-in Parameter)')
            axes[1, 2].set_xlabel('Iteration')
            axes[1, 2].set_ylabel('Alpha')
            axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = os.path.join(self.save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training curves saved to {filepath}")

    def save_summary(self, class_id, filename="training_summary.json"):
        """保存训练总结"""
        summary = {
            "class_id": class_id,
            "total_iterations": len(self.metrics['g_loss']),
            "final_metrics": {
                "generator_loss": self.metrics['g_loss'][-1] if self.metrics['g_loss'] else None,
                "discriminator_loss": self.metrics['d_loss'][-1] if self.metrics['d_loss'] else None,
                "best_fid": min(self.metrics['fid']) if self.metrics['fid'] else None,
                "best_ssim": max(self.metrics['ssim']) if self.metrics['ssim'] else None,
                "best_psnr": max(self.metrics['psnr']) if self.metrics['psnr'] else None,
            },
            "training_completed": True
        }

        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Training summary saved to {filepath}")


def gradient_penalty_ACGAN(critic, real, fake, alpha, step, labels, device="cpu"):
    """计算WGAN-GP的梯度惩罚项"""
    BATCH_SIZE, C, H, W = real.shape
    epsilon = torch.rand((BATCH_SIZE, 1, 1, 1)).repeat(1, C, H, W).to(device)
    interpolated = real * epsilon + fake.detach() * (1 - epsilon)
    interpolated.requires_grad_(True)

    mixed_scores = critic(interpolated, labels, alpha, step)

    gradient = torch.autograd.grad(
        inputs=interpolated,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True,
    )[0]

    gradient = gradient.view(gradient.shape[0], -1)
    gradient_norm = gradient.norm(2, dim=1)
    gradient_penalty = torch.mean((gradient_norm - 1) ** 2)
    return gradient_penalty

# 简化版本的fid
# def calculate_metrics(fake_images, real_images):
#     """计算评估指标"""
#     fake_np = fake_images.detach().cpu().numpy()
#     real_np = real_images if isinstance(real_images, np.ndarray) else real_images.detach().cpu().numpy()
#
#     # FID (简化版)
#     fake_flat = fake_np.reshape(fake_np.shape[0], -1)
#     real_flat = real_np.reshape(real_np.shape[0], -1)
#
#     mu_fake = np.mean(fake_flat, axis=0)
#     mu_real = np.mean(real_flat, axis=0)
#     fid = np.sum((mu_fake - mu_real) ** 2)
#
#     # SSIM和PSNR (使用第一张图像)
#     if fake_np.shape[0] > 0 and real_np.shape[0] > 0:
#         fake_img = fake_np[0].squeeze()
#         real_img = real_np[0].squeeze()
#
#         # 获取图像尺寸
#         img_height, img_width = fake_img.shape[-2:]
#         min_size = min(img_height, img_width)
#
#         # 只在图像足够大时计算SSIM
#         if min_size >= 7:
#             ssim = structural_similarity(fake_img, real_img, data_range=2.0)
#         else:
#             ssim = 0.0  # 图像太小，跳过SSIM计算
#             print(f"Image size {min_size}x{min_size} too small for SSIM, skipping...")
#
#         # PSNR可以在任何尺寸下计算
#         psnr = peak_signal_noise_ratio(real_img, fake_img, data_range=2.0)
#     else:
#         ssim, psnr = 0.0, 0.0
#
#     return fid, ssim, psnr

def calculate_metrics(fake_images, real_images):
    """计算评估指标"""
    fake_np = fake_images.detach().cpu().numpy()
    real_np = real_images if isinstance(real_images, np.ndarray) else real_images.detach().cpu().numpy()

    # FID (完整版)
    fake_flat = fake_np.reshape(fake_np.shape[0], -1)
    real_flat = real_np.reshape(real_np.shape[0], -1)

    # 计算均值和协方差矩阵
    mu_fake = np.mean(fake_flat, axis=0)
    mu_real = np.mean(real_flat, axis=0)

    # 计算协方差矩阵
    sigma_fake = np.cov(fake_flat, rowvar=False)
    sigma_real = np.cov(real_flat, rowvar=False)

    # 计算FID
    # 均值差异
    ssdiff = np.sum((mu_fake - mu_real) ** 2.0)

    # 协方差矩阵的几何平均
    try:
        covmean = sqrtm(sigma_fake.dot(sigma_real))
        # 处理数值精度问题
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        # 完整FID公式
        fid = ssdiff + np.trace(sigma_fake + sigma_real - 2.0 * covmean)
    except Exception as e:
        print(f"FID calculation failed: {e}")
        # 降级到简化版本
        fid = ssdiff

    # SSIM和PSNR (使用第一张图像)
    if fake_np.shape[0] > 0 and real_np.shape[0] > 0:
        fake_img = fake_np[0].squeeze()
        real_img = real_np[0].squeeze()

        # 获取图像尺寸
        img_height, img_width = fake_img.shape[-2:]
        min_size = min(img_height, img_width)

        # 只在图像足够大时计算SSIM
        if min_size >= 7:
            ssim = structural_similarity(fake_img, real_img, data_range=2.0)
        else:
            ssim = 0.0  # 图像太小，跳过SSIM计算
            print(f"Image size {min_size}x{min_size} too small for SSIM, skipping...")

        # PSNR可以在任何尺寸下计算
        psnr = peak_signal_noise_ratio(real_img, fake_img, data_range=2.0)
    else:
        ssim, psnr = 0.0, 0.0

    return fid, ssim, psnr

def denorm(x):
    """反归一化"""
    return (x + 1) / 2


def save_model_checkpoint(model, optimizer, epoch, step, filepath):
    """保存模型检查点"""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'step': step
    }
    torch.save(checkpoint, filepath)


def train_single_class(target_class, args):
    """训练单个类别的Progressive GAN"""

    print(f"\n{'=' * 70}")
    print(f"Starting Training for Class {target_class}")
    print(f"{'=' * 70}")

    # 创建类别专用目录
    class_dir = os.path.join(args.out_dir, f'class_{target_class}')
    os.makedirs(class_dir, exist_ok=True)

    # 创建子目录
    images_dir = os.path.join(class_dir, 'generated_images')
    checkpoints_dir = os.path.join(class_dir, 'checkpoints')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    # 初始化数据管理器和指标跟踪器
    data_manager = DataManager(args.dataset)
    metrics_tracker = MetricsTracker(class_dir)

    # 保存配置
    config = vars(args).copy()
    config['target_class'] = target_class
    with open(os.path.join(class_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # 初始化模型
    gen = Generator(
        z_dim=args.z_dim,
        n_classes=args.n_classes,
        in_channels=args.in_channels,
        img_channels=args.img_channels
    ).to(args.device)

    critic = Discriminator2(
        in_channels=args.in_channels,
        n_classes=args.n_classes,
        img_channels=args.img_channels
    ).to(args.device)

    # 优化器
    opt_gen = optim.Adam(gen.parameters(), lr=args.lr_gen, betas=(0.0, 0.9))
    opt_critic = optim.Adam(critic.parameters(), lr=args.lr_critic, betas=(0.0, 0.9))

    # 混合精度
    scaler_gen = torch.cuda.amp.GradScaler()
    scaler_critic = torch.cuda.amp.GradScaler()

    # Progressive训练配置
    resolutions = [4, 8, 16, 28]
    batch_sizes = [args.batch_size, args.batch_size, max(1, args.batch_size // 2), max(1, args.batch_size // 4)]

    total_iterations = 0

    # 开始Progressive训练
    for step in range(len(resolutions)):
        step = 3
        img_size = resolutions[step]
        batch_size = batch_sizes[step]

        print(f"\n Progressive Step {step}: {img_size}x{img_size} resolution")
        print(f"   Batch size: {batch_size}")

        # 获取当前分辨率的数据
        dataloader, dataset = data_manager.get_class_dataloader(
            img_size, target_class, batch_size, args.max_samples_per_class
        )

        # for batch_idx, (images, labels) in enumerate(dataloader):
        #     print(f"Batch shape: {images.shape}")  # [batch_size, channels, height, width]
        #     print(f"Single image shape: {images[0].shape}")  # [channels, height, width]
        #     print(f"Labels shape: {labels.shape}")
        #     save_image(
        #         denorm(images[0]),
        #         os.path.join(images_dir, f'step_{step}_iter_{total_iterations}.png'),
        #         nrow=int(math.sqrt(batch_size)),
        #         normalize=True
        #     )
        #     break
        #
        # print(dataset)
        # sys.exit()

        # 准备评估数据

        eval_data = []
        for batch_idx, (data, _) in enumerate(dataloader):
            eval_data.append(data.cpu().numpy())
            if len(eval_data) >= 10:  # 限制评估数据量
                break
        eval_data = np.concatenate(eval_data, axis=0) if eval_data else None

        # 固定噪声用于可视化
        if args.noise_type == "normal":
            fixed_z = torch.randn(batch_size, args.z_dim, 1, 1).to(args.device)
        else:
            fixed_z = torch.rand(batch_size, args.z_dim, 1, 1).to(args.device)

        fixed_labels = torch.full((batch_size,), target_class, dtype=torch.long).to(args.device)

        # 训练当前分辨率
        step_iterations = 0

        for epoch in range(args.epochs_per_step):
            # 计算fade-in参数
            alpha = min(1.0, (epoch + 1) / (args.epochs_per_step * 0.5))

            print(f"\n Epoch [{epoch + 1}/{args.epochs_per_step}] - Alpha: {alpha:.3f}")

            loop = tqdm(dataloader, desc=f"Class {target_class}, Step {step}")

            for batch_idx, (real_images, _) in enumerate(loop):
                real_images = real_images.to(args.device)
                labels = torch.full((real_images.shape[0],), target_class, dtype=torch.long).to(args.device)
                cur_batch_size = real_images.shape[0]

                # 训练Critic
                for _ in range(args.n_critic):
                    if args.noise_type == "normal":
                        z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device) # [16, 16, 1, 1]
                    else:
                        z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

                    with torch.cuda.amp.autocast():
                        fake_images = gen(z, labels, alpha, step)

                        print(fake_images.shape)

                        save_image(
                            denorm(fake_images[0]),
                            os.path.join(images_dir, f'step_{step}_iter_{total_iterations}.png'),
                            nrow=int(math.sqrt(batch_size)),
                            normalize=True
                        )

                        real_validity = critic(real_images, labels, alpha, step)
                        fake_validity = critic(fake_images.detach(), labels, alpha, step)

                        gp = gradient_penalty_ACGAN(critic, real_images, fake_images, alpha, step, labels, args.device)

                        d_loss = (
                                -(torch.mean(real_validity) - torch.mean(fake_validity))
                                + args.lambda_gp * gp
                                + 0.001 * torch.mean(real_validity ** 2)
                        )

                        wasserstein_distance = torch.mean(real_validity) - torch.mean(fake_validity)

                    opt_critic.zero_grad()
                    scaler_critic.scale(d_loss).backward()
                    scaler_critic.step(opt_critic)
                    scaler_critic.update()

                # 训练Generator
                for _ in range(args.n_gen):
                    with torch.cuda.amp.autocast():
                        fake_images = gen(z, labels, alpha, step)
                        fake_validity = critic(fake_images, labels, alpha, step)
                        g_loss = -torch.mean(fake_validity)

                    opt_gen.zero_grad()
                    scaler_gen.scale(g_loss).backward()
                    scaler_gen.step(opt_gen)
                    scaler_gen.update()

                # 记录基础指标
                metrics_tracker.add_record(
                    step=step,
                    epoch=epoch,
                    iteration=total_iterations,
                    g_loss=g_loss.item(),
                    d_loss=d_loss.item(),
                    wasserstein_distance=wasserstein_distance.item(),
                    alpha=alpha
                )

                # 更新进度条
                loop.set_postfix({
                    'D_loss': f'{d_loss.item():.4f}',
                    'G_loss': f'{g_loss.item():.4f}',
                    'W_dist': f'{wasserstein_distance.item():.4f}'
                })

                total_iterations += 1
                step_iterations += 1

                # 定期评估和保存
                if total_iterations % args.sample_interval == 0:
                    gen.eval()
                    with torch.no_grad():
                        sample_images = gen(fixed_z, fixed_labels, alpha, step)

                        # 保存生成图像
                        save_image(
                            denorm(sample_images),
                            os.path.join(images_dir, f'step_{step}_iter_{total_iterations}.png'),
                            nrow=int(math.sqrt(batch_size)),
                            normalize=True
                        )

                        # 计算评估指标
                        if eval_data is not None:
                            fid, ssim, psnr = calculate_metrics(sample_images, eval_data)
                            metrics_tracker.add_record(fid=fid, ssim=ssim, psnr=psnr)

                    gen.train()

                # 保存检查点
                if total_iterations % args.checkpoint_interval == 0:
                    save_model_checkpoint(
                        gen, opt_gen, epoch, step,
                        os.path.join(checkpoints_dir, f'generator_step_{step}_iter_{total_iterations}.pth')
                    )
                    save_model_checkpoint(
                        critic, opt_critic, epoch, step,
                        os.path.join(checkpoints_dir, f'discriminator_step_{step}_iter_{total_iterations}.pth')
                    )

                # 达到最大迭代次数
                if step_iterations >= args.max_iterations_per_step:
                    break

            if step_iterations >= args.max_iterations_per_step:
                break

        print(f" Completed Step {step} for Class {target_class}")

    # 保存最终结果
    print(f"\n Saving final results for Class {target_class}...")

    # 保存CSV格式的指标
    metrics_tracker.save_to_csv(f'class_{target_class}_metrics.csv')

    # 绘制并保存训练曲线
    metrics_tracker.plot_training_curves(f'class_{target_class}_training_curves.png')

    # 保存训练总结
    metrics_tracker.save_summary(target_class, f'class_{target_class}_summary.json')

    # 保存最终模型
    save_model_checkpoint(
        gen, opt_gen, args.epochs_per_step - 1, len(resolutions) - 1,
        os.path.join(checkpoints_dir, f'final_generator_class_{target_class}.pth')
    )
    save_model_checkpoint(
        critic, opt_critic, args.epochs_per_step - 1, len(resolutions) - 1,
        os.path.join(checkpoints_dir, f'final_discriminator_class_{target_class}.pth')
    )

    print(f" Class {target_class} training completed successfully!")
    print(f" Results saved in: {class_dir}")

    return True


def main():
    parser = argparse.ArgumentParser(description='Progressive GAN - Single Class Training')

    # 数据集参数
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'fmnist'])
    parser.add_argument('--max_samples_per_class', type=int, default=500)

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs_per_step', type=int, default=20)
    parser.add_argument('--max_iterations_per_step', type=int, default=1000)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    # 模型参数
    parser.add_argument('--z_dim', type=int, default=16)
    parser.add_argument('--n_classes', type=int, default=10)
    parser.add_argument('--in_channels', type=int, default=16)
    parser.add_argument('--img_channels', type=int, default=1)

    # 优化参数
    parser.add_argument('--lr_gen', type=float, default=1e-5)
    parser.add_argument('--lr_critic', type=float, default=1.2e-4)
    parser.add_argument('--lambda_gp', type=float, default=10.0)
    parser.add_argument('--n_critic', type=int, default=1)
    parser.add_argument('--n_gen', type=int, default=1)
    parser.add_argument('--noise_type', type=str, default='normal', choices=['normal', 'uniform'])

    # 输出和保存参数
    parser.add_argument('--out_dir', type=str, default='./progressive_single_class_results')
    parser.add_argument('--sample_interval', type=int, default=10)
    parser.add_argument('--checkpoint_interval', type=int, default=100)

    # 训练类别选择
    parser.add_argument('--train_classes', type=int, nargs='+', default=[5],
                        help='Which classes to train (e.g., --train_classes 0 1 2)')

    args = parser.parse_args()

    # 创建输出目录
    timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
    args.out_dir = os.path.join(args.out_dir, f'{args.dataset}_{timestamp}')
    os.makedirs(args.out_dir, exist_ok=True)


    print(f"Progressive GAN Single Class Training")
    print(f"Dataset: {args.dataset.upper()}")
    print(f"Classes to train: {args.train_classes}")
    print(f"Device: {args.device}")
    print(f"Output directory: {args.out_dir}")

    # 保存全局配置
    with open(os.path.join(args.out_dir, 'global_config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # 训练统计
    success_count = 0
    total_count = len(args.train_classes)

    # 依次训练每个类别
    for class_id in args.train_classes:
        try:
            print(f"\n{'🔄' * 20} Starting Class {class_id} {'🔄' * 20}")
            success = train_single_class(class_id, args)
            if success:
                success_count += 1
                print(f"Class {class_id} completed successfully!")
        except Exception as e:
            print(f"Class {class_id} failed with error: {str(e)}")
            continue

    # 最终统计
    print(f"\n{'=' * 80}")
    print(f"TRAINING COMPLETED!")
    print(f"Successfully trained: {success_count}/{total_count} classes")
    print(f"All results saved in: {args.out_dir}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
