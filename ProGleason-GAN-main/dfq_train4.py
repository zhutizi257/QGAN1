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

from dfq_models2 import Generator, Discriminator2

from scipy.linalg import sqrtm
import warnings
warnings.filterwarnings('ignore')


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


def get_gradient_norm(model):
    """计算模型梯度的L2范数"""
    total_norm = 0
    param_count = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            param_count += 1

    if param_count > 0:
        return total_norm ** (1. / 2)
    else:
        return 0.0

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
    """训练单个类别的渐进式GAN"""

    print(f"\n{'=' * 70}")
    print(f"开始训练类别 {target_class}")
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
    scheduler_gen = torch.optim.lr_scheduler.ExponentialLR(opt_gen, gamma=0.99)
    scheduler_critic = torch.optim.lr_scheduler.ExponentialLR(opt_critic, gamma=0.99)

    # 渐进式训练配置
    resolutions = [4, 8, 12, 16, 20, 24, 28]
    # batch_sizes = [args.batch_size, args.batch_size, max(1, args.batch_size // 2), max(1, args.batch_size // 4)]
    batch_sizes = [32, 24, 20, 16, 12, 8, 6]

    total_iterations = 0

    # 开始渐进式训练
    for step in range(len(resolutions)):
        img_size = resolutions[step]
        batch_size = batch_sizes[step]

        print(f"\n 渐进式步骤 {step}: {img_size}x{img_size} 分辨率")
        print(f"   批次大小: {batch_size}")

        # 获取当前分辨率的数据
        dataloader, dataset = data_manager.get_class_dataloader(
            img_size, target_class, batch_size, args.max_samples_per_class
        )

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

            print(f"\n 轮次 [{epoch + 1}/{args.epochs_per_step}] - 透明度: {alpha:.3f}")

            loop = tqdm(dataloader, desc=f"类别 {target_class}, 步骤 {step}")

            for batch_idx, (real_images, _) in enumerate(loop):
                real_images = real_images.to(args.device)
                labels = torch.full((real_images.shape[0],), target_class, dtype=torch.long).to(args.device)
                cur_batch_size = real_images.shape[0]

                # 用于存储梯度信息
                d_grad_norm = 0.0
                g_grad_norm = 0.0

                # === 先训练判别器（多次） ===
                for critic_iter in range(args.n_critic):
                    # 生成噪声
                    if args.noise_type == "normal":
                        z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
                    else:
                        z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

                    with torch.cuda.amp.autocast():
                        fake_images = gen(z, labels, alpha, step)
                        real_validity = critic(real_images, labels, alpha, step)
                        fake_validity = critic(fake_images.detach(), labels, alpha, step)

                        gp = gradient_penalty_ACGAN(critic, real_images, fake_images, alpha, step, labels, args.device)

                        d_loss = (
                                -(torch.mean(real_validity) - torch.mean(fake_validity))
                                + args.lambda_gp * gp
                        )

                        wasserstein_distance = torch.mean(real_validity) - torch.mean(fake_validity)

                    opt_critic.zero_grad()
                    scaler_critic.scale(d_loss).backward()
                    scaler_critic.unscale_(opt_critic)

                    # 记录第一次判别器训练的梯度范数
                    if critic_iter == 0:
                        d_grad_norm = sum(
                            p.grad.norm().item() ** 2 for p in critic.parameters() if p.grad is not None) ** 0.5

                    torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
                    scaler_critic.step(opt_critic)
                    scaler_critic.update()

                # === 再训练生成器（少次） ===
                for gen_iter in range(args.n_gen):
                    if args.noise_type == "normal":
                        z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
                    else:
                        z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

                    with torch.cuda.amp.autocast():
                        fake_images = gen(z, labels, alpha, step)
                        fake_validity = critic(fake_images, labels, alpha, step)
                        g_loss = -torch.mean(fake_validity)

                    opt_gen.zero_grad()
                    scaler_gen.scale(g_loss).backward()
                    scaler_gen.unscale_(opt_gen)

                    # 记录生成器梯度范数
                    if gen_iter == 0:
                        g_grad_norm = sum(
                            p.grad.norm().item() ** 2 for p in gen.parameters() if p.grad is not None) ** 0.5

                    torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
                    scaler_gen.step(opt_gen)
                    scaler_gen.update()

                # === 梯度监控（现在移到这里） ===
                if total_iterations % 10 == 0:
                    print(f"Iter {total_iterations}: G_grad: {g_grad_norm:.4f}, D_grad: {d_grad_norm:.4f}")

                    # 异常检测
                    if g_grad_norm > 50:
                        print(f"⚠️  生成器梯度爆炸: {g_grad_norm:.2f}")
                    elif g_grad_norm < 1e-6:
                        print(f"⚠️  生成器梯度消失: {g_grad_norm:.6f}")

                    if d_grad_norm > 50:
                        print(f"⚠️  判别器梯度爆炸: {d_grad_norm:.2f}")
                    elif d_grad_norm < 1e-6:
                        print(f"⚠️  判别器梯度消失: {d_grad_norm:.6f}")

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
                    '判别器损失': f'{d_loss.item():.4f}',
                    '生成器损失': f'{g_loss.item():.4f}',
                    'W距离': f'{wasserstein_distance.item():.4f}'
                })

                total_iterations += 1
                step_iterations += 1

                # 定期评估和保存
                if total_iterations % args.sample_interval == 0:
                    gen.eval()
                    with torch.no_grad():
                        sample_images = gen(fixed_z, fixed_labels, alpha, step)

                        # 为每张图像创建单独的文件夹
                        iter_dir = os.path.join(images_dir, f'step_{step}_iter_{total_iterations}')
                        os.makedirs(iter_dir, exist_ok=True)

                        # 保存每张图像为单独文件
                        for i, img in enumerate(sample_images):
                            save_image(
                                denorm(img),
                                os.path.join(iter_dir, f'generated_image_{i:03d}.png'),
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

            scheduler_gen.step()
            scheduler_critic.step()
        print(f" 类别 {target_class} 的步骤 {step} 训练完成")

    # 保存最终结果
    print(f"\n 正在保存类别 {target_class} 的最终结果...")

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

    print(f" 类别 {target_class} 训练成功完成!")
    print(f" 结果保存在: {class_dir}")

    return True


def main():
    parser = argparse.ArgumentParser(description='渐进式GAN - 单类别训练')

    # 数据集参数
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'fmnist'])
    parser.add_argument('--max_samples_per_class', type=int, default=500)

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs_per_step', type=int, default=50)
    parser.add_argument('--max_iterations_per_step', type=int, default=2000)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    # 模型参数
    parser.add_argument('--z_dim', type=int, default=16)
    parser.add_argument('--n_classes', type=int, default=10)
    parser.add_argument('--in_channels', type=int, default=16)
    parser.add_argument('--img_channels', type=int, default=1)

    # 优化参数
    # 修改默认参数
    parser.add_argument('--lr_gen', type=float, default=5e-5)  # 降低生成器学习率
    parser.add_argument('--lr_critic', type=float, default=1e-4)  # 判别器学习率稍高
    parser.add_argument('--lambda_gp', type=float, default=10.0)
    parser.add_argument('--n_critic', type=int, default=5)  # 增加判别器训练次数
    parser.add_argument('--n_gen', type=int, default=1)  # 生成器训练1次
    parser.add_argument('--noise_type', type=str, default='normal', choices=['normal', 'uniform'])

    # 输出和保存参数
    parser.add_argument('--out_dir', type=str, default='./progressive_single_class_results')
    parser.add_argument('--sample_interval', type=int, default=10)
    parser.add_argument('--checkpoint_interval', type=int, default=100)

    # 训练类别选择
    parser.add_argument('--train_classes', type=int, nargs='+', default=[5],
                        help='要训练的类别 (例如: --train_classes 0 1 2)')

    args = parser.parse_args()

    # 创建输出目录
    timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
    args.out_dir = os.path.join(args.out_dir, f'{args.dataset}_{timestamp}')
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"渐进式GAN 单类别训练")
    print(f"数据集: {args.dataset.upper()}")
    print(f"训练类别: {args.train_classes}")
    print(f"设备: {args.device}")
    print(f"输出目录: {args.out_dir}")

    # 保存全局配置
    with open(os.path.join(args.out_dir, 'global_config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # 训练统计
    success_count = 0
    total_count = len(args.train_classes)

    # 依次训练每个类别
    for class_id in args.train_classes:
        try:
            print(f"\n{'🔄' * 20} 开始训练类别 {class_id} {'🔄' * 20}")
            success = train_single_class(class_id, args)
            if success:
                success_count += 1
                print(f"类别 {class_id} 训练成功完成!")
        except Exception as e:
            print(f"类别 {class_id} 训练失败，错误: {str(e)}")
            continue

    # 最终统计
    print(f"\n{'=' * 80}")
    print(f"训练完成!")
    print(f"成功训练: {success_count}/{total_count} 个类别")
    print(f"所有结果保存在: {args.out_dir}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()













