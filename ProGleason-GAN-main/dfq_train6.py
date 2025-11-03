import os
import argparse
import json
import csv
import math
import sys
import datetime

# 添加这行来抑制 macOS 的 malloc 警告
os.environ['MallocStackLogging'] = '0'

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
import torch.nn.functional as F


from dfq_models4 import Generator, Discriminator2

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
    """训练指标跟踪器 - 支持实时保存"""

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

        # 创建实时保存文件路径
        self.csv_file = os.path.join(save_dir, "training_metrics_realtime.csv")
        self.fid_file = os.path.join(save_dir, "fid_realtime.csv")

        # 初始化CSV文件头
        self._init_csv_files()

    def _init_csv_files(self):
        """初始化CSV文件头"""
        try:
            # 主要指标文件
            if not os.path.exists(self.csv_file):
                df_header = pd.DataFrame(columns=list(self.metrics.keys()))
                df_header.to_csv(self.csv_file, index=False)

            # FID专用文件
            if not os.path.exists(self.fid_file):
                fid_header = pd.DataFrame(columns=['iteration', 'step', 'epoch', 'fid', 'ssim', 'psnr', 'timestamp'])
                fid_header.to_csv(self.fid_file, index=False)

            print(f"📁 实时保存文件初始化完成:")
            print(f"   - 指标文件: {self.csv_file}")
            print(f"   - FID文件: {self.fid_file}")

        except Exception as e:
            print(f"初始化CSV文件失败: {e}")

    def add_record(self, **kwargs):
        """添加一条记录并实时保存"""
        # 添加到内存
        for key, value in kwargs.items():
            if key in self.metrics:
                self.metrics[key].append(value)

        # 实时保存到CSV
        self._save_realtime_record(**kwargs)

        # 如果包含FID，单独保存
        if 'fid' in kwargs:
            self._save_fid_record(**kwargs)

    def _save_realtime_record(self, **kwargs):
        """实时保存记录到CSV"""
        try:
            # 创建当前记录
            record = {}
            for key in self.metrics.keys():
                if key in kwargs:
                    record[key] = kwargs[key]
                elif self.metrics[key]:
                    record[key] = self.metrics[key][-1]  # 使用最后一个值
                else:
                    record[key] = None

            # 追加到CSV
            df_new = pd.DataFrame([record])
            df_new.to_csv(self.csv_file, mode='a', header=False, index=False)

        except Exception as e:
            print(f"实时保存失败: {e}")

    def _save_fid_record(self, **kwargs):
        """专门保存FID记录"""
        try:
            fid_record = {
                'iteration': kwargs.get('iteration', len(self.metrics['fid'])),
                'step': kwargs.get('step', self.metrics['step'][-1] if self.metrics['step'] else None),
                'epoch': kwargs.get('epoch', self.metrics['epoch'][-1] if self.metrics['epoch'] else None),
                'fid': kwargs.get('fid', None),
                'ssim': kwargs.get('ssim', None),
                'psnr': kwargs.get('psnr', None),
                'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

            # 追加到FID文件
            df_fid = pd.DataFrame([fid_record])
            df_fid.to_csv(self.fid_file, mode='a', header=False, index=False)

            # 同时保存当前最佳FID
            self._save_best_fid()

            print(f"💾 FID保存: {fid_record['fid']:.3f} (iter {fid_record['iteration']})")

        except Exception as e:
            print(f"FID实时保存失败: {e}")

    def _save_best_fid(self):
        """保存当前最佳FID"""
        try:
            if self.metrics['fid']:
                best_fid = min(self.metrics['fid'])
                best_idx = self.metrics['fid'].index(best_fid)

                best_info = {
                    'best_fid': best_fid,
                    'best_fid_iteration': self.metrics['iteration'][best_idx] if len(
                        self.metrics['iteration']) > best_idx else best_idx,
                    'current_fid': self.metrics['fid'][-1],
                    'total_evaluations': len(self.metrics['fid']),
                    'improvement': best_fid < self.metrics['fid'][-1],
                    'last_updated': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }

                best_fid_file = os.path.join(self.save_dir, "best_fid_realtime.json")
                with open(best_fid_file, 'w') as f:
                    json.dump(best_info, f, indent=2)

                # 如果是新的最佳FID，给出提示
                if len(self.metrics['fid']) == 1 or best_fid == self.metrics['fid'][-1]:
                    print(f"🎉 新最佳FID: {best_fid:.3f}!")

        except Exception as e:
            print(f"最佳FID保存失败: {e}")

    def save_to_csv(self, filename="training_metrics.csv"):
        """保存完整指标到CSV文件"""
        filepath = os.path.join(self.save_dir, filename)

        # 确保所有列表长度一致
        max_len = max(len(v) for v in self.metrics.values() if v) if any(self.metrics.values()) else 0
        for key in self.metrics:
            while len(self.metrics[key]) < max_len:
                self.metrics[key].append(None)

        df = pd.DataFrame(self.metrics)
        df.to_csv(filepath, index=False)
        print(f"📊 完整指标已保存: {filepath}")

    def plot_training_curves(self, filename="training_curves.png"):
        """绘制训练曲线 - 增强版"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Training Metrics (Real-time Updated)', fontsize=16)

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

        # FID分数 - 增强显示
        if self.metrics['fid']:
            axes[0, 2].plot(self.metrics['fid'], color='red', alpha=0.7, marker='o', markersize=4)
            best_fid = min(self.metrics['fid'])
            axes[0, 2].set_title(f'FID Score (Best: {best_fid:.2f})')
            axes[0, 2].set_xlabel('Evaluation Point')
            axes[0, 2].set_ylabel('FID')
            axes[0, 2].grid(True, alpha=0.3)

            # 标记最佳点
            best_idx = self.metrics['fid'].index(best_fid)
            axes[0, 2].scatter(best_idx, best_fid, color='green', s=100, zorder=5)

        # SSIM
        if self.metrics['ssim']:
            axes[1, 0].plot(self.metrics['ssim'], color='blue', alpha=0.7, marker='s', markersize=4)
            best_ssim = max(self.metrics['ssim'])
            axes[1, 0].set_title(f'SSIM (Best: {best_ssim:.4f})')
            axes[1, 0].set_xlabel('Evaluation Point')
            axes[1, 0].set_ylabel('SSIM')
            axes[1, 0].grid(True, alpha=0.3)

        # PSNR
        if self.metrics['psnr']:
            axes[1, 1].plot(self.metrics['psnr'], color='orange', alpha=0.7, marker='^', markersize=4)
            best_psnr = max(self.metrics['psnr'])
            axes[1, 1].set_title(f'PSNR (Best: {best_psnr:.2f} dB)')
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
        print(f"📈 训练曲线已保存: {filepath}")

    def plot_fid_realtime(self):
        """单独绘制FID实时曲线"""
        if not self.metrics['fid']:
            return

        plt.figure(figsize=(12, 6))
        plt.plot(self.metrics['fid'], color='red', alpha=0.7, marker='o', markersize=6, linewidth=2)

        best_fid = min(self.metrics['fid'])
        plt.title(f'FID Score Evolution (Best: {best_fid:.2f})', fontsize=14)
        plt.xlabel('Evaluation Point', fontsize=12)
        plt.ylabel('FID Score', fontsize=12)
        plt.grid(True, alpha=0.3)

        # 标记最佳点
        best_idx = self.metrics['fid'].index(best_fid)
        plt.scatter(best_idx, best_fid, color='green', s=100, zorder=5,
                    label=f'Best FID: {best_fid:.2f}')
        plt.legend()

        filepath = os.path.join(self.save_dir, "fid_realtime_curve.png")
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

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
                "final_fid": self.metrics['fid'][-1] if self.metrics['fid'] else None,
                "fid_evaluations": len(self.metrics['fid']),
            },
            "training_completed": True,
            "last_updated": datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        filepath = os.path.join(self.save_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"📋 训练总结已保存: {filepath}")

# class MetricsTracker:
#     """训练指标跟踪器"""
#
#     def __init__(self, save_dir):
#         self.save_dir = save_dir
#         self.metrics = {
#             'step': [],
#             'epoch': [],
#             'iteration': [],
#             'g_loss': [],
#             'd_loss': [],
#             'wasserstein_distance': [],
#             'alpha': [],
#             'fid': [],
#             'ssim': [],
#             'psnr': [],
#             'cos_similarity': []
#         }
#
#     def add_record(self, **kwargs):
#         """添加一条记录"""
#         for key, value in kwargs.items():
#             if key in self.metrics:
#                 self.metrics[key].append(value)
#
#     def save_to_csv(self, filename="training_metrics.csv"):
#         """保存到CSV文件"""
#         filepath = os.path.join(self.save_dir, filename)
#
#         # 确保所有列表长度一致
#         max_len = max(len(v) for v in self.metrics.values() if v)
#         for key in self.metrics:
#             while len(self.metrics[key]) < max_len:
#                 self.metrics[key].append(None)
#
#         df = pd.DataFrame(self.metrics)
#         df.to_csv(filepath, index=False)
#         print(f"Metrics saved to {filepath}")
#
#     def plot_training_curves(self, filename="training_curves.png"):
#         """绘制训练曲线"""
#         fig, axes = plt.subplots(2, 3, figsize=(18, 12))
#         fig.suptitle('Training Metrics', fontsize=16)
#
#         # 损失曲线
#         if self.metrics['g_loss'] and self.metrics['d_loss']:
#             axes[0, 0].plot(self.metrics['g_loss'], label='Generator Loss', alpha=0.7)
#             axes[0, 0].plot(self.metrics['d_loss'], label='Discriminator Loss', alpha=0.7)
#             axes[0, 0].set_title('Loss Curves')
#             axes[0, 0].set_xlabel('Iteration')
#             axes[0, 0].set_ylabel('Loss')
#             axes[0, 0].legend()
#             axes[0, 0].grid(True, alpha=0.3)
#
#         # Wasserstein距离
#         if self.metrics['wasserstein_distance']:
#             axes[0, 1].plot(self.metrics['wasserstein_distance'], color='green', alpha=0.7)
#             axes[0, 1].set_title('Wasserstein Distance')
#             axes[0, 1].set_xlabel('Iteration')
#             axes[0, 1].set_ylabel('Distance')
#             axes[0, 1].grid(True, alpha=0.3)
#
#         # FID分数
#         if self.metrics['fid']:
#             axes[0, 2].plot(self.metrics['fid'], color='red', alpha=0.7)
#             axes[0, 2].set_title('FID Score (Lower is Better)')
#             axes[0, 2].set_xlabel('Evaluation Point')
#             axes[0, 2].set_ylabel('FID')
#             axes[0, 2].grid(True, alpha=0.3)
#
#         # SSIM
#         if self.metrics['ssim']:
#             axes[1, 0].plot(self.metrics['ssim'], color='blue', alpha=0.7)
#             axes[1, 0].set_title('SSIM (Higher is Better)')
#             axes[1, 0].set_xlabel('Evaluation Point')
#             axes[1, 0].set_ylabel('SSIM')
#             axes[1, 0].grid(True, alpha=0.3)
#
#         # PSNR
#         if self.metrics['psnr']:
#             axes[1, 1].plot(self.metrics['psnr'], color='orange', alpha=0.7)
#             axes[1, 1].set_title('PSNR (Higher is Better)')
#             axes[1, 1].set_xlabel('Evaluation Point')
#             axes[1, 1].set_ylabel('PSNR (dB)')
#             axes[1, 1].grid(True, alpha=0.3)
#
#         # Alpha值变化
#         if self.metrics['alpha']:
#             axes[1, 2].plot(self.metrics['alpha'], color='purple', alpha=0.7)
#             axes[1, 2].set_title('Alpha (Fade-in Parameter)')
#             axes[1, 2].set_xlabel('Iteration')
#             axes[1, 2].set_ylabel('Alpha')
#             axes[1, 2].grid(True, alpha=0.3)
#
#         plt.tight_layout()
#         filepath = os.path.join(self.save_dir, filename)
#         plt.savefig(filepath, dpi=300, bbox_inches='tight')
#         plt.close()
#         print(f"Training curves saved to {filepath}")
#
#     def save_summary(self, class_id, filename="training_summary.json"):
#         """保存训练总结"""
#         summary = {
#             "class_id": class_id,
#             "total_iterations": len(self.metrics['g_loss']),
#             "final_metrics": {
#                 "generator_loss": self.metrics['g_loss'][-1] if self.metrics['g_loss'] else None,
#                 "discriminator_loss": self.metrics['d_loss'][-1] if self.metrics['d_loss'] else None,
#                 "best_fid": min(self.metrics['fid']) if self.metrics['fid'] else None,
#                 "best_ssim": max(self.metrics['ssim']) if self.metrics['ssim'] else None,
#                 "best_psnr": max(self.metrics['psnr']) if self.metrics['psnr'] else None,
#             },
#             "training_completed": True
#         }
#
#         filepath = os.path.join(self.save_dir, filename)
#         with open(filepath, 'w') as f:
#             json.dump(summary, f, indent=2)
#         print(f"Training summary saved to {filepath}")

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

# def calculate_metrics(fake_images, real_images):
#     """计算评估指标"""
#     fake_np = fake_images.detach().cpu().numpy()
#     real_np = real_images if isinstance(real_images, np.ndarray) else real_images.detach().cpu().numpy()
#
#     # FID (完整版)
#     fake_flat = fake_np.reshape(fake_np.shape[0], -1)
#     real_flat = real_np.reshape(real_np.shape[0], -1)
#
#     # 计算均值和协方差矩阵
#     mu_fake = np.mean(fake_flat, axis=0)
#     mu_real = np.mean(real_flat, axis=0)
#
#     # 计算协方差矩阵
#     sigma_fake = np.cov(fake_flat, rowvar=False)
#     sigma_real = np.cov(real_flat, rowvar=False)
#
#     # 计算FID
#     # 均值差异
#     ssdiff = np.sum((mu_fake - mu_real) ** 2.0)
#
#     # 协方差矩阵的几何平均
#     try:
#         covmean = sqrtm(sigma_fake.dot(sigma_real))
#         # 处理数值精度问题
#         if np.iscomplexobj(covmean):
#             covmean = covmean.real
#
#         # 完整FID公式
#         fid = ssdiff + np.trace(sigma_fake + sigma_real - 2.0 * covmean)
#     except Exception as e:
#         print(f"FID calculation failed: {e}")
#         # 降级到简化版本
#         fid = ssdiff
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
    """计算评估指标 - 修复JSON序列化问题"""
    try:
        # 确保输入数据格式正确
        fake_np = fake_images.detach().cpu().numpy().astype(np.float32)
        real_np = real_images if isinstance(real_images, np.ndarray) else real_images.detach().cpu().numpy()
        real_np = real_np.astype(np.float32)

        # 检查数据有效性
        if fake_np.shape[0] == 0 or real_np.shape[0] == 0:
            print("⚠️ 输入数据为空，返回默认值")
            return 999.0, 0.0, 0.0

        # FID计算
        fake_flat = fake_np.reshape(fake_np.shape[0], -1)
        real_flat = real_np.reshape(real_np.shape[0], -1)

        # 计算均值
        mu_fake = np.mean(fake_flat, axis=0)
        mu_real = np.mean(real_flat, axis=0)

        # 均值差异
        ssdiff = np.sum((mu_fake - mu_real) ** 2.0)

        # 计算协方差矩阵（只在样本数足够时）
        if fake_flat.shape[0] > 1 and real_flat.shape[0] > 1:
            try:
                sigma_fake = np.cov(fake_flat, rowvar=False)
                sigma_real = np.cov(real_flat, rowvar=False)

                # 检查协方差矩阵是否有效
                if sigma_fake.shape == sigma_real.shape and sigma_fake.size > 0:
                    covmean = sqrtm(sigma_fake.dot(sigma_real))

                    # 处理数值精度问题
                    if np.iscomplexobj(covmean):
                        covmean = covmean.real

                    # 完整FID公式
                    fid = ssdiff + np.trace(sigma_fake + sigma_real - 2.0 * covmean)
                else:
                    print("⚠️ 协方差矩阵计算异常，使用简化FID")
                    fid = ssdiff

            except Exception as e:
                print(f"⚠️ FID协方差计算失败: {e}，使用简化版本")
                fid = ssdiff
        else:
            print("⚠️ 样本数不足，使用简化FID")
            fid = ssdiff

        # 确保FID是有效数值
        if not np.isfinite(fid) or fid < 0:
            print(f"⚠️ FID值异常: {fid}，设为默认值")
            fid = 999.0

        # SSIM和PSNR计算
        ssim, psnr = 0.0, 0.0

        if fake_np.shape[0] > 0 and real_np.shape[0] > 0:
            try:
                # 获取第一张图像进行计算
                fake_img = fake_np[0].squeeze()
                real_img = real_np[0].squeeze()

                # 确保图像维度正确
                if fake_img.ndim == 2 and real_img.ndim == 2:
                    img_height, img_width = fake_img.shape
                    min_size = min(img_height, img_width)

                    # SSIM计算（需要最小7x7尺寸）
                    if min_size >= 7:
                        ssim = structural_similarity(
                            fake_img, real_img,
                            data_range=2.0,
                            win_size=min(7, min_size),  # 动态调整窗口大小
                            channel_axis=None
                        )
                    else:
                        ssim = 0.0
                        print(f"⚠️ 图像尺寸 {min_size}x{min_size} 太小，跳过SSIM计算")

                    # PSNR计算（任何尺寸都可以）
                    psnr = peak_signal_noise_ratio(real_img, fake_img, data_range=2.0)

                else:
                    print(f"⚠️ 图像维度异常 - fake: {fake_img.shape}, real: {real_img.shape}")

            except Exception as e:
                print(f"⚠️ SSIM/PSNR计算失败: {e}")
                ssim, psnr = 0.0, 0.0

        # 确保所有返回值都是有效的Python float类型
        fid = float(fid) if np.isfinite(fid) else 999.0
        ssim = float(ssim) if np.isfinite(ssim) else 0.0
        psnr = float(psnr) if np.isfinite(psnr) else 0.0

        # 数值范围检查
        if fid > 10000:
            print(f"⚠️ FID值过大: {fid}，截断为10000")
            fid = 10000.0

        if ssim > 1.0:
            ssim = 1.0
        elif ssim < -1.0:
            ssim = -1.0

        if psnr > 100:
            print(f"⚠️ PSNR值过大: {psnr}，截断为100")
            psnr = 100.0
        elif psnr < 0:
            psnr = 0.0

        return fid, ssim, psnr

    except Exception as e:
        print(f"❌ 指标计算完全失败: {e}")
        import traceback
        traceback.print_exc()
        return 999.0, 0.0, 0.0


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


# def train_single_class(target_class, args):
#     """训练单个类别的渐进式GAN - 修复版本"""
#
#     print(f"\n{'=' * 70}")
#     print(f"开始训练类别 {target_class}")
#     print(f"{'=' * 70}")
#
#     # 选择损失函数
#     if args.loss_type == "lsgan":
#         print("使用LSGAN损失函数")
#     elif args.loss_type == "r1":
#         print("使用R1正则化损失函数")
#     elif args.loss_type == "hinge":
#         print("使用Hinge损失函数")
#     else:
#         args.loss_type = "lsgan"
#         print("默认使用LSGAN损失函数")
#
#     # 创建类别专用目录
#     class_dir = os.path.join(args.out_dir, f'class_{target_class}')
#     os.makedirs(class_dir, exist_ok=True)
#
#     # 创建子目录
#     images_dir = os.path.join(class_dir, 'generated_images')
#     checkpoints_dir = os.path.join(class_dir, 'checkpoints')
#     os.makedirs(images_dir, exist_ok=True)
#     os.makedirs(checkpoints_dir, exist_ok=True)
#
#     # 初始化数据管理器和指标跟踪器
#     data_manager = DataManager(args.dataset)
#     metrics_tracker = MetricsTracker(class_dir)
#
#     # 保存配置
#     config = vars(args).copy()
#     config['target_class'] = target_class
#     config['resolutions'] = [8, 12, 16, 20, 24, 28]
#     config['factors'] = [1, 1, 1 / 2, 1 / 2, 1 / 4, 1 / 4]
#     with open(os.path.join(class_dir, 'config.json'), 'w') as f:
#         json.dump(config, f, indent=2)
#
#     # 初始化模型
#     gen = Generator(
#         z_dim=args.z_dim,
#         n_classes=args.n_classes,
#         in_channels=args.in_channels,
#         img_channels=args.img_channels
#     ).to(args.device)
#
#     critic = Discriminator2(
#         in_channels=args.in_channels,
#         n_classes=args.n_classes,
#         img_channels=args.img_channels
#     ).to(args.device)
#
#     # 优化器
#     opt_gen = optim.Adam(gen.parameters(), lr=args.lr_gen, betas=(0.0, 0.9))
#     opt_critic = optim.Adam(critic.parameters(), lr=args.lr_critic, betas=(0.0, 0.9))
#
#     # 混合精度scaler
#     scaler_gen = torch.cuda.amp.GradScaler() if args.device == 'cuda' else None
#     scaler_critic = torch.cuda.amp.GradScaler() if args.device == 'cuda' else None
#
#     # 学习率调度器
#     scheduler_gen = torch.optim.lr_scheduler.ExponentialLR(opt_gen, gamma=0.995)
#     scheduler_critic = torch.optim.lr_scheduler.ExponentialLR(opt_critic, gamma=0.995)
#
#     # 渐进式训练配置
#     resolutions = [8, 12, 16, 20, 24, 28]
#     batch_sizes = [32, 28, 24, 20, 16, 12]
#
#     total_iterations = 0
#     best_fid = float('inf')
#
#     print(f"分辨率序列: {resolutions}")
#     print(f"批次大小: {batch_sizes}")
#
#     # 开始渐进式训练
#     for step in range(len(resolutions)):
#         img_size = resolutions[step]
#         batch_size = batch_sizes[step]
#
#         print(f"\n{'=' * 50}")
#         print(f"渐进式步骤 {step}: {img_size}x{img_size} 分辨率")
#         print(f"批次大小: {batch_size}")
#         print(f"{'=' * 50}")
#
#         # 根据分辨率调整学习率
#         if step > 0:
#             for param_group in opt_gen.param_groups:
#                 param_group['lr'] *= 0.8
#             for param_group in opt_critic.param_groups:
#                 param_group['lr'] *= 0.8
#
#             print(
#                 f"调整后学习率 - Gen: {opt_gen.param_groups[0]['lr']:.6f}, Critic: {opt_critic.param_groups[0]['lr']:.6f}")
#
#         # 获取当前分辨率的数据
#         try:
#             dataloader, dataset = data_manager.get_class_dataloader(
#                 img_size, target_class, batch_size, args.max_samples_per_class
#             )
#         except Exception as e:
#             print(f"数据加载失败: {e}")
#             continue
#
#         # 准备评估数据
#         eval_data = []
#         for batch_idx, (data, _) in enumerate(dataloader):
#             eval_data.append(data.cpu().numpy())
#             if len(eval_data) >= 10:
#                 break
#         eval_data = np.concatenate(eval_data, axis=0) if eval_data else None
#
#         # 固定噪声用于可视化
#         if args.noise_type == "normal":
#             fixed_z = torch.randn(batch_size, args.z_dim, 1, 1).to(args.device)
#         else:
#             fixed_z = torch.rand(batch_size, args.z_dim, 1, 1).to(args.device)
#
#         fixed_labels = torch.full((batch_size,), target_class, dtype=torch.long).to(args.device)
#
#         # 训练当前分辨率
#         step_iterations = 0
#
#         for epoch in range(args.epochs_per_step):
#             # 计算fade-in参数
#             alpha = min(1.0, (epoch + 1) / (args.epochs_per_step * 0.7))
#
#             print(f"\n轮次 [{epoch + 1}/{args.epochs_per_step}] - 透明度: {alpha:.3f}")
#
#             loop = tqdm(dataloader, desc=f"类别 {target_class}, 步骤 {step}")
#
#             for batch_idx, (real_images, _) in enumerate(loop):
#                 try:
#                     real_images = real_images.to(args.device)
#                     labels = torch.full((real_images.shape[0],), target_class, dtype=torch.long).to(args.device)
#                     cur_batch_size = real_images.shape[0]
#
#                     # ===== 训练判别器 =====
#                     d_loss_total = 0
#                     for critic_iter in range(args.n_critic):
#                         # 生成噪声
#                         if args.noise_type == "normal":
#                             z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
#                         else:
#                             z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)
#
#                         opt_critic.zero_grad()
#
#                         # 使用混合精度
#                         if scaler_critic is not None:
#                             with torch.cuda.amp.autocast():
#                                 # 生成假图像
#                                 fake_images = gen(z, labels, alpha, step)
#
#                                 # 获取判别器输出
#                                 real_validity = critic(real_images, labels, alpha, step)
#                                 fake_validity = critic(fake_images.detach(), labels, alpha, step)
#
#                                 # 验证输出不为None
#                                 if real_validity is None or fake_validity is None:
#                                     print("⚠️ 判别器输出为None，跳过当前batch")
#                                     continue
#
#                                 # 计算损失
#                                 if args.loss_type == "lsgan":
#                                     d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)
#                                 elif args.loss_type == "hinge":
#                                     d_loss = hinge_loss(real_validity, fake_validity, is_discriminator=True)
#                                 elif args.loss_type == "r1":
#                                     # R1正则化需要real_images的梯度
#                                     real_images_for_r1 = real_images.clone().detach().requires_grad_(True)
#                                     real_validity_r1 = critic(real_images_for_r1, labels, alpha, step)
#                                     d_loss = non_saturating_loss_with_r1(
#                                         real_validity_r1, fake_validity, real_images_for_r1,
#                                         is_discriminator=True, r1_lambda=args.r1_lambda
#                                     )
#                                 else:
#                                     # 默认LSGAN
#                                     d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)
#
#                             # 反向传播
#                             scaler_critic.scale(d_loss).backward()
#                             scaler_critic.unscale_(opt_critic)
#
#                             # 梯度裁剪
#                             torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
#
#                             scaler_critic.step(opt_critic)
#                             scaler_critic.update()
#                         else:
#                             # CPU训练
#                             fake_images = gen(z, labels, alpha, step)
#
#                             real_validity = critic(real_images, labels, alpha, step)
#                             fake_validity = critic(fake_images.detach(), labels, alpha, step)
#
#                             if real_validity is None or fake_validity is None:
#                                 print("⚠️ 判别器输出为None，跳过当前batch")
#                                 continue
#
#                             if args.loss_type == "lsgan":
#                                 d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)
#                             elif args.loss_type == "hinge":
#                                 d_loss = hinge_loss(real_validity, fake_validity, is_discriminator=True)
#                             elif args.loss_type == "r1":
#                                 real_images_for_r1 = real_images.clone().detach().requires_grad_(True)
#                                 real_validity_r1 = critic(real_images_for_r1, labels, alpha, step)
#                                 d_loss = non_saturating_loss_with_r1(
#                                     real_validity_r1, fake_validity, real_images_for_r1,
#                                     is_discriminator=True, r1_lambda=args.r1_lambda
#                                 )
#                             else:
#                                 d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)
#
#                             d_loss.backward()
#                             torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
#                             opt_critic.step()
#
#                         d_loss_total += d_loss.item()
#
#                     d_loss_avg = d_loss_total / args.n_critic
#
#                     # ===== 训练生成器 =====
#                     g_loss_total = 0
#                     for gen_iter in range(args.n_gen):
#                         # 生成噪声
#                         if args.noise_type == "normal":
#                             z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
#                         else:
#                             z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)
#
#                         opt_gen.zero_grad()
#
#                         if scaler_gen is not None:
#                             with torch.cuda.amp.autocast():
#                                 # 生成假图像
#                                 fake_images = gen(z, labels, alpha, step)
#                                 fake_validity = critic(fake_images, labels, alpha, step)
#
#                                 # 验证输出不为None
#                                 if fake_validity is None:
#                                     print("⚠️ 生成器训练时判别器输出为None，跳过当前batch")
#                                     continue
#
#                                 # 计算损失
#                                 if args.loss_type == "lsgan":
#                                     g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)
#                                 elif args.loss_type == "hinge":
#                                     g_loss = hinge_loss(None, fake_validity, is_discriminator=False)
#                                 elif args.loss_type == "r1":
#                                     g_loss = non_saturating_loss_with_r1(
#                                         None, fake_validity, None, is_discriminator=False
#                                     )
#                                 else:
#                                     g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)
#
#                             # 反向传播
#                             scaler_gen.scale(g_loss).backward()
#                             scaler_gen.unscale_(opt_gen)
#
#                             # 梯度裁剪
#                             torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
#
#                             scaler_gen.step(opt_gen)
#                             scaler_gen.update()
#                         else:
#                             # CPU训练
#                             fake_images = gen(z, labels, alpha, step)
#                             fake_validity = critic(fake_images, labels, alpha, step)
#
#                             if fake_validity is None:
#                                 print("⚠️ 生成器训练时判别器输出为None，跳过当前batch")
#                                 continue
#
#                             if args.loss_type == "lsgan":
#                                 g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)
#                             elif args.loss_type == "hinge":
#                                 g_loss = hinge_loss(None, fake_validity, is_discriminator=False)
#                             elif args.loss_type == "r1":
#                                 g_loss = non_saturating_loss_with_r1(
#                                     None, fake_validity, None, is_discriminator=False
#                                 )
#                             else:
#                                 g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)
#
#                             g_loss.backward()
#                             torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
#                             opt_gen.step()
#
#                         g_loss_total += g_loss.item()
#
#                     g_loss_avg = g_loss_total / args.n_gen
#
#                     # 检查损失异常
#                     if torch.isnan(torch.tensor(d_loss_avg)) or torch.isnan(torch.tensor(g_loss_avg)):
#                         print("💥 检测到NaN损失，跳过当前batch")
#                         continue
#
#                     if abs(d_loss_avg) > 1000 or abs(g_loss_avg) > 1000:
#                         print(f"💥 损失异常 - D: {d_loss_avg:.2f}, G: {g_loss_avg:.2f}")
#                         continue
#
#                     # 记录指标
#                     metrics_tracker.add_record(
#                         step=step,
#                         epoch=epoch,
#                         iteration=total_iterations,
#                         g_loss=g_loss_avg,
#                         d_loss=d_loss_avg,
#                         alpha=alpha
#                     )
#
#                     # 更新进度条
#                     loop.set_postfix({
#                         '判别器损失': f'{d_loss_avg:.4f}',
#                         '生成器损失': f'{g_loss_avg:.4f}',
#                         '损失类型': args.loss_type,
#                         '透明度': f'{alpha:.3f}'
#                     })
#
#                     total_iterations += 1
#                     step_iterations += 1
#
#                     # 定期评估和保存
#                     if total_iterations % args.sample_interval == 0:
#                         gen.eval()
#                         with torch.no_grad():
#                             try:
#                                 sample_images = gen(fixed_z, fixed_labels, alpha, step)
#
#                                 # 保存图像
#                                 iter_dir = os.path.join(images_dir, f'step_{step}_iter_{total_iterations}')
#                                 os.makedirs(iter_dir, exist_ok=True)
#
#                                 for i, img in enumerate(sample_images):
#                                     save_image(
#                                         denorm(img),
#                                         os.path.join(iter_dir, f'generated_image_{i:03d}.png'),
#                                         normalize=True
#                                     )
#
#                                 # 计算评估指标
#                                 if eval_data is not None:
#                                     fid, ssim, psnr = calculate_metrics(sample_images, eval_data)
#
#                                     # 保存最佳FID
#                                     if fid < best_fid:
#                                         best_fid = fid
#                                         print(f"🎉 新最佳FID: {best_fid:.3f}")
#
#                                     # 实时保存指标
#                                     metrics_tracker.add_record(
#                                         fid=fid,
#                                         ssim=ssim,
#                                         psnr=psnr,
#                                         iteration=total_iterations,
#                                         step=step,
#                                         epoch=epoch
#                                     )
#
#                                     # 实时绘制FID曲线
#                                     if len(metrics_tracker.metrics['fid']) > 1:
#                                         metrics_tracker.plot_fid_realtime()
#
#                                     print(f"📊 评估指标 - FID: {fid:.3f}, SSIM: {ssim:.4f}, PSNR: {psnr:.2f}")
#
#                             except Exception as e:
#                                 print(f"评估过程出错: {e}")
#
#                         gen.train()
#
#                     # 保存检查点
#                     if total_iterations % args.checkpoint_interval == 0:
#                         try:
#                             save_model_checkpoint(
#                                 gen, opt_gen, epoch, step,
#                                 os.path.join(checkpoints_dir, f'generator_step_{step}_iter_{total_iterations}.pth')
#                             )
#                             save_model_checkpoint(
#                                 critic, opt_critic, epoch, step,
#                                 os.path.join(checkpoints_dir, f'discriminator_step_{step}_iter_{total_iterations}.pth')
#                             )
#                         except Exception as e:
#                             print(f"保存检查点失败: {e}")
#
#                     # 达到最大迭代次数
#                     if step_iterations >= args.max_iterations_per_step:
#                         break
#
#                 except Exception as e:
#                     print(f"训练batch出错: {e}")
#                     continue
#
#             if step_iterations >= args.max_iterations_per_step:
#                 break
#
#             # 学习率调度
#             if epoch % 5 == 0:
#                 scheduler_gen.step()
#                 scheduler_critic.step()
#
#         print(f"✅ 类别 {target_class} 的步骤 {step} 训练完成")
#         print(f"   当前最佳FID: {best_fid:.3f}")
#
#     # 保存最终结果
#     print(f"\n{'=' * 50}")
#     print(f"正在保存类别 {target_class} 的最终结果...")
#     print(f"{'=' * 50}")
#
#     try:
#         # 保存CSV格式的指标
#         metrics_tracker.save_to_csv(f'class_{target_class}_metrics.csv')
#
#         # 绘制并保存训练曲线
#         metrics_tracker.plot_training_curves(f'class_{target_class}_training_curves.png')
#
#         # 保存训练总结
#         summary_data = {
#             'target_class': target_class,
#             'loss_type': args.loss_type,
#             'best_fid': best_fid,
#             'total_iterations': total_iterations,
#             'resolutions': resolutions,
#             'final_metrics': {
#                 'g_loss': metrics_tracker.metrics['g_loss'][-1] if metrics_tracker.metrics['g_loss'] else None,
#                 'd_loss': metrics_tracker.metrics['d_loss'][-1] if metrics_tracker.metrics['d_loss'] else None,
#                 'best_fid': best_fid,
#                 'final_fid': metrics_tracker.metrics['fid'][-1] if metrics_tracker.metrics['fid'] else None,
#             }
#         }
#
#         with open(os.path.join(class_dir, f'class_{target_class}_summary.json'), 'w') as f:
#             json.dump(summary_data, f, indent=2)
#
#         # 保存最终模型
#         save_model_checkpoint(
#             gen, opt_gen, args.epochs_per_step - 1, len(resolutions) - 1,
#             os.path.join(checkpoints_dir, f'final_generator_class_{target_class}.pth')
#         )
#         save_model_checkpoint(
#             critic, opt_critic, args.epochs_per_step - 1, len(resolutions) - 1,
#             os.path.join(checkpoints_dir, f'final_discriminator_class_{target_class}.pth')
#         )
#
#         print(f"✅ 类别 {target_class} 训练成功完成!")
#         print(f"📁 结果保存在: {class_dir}")
#         print(f"🏆 最佳FID分数: {best_fid:.3f}")
#         print(f"📊 总迭代次数: {total_iterations}")
#
#     except Exception as e:
#         print(f"保存结果时出错: {e}")
#
#     return True

def train_single_class(target_class, args):
    """训练单个类别的渐进式GAN - 增强FID保存版本"""

    print(f"\n{'=' * 70}")
    print(f"开始训练类别 {target_class}")
    print(f"{'=' * 70}")

    # 选择损失函数
    if args.loss_type == "lsgan":
        print("使用LSGAN损失函数")
    elif args.loss_type == "r1":
        print("使用R1正则化损失函数")
    elif args.loss_type == "hinge":
        print("使用Hinge损失函数")
    else:
        args.loss_type = "lsgan"
        print("默认使用LSGAN损失函数")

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
    config['resolutions'] = [8, 12, 16, 20, 24, 28]
    config['factors'] = [1, 1, 1 / 2, 1 / 2, 1 / 4, 1 / 4]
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

    # 混合精度scaler
    scaler_gen = torch.cuda.amp.GradScaler() if args.device == 'cuda' else None
    scaler_critic = torch.cuda.amp.GradScaler() if args.device == 'cuda' else None

    # 学习率调度器
    scheduler_gen = torch.optim.lr_scheduler.ExponentialLR(opt_gen, gamma=0.995)
    scheduler_critic = torch.optim.lr_scheduler.ExponentialLR(opt_critic, gamma=0.995)

    # 渐进式训练配置
    resolutions = [8, 12, 16, 20, 24, 28]
    batch_sizes = [32, 28, 24, 20, 16, 12]

    total_iterations = 0
    best_fid = float('inf')
    fid_evaluation_count = 0  # 添加FID评估计数器

    print(f"分辨率序列: {resolutions}")
    print(f"批次大小: {batch_sizes}")
    print(f"FID评估间隔: {args.sample_interval}")

    # 开始渐进式训练
    for step in range(len(resolutions)):
        img_size = resolutions[step]
        batch_size = batch_sizes[step]

        print(f"\n{'=' * 50}")
        print(f"渐进式步骤 {step}: {img_size}x{img_size} 分辨率")
        print(f"批次大小: {batch_size}")
        print(f"{'=' * 50}")

        # 根据分辨率调整学习率
        if step > 0:
            for param_group in opt_gen.param_groups:
                param_group['lr'] *= 0.8
            for param_group in opt_critic.param_groups:
                param_group['lr'] *= 0.8


            print(
                f"调整后学习率 - Gen: {opt_gen.param_groups[0]['lr']:.6f}, Critic: {opt_critic.param_groups[0]['lr']:.6f}")

        # 获取当前分辨率的数据
        try:
            dataloader, dataset = data_manager.get_class_dataloader(
                img_size, target_class, batch_size, args.max_samples_per_class
            )
            print(f"✅ 数据加载成功，数据集大小: {len(dataset)}")
        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            continue

        # 准备评估数据 - 增强版本
        eval_data = []
        eval_data_count = 0

        print("🔄 准备评估数据...")
        for batch_idx, (data, _) in enumerate(dataloader):
            eval_data.append(data.cpu().numpy())
            eval_data_count += data.shape[0]
            if len(eval_data) >= 15:  # 增加评估数据量
                break

        if eval_data:
            eval_data = np.concatenate(eval_data, axis=0)
            print(f"✅ 评估数据准备完成，样本数: {eval_data.shape[0]}")
        else:
            print("❌ 评估数据为空，将跳过FID计算")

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
            alpha = min(1.0, (epoch + 1) / (args.epochs_per_step * 0.7))

            print(f"\n轮次 [{epoch + 1}/{args.epochs_per_step}] - 透明度: {alpha:.3f}")

            loop = tqdm(dataloader, desc=f"类别 {target_class}, 步骤 {step}")

            for batch_idx, (real_images, _) in enumerate(loop):
                try:
                    real_images = real_images.to(args.device)
                    labels = torch.full((real_images.shape[0],), target_class, dtype=torch.long).to(args.device)
                    cur_batch_size = real_images.shape[0]

                    # ===== 训练判别器 =====
                    d_loss_total = 0
                    for critic_iter in range(args.n_critic):
                        # 生成噪声
                        if args.noise_type == "normal":
                            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
                        else:
                            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

                        opt_critic.zero_grad()

                        # 使用混合精度
                        if scaler_critic is not None:
                            with torch.cuda.amp.autocast():
                                # 生成假图像
                                fake_images = gen(z, labels, alpha, step)

                                # 获取判别器输出
                                real_validity = critic(real_images, labels, alpha, step)
                                fake_validity = critic(fake_images.detach(), labels, alpha, step)

                                # 验证输出不为None
                                if real_validity is None or fake_validity is None:
                                    print("⚠️ 判别器输出为None，跳过当前batch")
                                    continue

                                # 计算损失
                                if args.loss_type == "lsgan":
                                    d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)
                                elif args.loss_type == "hinge":
                                    d_loss = hinge_loss(real_validity, fake_validity, is_discriminator=True)
                                elif args.loss_type == "r1":
                                    # R1正则化需要real_images的梯度
                                    real_images_for_r1 = real_images.clone().detach().requires_grad_(True)
                                    real_validity_r1 = critic(real_images_for_r1, labels, alpha, step)
                                    d_loss = non_saturating_loss_with_r1(
                                        real_validity_r1, fake_validity, real_images_for_r1,
                                        is_discriminator=True, r1_lambda=args.r1_lambda
                                    )
                                else:
                                    # 默认LSGAN
                                    d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)

                            # 反向传播
                            scaler_critic.scale(d_loss).backward()
                            scaler_critic.unscale_(opt_critic)

                            # 梯度裁剪
                            torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)

                            scaler_critic.step(opt_critic)
                            scaler_critic.update()
                        else:
                            # CPU训练
                            fake_images = gen(z, labels, alpha, step)

                            real_validity = critic(real_images, labels, alpha, step)
                            fake_validity = critic(fake_images.detach(), labels, alpha, step)

                            if real_validity is None or fake_validity is None:
                                print("⚠️ 判别器输出为None，跳过当前batch")
                                continue

                            if args.loss_type == "lsgan":
                                d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)
                            elif args.loss_type == "hinge":
                                d_loss = hinge_loss(real_validity, fake_validity, is_discriminator=True)
                            elif args.loss_type == "r1":
                                real_images_for_r1 = real_images.clone().detach().requires_grad_(True)
                                real_validity_r1 = critic(real_images_for_r1, labels, alpha, step)
                                d_loss = non_saturating_loss_with_r1(
                                    real_validity_r1, fake_validity, real_images_for_r1,
                                    is_discriminator=True, r1_lambda=args.r1_lambda
                                )
                            else:
                                d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)

                            d_loss.backward()
                            torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
                            opt_critic.step()

                        d_loss_total += d_loss.item()

                    d_loss_avg = d_loss_total / args.n_critic

                    # ===== 训练生成器 =====
                    g_loss_total = 0
                    for gen_iter in range(args.n_gen):
                        # 生成噪声
                        if args.noise_type == "normal":
                            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
                        else:
                            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

                        opt_gen.zero_grad()

                        if scaler_gen is not None:
                            with torch.cuda.amp.autocast():
                                # 生成假图像
                                fake_images = gen(z, labels, alpha, step)
                                fake_validity = critic(fake_images, labels, alpha, step)

                                # 验证输出不为None
                                if fake_validity is None:
                                    print("⚠️ 生成器训练时判别器输出为None，跳过当前batch")
                                    continue

                                # 计算损失
                                if args.loss_type == "lsgan":
                                    g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)
                                elif args.loss_type == "hinge":
                                    g_loss = hinge_loss(None, fake_validity, is_discriminator=False)
                                elif args.loss_type == "r1":
                                    g_loss = non_saturating_loss_with_r1(
                                        None, fake_validity, None, is_discriminator=False
                                    )
                                else:
                                    g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)

                            # 反向传播
                            scaler_gen.scale(g_loss).backward()
                            scaler_gen.unscale_(opt_gen)

                            # 梯度裁剪
                            torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)

                            scaler_gen.step(opt_gen)
                            scaler_gen.update()
                        else:
                            # CPU训练
                            fake_images = gen(z, labels, alpha, step)
                            fake_validity = critic(fake_images, labels, alpha, step)

                            if fake_validity is None:
                                print("⚠️ 生成器训练时判别器输出为None，跳过当前batch")
                                continue

                            if args.loss_type == "lsgan":
                                g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)
                            elif args.loss_type == "hinge":
                                g_loss = hinge_loss(None, fake_validity, is_discriminator=False)
                            elif args.loss_type == "r1":
                                g_loss = non_saturating_loss_with_r1(
                                    None, fake_validity, None, is_discriminator=False
                                )
                            else:
                                g_loss = lsgan_loss(None, fake_validity, is_discriminator=False)

                            g_loss.backward()
                            torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
                            opt_gen.step()

                        g_loss_total += g_loss.item()

                    g_loss_avg = g_loss_total / args.n_gen

                    # 检查损失异常
                    if torch.isnan(torch.tensor(d_loss_avg)) or torch.isnan(torch.tensor(g_loss_avg)):
                        print("💥 检测到NaN损失，跳过当前batch")
                        continue

                    if abs(d_loss_avg) > 1000 or abs(g_loss_avg) > 1000:
                        print(f"💥 损失异常 - D: {d_loss_avg:.2f}, G: {g_loss_avg:.2f}")
                        continue

                    # 记录指标
                    metrics_tracker.add_record(
                        step=step,
                        epoch=epoch,
                        iteration=total_iterations,
                        g_loss=g_loss_avg,
                        d_loss=d_loss_avg,
                        alpha=alpha
                    )

                    # 更新进度条
                    loop.set_postfix({
                        '判别器损失': f'{d_loss_avg:.4f}',
                        '生成器损失': f'{g_loss_avg:.4f}',
                        '损失类型': args.loss_type,
                        '透明度': f'{alpha:.3f}',
                        'FID评估': f'{fid_evaluation_count}'
                    })

                    total_iterations += 1
                    step_iterations += 1

                    # 定期评估和保存 - 增强版本
                    if total_iterations % args.sample_interval == 0:
                        # print(f"\n📊 开始第 {fid_evaluation_count + 1} 次评估 (迭代 {total_iterations})...")

                        gen.eval()
                        with torch.no_grad():
                            try:
                                # print("🔄 生成样本图像...")
                                sample_images = gen(fixed_z, fixed_labels, alpha, step)
                                print(f"✅ 生成完成，样本形状: {sample_images.shape}")

                                # 保存图像
                                iter_dir = os.path.join(images_dir, f'step_{step}_iter_{total_iterations}')
                                os.makedirs(iter_dir, exist_ok=True)

                                for i, img in enumerate(sample_images):
                                    save_image(
                                        denorm(img),
                                        os.path.join(iter_dir, f'generated_image_{i:03d}.png'),
                                        normalize=True
                                    )

                                # 计算评估指标
                                if eval_data is not None:
                                    # print("🧮 计算评估指标...")
                                    fid, ssim, psnr = calculate_metrics(sample_images, eval_data)
                                    fid_evaluation_count += 1

                                    # 保存最佳FID
                                    if fid < best_fid:
                                        best_fid = fid
                                        print(f"🎉 新最佳FID: {best_fid:.3f}! (第 {fid_evaluation_count} 次评估)")

                                    # 实时保存指标
                                    # print("💾 保存评估指标...")
                                    metrics_tracker.add_record(
                                        fid=fid,
                                        ssim=ssim,
                                        psnr=psnr,
                                        iteration=total_iterations,
                                        step=step,
                                        epoch=epoch
                                    )

                                    # 实时绘制FID曲线
                                    if len(metrics_tracker.metrics['fid']) > 1:
                                        # print("📈 更新FID曲线...")
                                        metrics_tracker.plot_fid_realtime()

                                    print(f"📊 评估指标 - FID: {fid:.3f}, SSIM: {ssim:.4f}, PSNR: {psnr:.2f}")
                                    print(f"📈 当前最佳FID: {best_fid:.3f}")
                                    # print(f"📊 总评估次数: {fid_evaluation_count}")
                                else:
                                    print("⚠️ 评估数据为空，跳过FID计算")

                            except Exception as e:
                                print(f"❌ 评估过程出错: {e}")
                                import traceback
                                traceback.print_exc()

                        gen.train()
                        # print("✅ 评估完成，继续训练...")

                    # 保存检查点
                    if total_iterations % args.checkpoint_interval == 0:
                        try:
                            print(f"💾 保存检查点 (迭代 {total_iterations})...")
                            save_model_checkpoint(
                                gen, opt_gen, epoch, step,
                                os.path.join(checkpoints_dir, f'generator_step_{step}_iter_{total_iterations}.pth')
                            )
                            save_model_checkpoint(
                                critic, opt_critic, epoch, step,
                                os.path.join(checkpoints_dir, f'discriminator_step_{step}_iter_{total_iterations}.pth')
                            )
                        except Exception as e:
                            print(f"❌ 保存检查点失败: {e}")

                    # 达到最大迭代次数
                    if step_iterations >= args.max_iterations_per_step:
                        break

                except Exception as e:
                    print(f"❌ 训练batch出错: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            if step_iterations >= args.max_iterations_per_step:
                break

            # 学习率调度
            if epoch % 5 == 0:
                scheduler_gen.step()
                scheduler_critic.step()

        print(f"✅ 类别 {target_class} 的步骤 {step} 训练完成")
        print(f"   当前最佳FID: {best_fid:.3f}")
        print(f"   总FID评估次数: {fid_evaluation_count}")

    # 保存最终结果
    print(f"\n{'=' * 50}")
    print(f"正在保存类别 {target_class} 的最终结果...")
    print(f"{'=' * 50}")

    try:
        # 保存CSV格式的指标
        metrics_tracker.save_to_csv(f'class_{target_class}_metrics.csv')

        # 绘制并保存训练曲线
        metrics_tracker.plot_training_curves(f'class_{target_class}_training_curves.png')

        # 保存训练总结
        summary_data = {
            'target_class': target_class,
            'loss_type': args.loss_type,
            'best_fid': best_fid,
            'total_iterations': total_iterations,
            'fid_evaluation_count': fid_evaluation_count,
            'resolutions': resolutions,
            'final_metrics': {
                'g_loss': metrics_tracker.metrics['g_loss'][-1] if metrics_tracker.metrics['g_loss'] else None,
                'd_loss': metrics_tracker.metrics['d_loss'][-1] if metrics_tracker.metrics['d_loss'] else None,
                'best_fid': best_fid,
                'final_fid': metrics_tracker.metrics['fid'][-1] if metrics_tracker.metrics['fid'] else None,
            }
        }

        with open(os.path.join(class_dir, f'class_{target_class}_summary.json'), 'w') as f:
            json.dump(summary_data, f, indent=2)

        # 保存最终模型
        save_model_checkpoint(
            gen, opt_gen, args.epochs_per_step - 1, len(resolutions) - 1,
            os.path.join(checkpoints_dir, f'final_generator_class_{target_class}.pth')
        )
        save_model_checkpoint(
            critic, opt_critic, args.epochs_per_step - 1, len(resolutions) - 1,
            os.path.join(checkpoints_dir, f'final_discriminator_class_{target_class}.pth')
        )

        print(f"✅ 类别 {target_class} 训练成功完成!")
        print(f"📁 结果保存在: {class_dir}")
        print(f"🏆 最佳FID分数: {best_fid:.3f}")
        print(f"📊 总迭代次数: {total_iterations}")
        print(f"📊 总FID评估次数: {fid_evaluation_count}")

    except Exception as e:
        print(f"❌ 保存结果时出错: {e}")
        import traceback
        traceback.print_exc()

    return True


def lsgan_loss(real_validity, fake_validity, is_discriminator=True):
    """LSGAN损失函数"""
    if is_discriminator:
        if real_validity is None or fake_validity is None:
            raise ValueError("Discriminator training requires both real_validity and fake_validity")
        real_loss = torch.mean((real_validity - 1) ** 2)
        fake_loss = torch.mean(fake_validity ** 2)
        return (real_loss + fake_loss) / 2
    else:
        if fake_validity is None:
            raise ValueError("Generator training requires fake_validity")
        return torch.mean((fake_validity - 1) ** 2) / 2


def hinge_loss(real_validity, fake_validity, is_discriminator=True):
    """Hinge损失函数"""
    if is_discriminator:
        if real_validity is None or fake_validity is None:
            raise ValueError("Discriminator training requires both real_validity and fake_validity")
        real_loss = F.relu(1.0 - real_validity).mean()
        fake_loss = F.relu(1.0 + fake_validity).mean()
        return real_loss + fake_loss
    else:
        if fake_validity is None:
            raise ValueError("Generator training requires fake_validity")
        return -fake_validity.mean()


def non_saturating_loss_with_r1(real_validity, fake_validity, real_images, is_discriminator=True, r1_lambda=10.0):
    """非饱和损失 + R1正则化"""
    if is_discriminator:
        if real_validity is None or fake_validity is None:
            raise ValueError("Discriminator training requires both real_validity and fake_validity")

        real_loss = F.softplus(-real_validity).mean()
        fake_loss = F.softplus(fake_validity).mean()
        d_loss = real_loss + fake_loss

        # R1正则化
        if real_images is not None and real_images.requires_grad:
            try:
                grad_real = torch.autograd.grad(
                    outputs=real_validity.sum(),
                    inputs=real_images,
                    create_graph=True,
                    only_inputs=True
                )[0]

                grad_penalty = grad_real.view(grad_real.shape[0], -1).norm(2, dim=1) ** 2
                r1_penalty = grad_penalty.mean()
                d_loss += r1_lambda * r1_penalty
            except Exception as e:
                print(f"R1正则化计算失败: {e}")

        return d_loss
    else:
        if fake_validity is None:
            raise ValueError("Generator training requires fake_validity")
        return F.softplus(-fake_validity).mean()


def main():
    parser = argparse.ArgumentParser(description='多损失函数渐进式GAN')

    # 数据集参数
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'fmnist'])
    parser.add_argument('--max_samples_per_class', type=int, default=500)

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs_per_step', type=int, default=30)
    parser.add_argument('--max_iterations_per_step', type=int, default=1500)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    # 模型参数
    parser.add_argument('--z_dim', type=int, default=16)
    parser.add_argument('--n_classes', type=int, default=10)
    parser.add_argument('--in_channels', type=int, default=16)
    parser.add_argument('--img_channels', type=int, default=1)

    # 优化参数
    parser.add_argument('--lr_gen', type=float, default=2e-4)
    parser.add_argument('--lr_critic', type=float, default=2e-4)
    parser.add_argument('--n_critic', type=int, default=1)
    parser.add_argument('--n_gen', type=int, default=1)

    # 损失函数参数
    parser.add_argument('--loss_type', type=str, default='lsgan',
                        choices=['lsgan', 'r1', 'hinge'],
                        help='损失函数类型')
    parser.add_argument('--r1_lambda', type=float, default=10.0,
                        help='R1正则化系数')

    parser.add_argument('--noise_type', type=str, default='normal', choices=['normal', 'uniform'])

    # 输出和保存参数
    parser.add_argument('--out_dir', type=str, default='./quantum_progressive_results')
    parser.add_argument('--sample_interval', type=int, default=20)
    parser.add_argument('--checkpoint_interval', type=int, default=200)

    # 训练类别选择
    parser.add_argument('--train_classes', type=int, nargs='+', default=[5])

    args = parser.parse_args()

    # 创建输出目录
    timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
    args.out_dir = os.path.join(args.out_dir, f'{args.dataset}_{timestamp}')
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"渐进式GAN 单类别训练 (修复版)")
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

