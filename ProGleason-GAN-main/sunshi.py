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

def lsgan_loss(real_validity, fake_validity, is_discriminator=True):
    """LSGAN损失函数 - 更稳定"""
    if is_discriminator:
        # 判别器：真实样本标签为1，生成样本标签为0
        real_loss = torch.mean((real_validity - 1) ** 2)
        fake_loss = torch.mean(fake_validity ** 2)
        return (real_loss + fake_loss) / 2
    else:
        # 生成器：希望生成样本被判别为1
        return torch.mean((fake_validity - 1) ** 2) / 2


# 训练循环中的使用
def train_with_lsgan(gen, critic, real_images, labels, alpha, step, opt_gen, opt_critic, args):
    cur_batch_size = real_images.shape[0]

    # 训练判别器
    for _ in range(args.n_critic):
        if args.noise_type == "normal":
            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
        else:
            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

        with torch.cuda.amp.autocast():
            fake_images = gen(z, labels, alpha, step)
            real_validity = critic(real_images, labels, alpha, step)
            fake_validity = critic(fake_images.detach(), labels, alpha, step)

            d_loss = lsgan_loss(real_validity, fake_validity, is_discriminator=True)

        opt_critic.zero_grad()
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
        opt_critic.step()

    # 训练生成器
    for _ in range(args.n_gen):
        if args.noise_type == "normal":
            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
        else:
            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

        with torch.cuda.amp.autocast():
            fake_images = gen(z, labels, alpha, step)
            fake_validity = critic(fake_images, labels, alpha, step)

            g_loss = lsgan_loss(fake_validity, None, is_discriminator=False)

        opt_gen.zero_grad()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
        opt_gen.step()

    return g_loss.item(), d_loss.item()


def non_saturating_loss_with_r1(real_validity, fake_validity, real_images, is_discriminator=True, r1_lambda=10.0):
    """非饱和损失 + R1正则化"""
    if is_discriminator:
        # 判别器损失
        real_loss = F.softplus(-real_validity).mean()
        fake_loss = F.softplus(fake_validity).mean()
        d_loss = real_loss + fake_loss

        # R1正则化
        if real_images.requires_grad:
            r1_penalty = r1_regularization(real_validity, real_images)
            d_loss += r1_lambda * r1_penalty

        return d_loss
    else:
        # 生成器损失
        return F.softplus(-fake_validity).mean()


def r1_regularization(real_validity, real_images):
    """R1正则化"""
    grad_real = torch.autograd.grad(
        outputs=real_validity.sum(),
        inputs=real_images,
        create_graph=True,
        only_inputs=True
    )[0]

    grad_penalty = grad_real.view(grad_real.shape[0], -1).norm(2, dim=1) ** 2
    return grad_penalty.mean()


# 使用示例
def train_with_r1(gen, critic, real_images, labels, alpha, step, opt_gen, opt_critic, args):
    cur_batch_size = real_images.shape[0]

    # 训练判别器
    for _ in range(args.n_critic):
        if args.noise_type == "normal":
            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
        else:
            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

        # 确保real_images需要梯度（用于R1正则化）
        real_images.requires_grad_(True)

        with torch.cuda.amp.autocast():
            fake_images = gen(z, labels, alpha, step)
            real_validity = critic(real_images, labels, alpha, step)
            fake_validity = critic(fake_images.detach(), labels, alpha, step)

            d_loss = non_saturating_loss_with_r1(
                real_validity, fake_validity, real_images,
                is_discriminator=True, r1_lambda=args.r1_lambda
            )

        opt_critic.zero_grad()
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
        opt_critic.step()

        real_images.requires_grad_(False)  # 重置

    # 训练生成器
    for _ in range(args.n_gen):
        if args.noise_type == "normal":
            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
        else:
            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

        with torch.cuda.amp.autocast():
            fake_images = gen(z, labels, alpha, step)
            fake_validity = critic(fake_images, labels, alpha, step)

            g_loss = non_saturating_loss_with_r1(
                None, fake_validity, None, is_discriminator=False
            )

        opt_gen.zero_grad()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
        opt_gen.step()

    return g_loss.item(), d_loss.item()


def hinge_loss(real_validity, fake_validity, is_discriminator=True):
    """Hinge损失函数"""
    if is_discriminator:
        # 判别器：max(0, 1-real) + max(0, 1+fake)
        real_loss = F.relu(1.0 - real_validity).mean()
        fake_loss = F.relu(1.0 + fake_validity).mean()
        return real_loss + fake_loss
    else:
        # 生成器：-fake_validity
        return -fake_validity.mean()


# 使用示例
def train_with_hinge(gen, critic, real_images, labels, alpha, step, opt_gen, opt_critic, args):
    cur_batch_size = real_images.shape[0]

    # 训练判别器
    for _ in range(args.n_critic):
        if args.noise_type == "normal":
            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
        else:
            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

        with torch.cuda.amp.autocast():
            fake_images = gen(z, labels, alpha, step)
            real_validity = critic(real_images, labels, alpha, step)
            fake_validity = critic(fake_images.detach(), labels, alpha, step)

            d_loss = hinge_loss(real_validity, fake_validity, is_discriminator=True)

        opt_critic.zero_grad()
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
        opt_critic.step()

    # 训练生成器
    for _ in range(args.n_gen):
        if args.noise_type == "normal":
            z = torch.randn(cur_batch_size, args.z_dim, 1, 1).to(args.device)
        else:
            z = torch.rand(cur_batch_size, args.z_dim, 1, 1).to(args.device)

        with torch.cuda.amp.autocast():
            fake_images = gen(z, labels, alpha, step)
            fake_validity = critic(fake_images, labels, alpha, step)

            g_loss = hinge_loss(None, fake_validity, is_discriminator=False)

        opt_gen.zero_grad()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
        opt_gen.step()

    return g_loss.item(), d_loss.item()


























