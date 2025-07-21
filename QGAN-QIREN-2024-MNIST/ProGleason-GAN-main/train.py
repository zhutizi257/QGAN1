"""
渐进式生成对抗网络训练脚本（ProGAN）
使用WGAN-GP损失函数和ACGAN条件控制
核心特性：
1. 渐进式分辨率增长（4x4 → 1024x1024）
2. 带梯度惩罚的Wasserstein损失（WGAN-GP）
3. 类别条件生成（ACGAN）
4. 混合精度训练（FP16）
"""
import sys

import torch
import torch.optim as optim
from utils import (
    gradient_penalty_ACGAN,  # 带类别条件的梯度惩罚计算
    save_checkpoint,  # 模型保存
    load_checkpoint,  # 模型加载
    modify_loader,  # 动态调整数据加载器分辨率
    get_loader)  # 初始化数据加载器
from models import Discriminator, Generator  # 生成器和判别器模型
from math import log2  # 分辨率步长计算
from tqdm import tqdm  # 训练进度条
import config as config  # 配置文件（超参数/路径等）
from torch.autograd import Variable  # 自动微分变量
import os  # 文件路径操作

# 启用cuDNN加速
torch.backends.cudnn.benchmarks = True


def train_fn(
        critic,  # 判别器模型
        gen,  # 生成器模型
        loader,  # 数据加载器
        dataset,  # 数据集对象
        step,  # 当前分辨率阶段（log2(分辨率/4)）
        alpha,  # 渐进融合系数（0→1）
        opt_critic,  # 判别器优化器
        opt_gen,  # 生成器优化器
        scaler_gen,  # 生成器混合精度缩放器
        scaler_critic  # 判别器混合精度缩放器
):
    """
    单epoch训练函数
    实现流程：
    1. 训练判别器（WGAN-GP损失 + 梯度惩罚）
    2. 训练生成器（对抗损失）
    3. 更新渐进融合系数alpha
    """
    loop = tqdm(loader, leave=True)

    # 自动检测设备类型
    cuda = torch.cuda.is_available()
    FloatTensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    LongTensor = torch.cuda.LongTensor if cuda else torch.LongTensor

    for batch_idx, (real, labels) in enumerate(loop):
        real = real.to(config.DEVICE)
        cur_batch_size = real.shape[0]

        # 转换标签格式
        labels = Variable(labels.type(LongTensor))

        # 生成随机噪声（潜在空间向量）
        noise = torch.randn(cur_batch_size, config.Z_DIM, 1, 1).to(config.DEVICE)

        # --- 判别器训练阶段 ---
        with torch.cuda.amp.autocast():  # 混合精度上下文
            print('noise', noise.shape)
            # 生成假图像
            fake = gen(noise, labels, alpha, step) # [64, 1, 4, 4]
            print('fake', fake.shape)

            # 判别器对真实和生成图像的评分
            print('1111111111')
            critic_real = critic(real, labels, alpha, step)
            print('2222222222')
            critic_fake = critic(fake.detach(), labels, alpha, step)  # 阻断生成器梯度

            # 计算梯度惩罚（WGAN-GP核心）
            gp = gradient_penalty_ACGAN(
                critic, real, fake, alpha, step, labels, device=config.DEVICE)

            # 完整判别器损失 = WGAN损失 + 梯度惩罚 + 正则项
            loss_critic = (
                    -(torch.mean(critic_real) - torch.mean(critic_fake))  # 原始Wasserstein距离
                    + config.LAMBDA_GP * gp  # 梯度惩罚项（默认λ=10）
                    + (0.001 * torch.mean(critic_real ** 2))  # 判别器输出正则化
            )

        # 判别器参数更新（混合精度版）
        opt_critic.zero_grad()
        scaler_critic.scale(loss_critic).backward()
        scaler_critic.step(opt_critic)
        scaler_critic.update()

        # --- 生成器训练阶段 ---
        with torch.cuda.amp.autocast():
            # 重新评估生成图像（此时需要生成器梯度）
            print('33333333333')
            gen_fake = critic(fake, labels, alpha, step)
            # 生成器目标：最大化判别器对生成图像的评分
            loss_gen = -torch.mean(gen_fake)

        # 生成器参数更新
        opt_gen.zero_grad()
        scaler_gen.scale(loss_gen).backward()
        scaler_gen.step(opt_gen)
        scaler_gen.update()

        # 更新渐进融合系数alpha（线性增长）
        alpha += cur_batch_size / (
                (config.PROGRESSIVE_EPOCHS[step] * 0.5) * len(dataset)
        )
        alpha = min(alpha, 1)  # 上限截断

        # 更新进度条显示
        loop.set_description(
            f"[判别器损失: {loss_critic.item():.4f}, 生成器损失: {loss_gen.item():.4f}]")
        loop.update(1)
        break

    return alpha


def main():
    """渐进式训练主流程"""

    # 初始化模型
    gen = Generator(
        config.Z_DIM,
        n_classes=10,  # 类别数
        in_channels=config.IN_CHANNELS,  # 初始通道数
        img_channels=config.CHANNELS_IMG  # 输出图像通道（RGB=3）
    ).to(config.DEVICE)

    critic = Discriminator(
        config.IN_CHANNELS,
        n_classes=10,
        img_channels=config.CHANNELS_IMG
    ).to(config.DEVICE)

    # 配置优化器（使用论文推荐的beta参数）
    opt_gen = optim.Adam(
        gen.parameters(),
        lr=config.LEARNING_RATE_GENERATOR,
        betas=(0.0, 0.99)  # 动量参数调整
    )
    opt_critic = optim.Adam(
        critic.parameters(),
        lr=config.LEARNING_RATE_DISCRIMINATOR,
        betas=(0.0, 0.99)
    )

    # 混合精度训练缩放器
    scaler_critic = torch.cuda.amp.GradScaler()
    scaler_gen = torch.cuda.amp.GradScaler()

    # 加载已有模型（断点续训）
    if config.LOAD_MODEL:
        load_checkpoint(
            config.CHECKPOINT_GEN, gen, opt_gen, config.LEARNING_RATE_GENERATOR)
        load_checkpoint(
            config.CHECKPOINT_CRITIC, critic, opt_critic, config.LEARNING_RATE_DISCRIMINATOR)

    # 设置为训练模式
    gen.train()
    critic.train()

    # 数据加载标志
    dataset_loaded = 0

    # 计算起始训练阶段（基于初始分辨率）
    # 公式：step = log2(初始分辨率/4)
    # 示例：4x4→0, 8x8→1, 16x16→2...
    step = int(log2(config.START_TRAIN_AT_IMG_SIZE / 4))

    # print(step)
    # sys.exit()

    # 渐进训练循环（遍历所有分辨率阶段）
    for num_epochs in config.PROGRESSIVE_EPOCHS[step:]:
        # if step == 2:
        #     sys.exit()


        # 初始化融合系数（极小值开始）
        alpha = 1e-5

        # 准备数据加载器
        if dataset_loaded == 0:
            # 首次加载（创建新加载器）
            loader, dataset = get_loader(4 * 2 ** step)
            dataset_loaded = 1
        else:
            # 调整已有加载器分辨率
            # loader = modify_loader(4 * 2 ** step, dataset)
            loader, dataset = get_loader(4 * 2 ** step)

        print(f"当前训练分辨率: {4 * 2 ** step}x{4 * 2 ** step}")

        # 当前分辨率下的训练epoch循环
        for epoch in range(num_epochs):
            print(f"阶段 [{epoch + 1}/{num_epochs}]")
            alpha = train_fn(
                critic, gen, loader, dataset,
                step, alpha, opt_critic, opt_gen,
                scaler_gen, scaler_critic
            )

        # 保存模型检查点
        # if config.SAVE_MODEL:
        #     os.makedirs(config.RESULTS_DIR, exist_ok=True)
        #     save_checkpoint(
        #         gen, opt_gen,
        #         filename=os.path.join(config.RESULTS_DIR, f'generator_{step}.pth'))
        #     save_checkpoint(
        #         critic, opt_critic,
        #         filename=os.path.join(config.RESULTS_DIR, f'discriminator_{step}.pth'))

        # 提升到下一分辨率阶段
        step += 1


if __name__ == "__main__":
    main()