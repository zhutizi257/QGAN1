import os
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from tqdm import tqdm
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
import matplotlib.pyplot as plt
from math import log2

# 导入您的模型
from dfq_models import Generator, Discriminator2


def calculate_fid(fake_images, real_images):
    """简化的FID计算"""
    fake_flat = fake_images.detach().cpu().numpy().reshape(fake_images.shape[0], -1)
    real_flat = real_images.reshape(real_images.shape[0], -1)

    mu_fake = np.mean(fake_flat, axis=0)
    mu_real = np.mean(real_flat, axis=0)

    sigma_fake = np.cov(fake_flat, rowvar=False)
    sigma_real = np.cov(real_flat, rowvar=False)

    diff = mu_fake - mu_real
    fid = np.sum(diff ** 2) + np.trace(sigma_fake + sigma_real - 2 * np.sqrt(sigma_fake @ sigma_real))

    return fid


def calculate_cos_similarity(fake_images, real_images):
    """计算余弦相似度"""
    fake_flat = fake_images.detach().cpu().numpy().reshape(fake_images.shape[0], -1)
    real_flat = real_images.detach().cpu().numpy().reshape(real_images.shape[0], -1)

    fake_norm = fake_flat / np.linalg.norm(fake_flat, axis=1, keepdims=True)
    real_norm = real_flat / np.linalg.norm(real_flat, axis=1, keepdims=True)

    cos_sim = np.mean(np.sum(fake_norm * real_norm, axis=1))
    return cos_sim


def gradient_penalty_ACGAN(critic, real, fake, alpha, step, labels, device="cpu"):
    """计算WGAN-GP的梯度惩罚项"""
    BATCH_SIZE, C, H, W = real.shape
    epsilon = torch.rand((BATCH_SIZE, 1, 1, 1)).repeat(1, C, H, W).to(device)
    interpolated = real * epsilon + fake.detach() * (1 - epsilon)
    interpolated.requires_grad_(True)

    # 计算插值样本的判别器输出
    mixed_scores = critic(interpolated, labels, alpha, step)

    # 计算梯度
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

def denorm(x):
    """反归一化"""
    return (x + 1) / 2

def get_loader(img_size, batch_size, dataset_name="mnist"):
    """获取数据加载器"""
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    elif dataset_name == "fmnist":
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        dataset = datasets.FashionMNIST(root="./data", train=True, transform=transform, download=True)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    return loader, dataset

def save_checkpoint(model, optimizer, epoch, filename):
    """保存模型检查点"""
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
    }
    torch.save(checkpoint, filename)
    print(f"=> Saving checkpoint to {filename}")

def load_checkpoint(checkpoint_file, model, optimizer):
    """加载模型检查点"""
    if os.path.exists(checkpoint_file):
        print(f"=> Loading checkpoint from {checkpoint_file}")
        checkpoint = torch.load(checkpoint_file, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        return checkpoint.get("epoch", 0)
    return 0

def save_training_plots(metrics, out_dir):
    """保存训练曲线"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Loss curves
    axes[0, 0].plot(metrics['g_loss'], label='Generator Loss')
    axes[0, 0].plot(metrics['d_loss'], label='Discriminator Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].legend()

    # Wasserstein Distance
    axes[0, 1].plot(metrics['wasserstein_distance'])
    axes[0, 1].set_title('Wasserstein Distance')

    # FID
    axes[0, 2].plot(metrics['fid'])
    axes[0, 2].set_title('FID Score')

    # SSIM
    axes[1, 0].plot(metrics['ssim'])
    axes[1, 0].set_title('SSIM')

    # PSNR
    axes[1, 1].plot(metrics['psnr'])
    axes[1, 1].set_title('PSNR')

    # Cosine Similarity
    axes[1, 2].plot(metrics['cos_sim'])
    axes[1, 2].set_title('Cosine Similarity')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_metrics.png'))
    plt.close()

def train_progressive_step(args, step, gen, critic, opt_gen, opt_critic, scaler_gen, scaler_critic,
                           fixed_z, fixed_labels, out_dir, start_epoch=0):
    """训练单个Progressive步骤"""

    # 当前步骤的配置
    resolutions = [4, 8, 16, 28]
    batch_sizes = [args.batch_size, args.batch_size, args.batch_size // 2, args.batch_size // 4]

    img_size = resolutions[step]
    batch_size = batch_sizes[step]

    print(f"\n{'=' * 60}")
    print(f"Training Progressive Step {step}: {img_size}x{img_size}")
    print(f"Batch Size: {batch_size}")
    print(f"{'=' * 60}")

    # 获取数据加载器
    loader, dataset = get_loader(img_size, batch_size, args.dataset)

    # 训练指标
    metrics = {
        'g_loss': [], 'd_loss': [], 'wasserstein_distance': [],
        'fid': [], 'ssim': [], 'psnr': [], 'cos_sim': []
    }

    # 收集真实数据用于评估
    real_data_for_eval = []
    for batch_idx, (data, labels) in enumerate(loader):
        if batch_idx >= 100:  # 只收集前100个batch
            break
        real_data_for_eval.append(data.cpu().numpy())
    real_data_for_eval = np.concatenate(real_data_for_eval, axis=0)[:500]

    # Progressive训练
    for epoch in range(start_epoch, args.epochs_per_step):
        print(f"\nEpoch [{epoch + 1}/{args.epochs_per_step}] - Step {step}")

        # 计算alpha (fade-in参数)
        alpha = min(1.0, (epoch + 1) / (args.epochs_per_step * 0.5))

        epoch_g_loss = []
        epoch_d_loss = []
        epoch_wasserstein = []

        loop = tqdm(loader, desc=f"Step {step}, Epoch {epoch + 1}")

        for batch_idx, (real_images, labels) in enumerate(loop):
            real_images = real_images.to(args.device)
            labels = labels.to(args.device)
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

                    # 梯度惩罚
                    gp = gradient_penalty_ACGAN(critic, real_images, fake_images, alpha, step, labels, args.device)

                    # WGAN-GP损失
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

            # 训练生成器
            for _ in range(args.n_gen):
                with torch.cuda.amp.autocast():
                    fake_images = gen(z, labels, alpha, step)
                    fake_validity = critic(fake_images, labels, alpha, step)
                    g_loss = -torch.mean(fake_validity)

                opt_gen.zero_grad()
                scaler_gen.scale(g_loss).backward()
                scaler_gen.step(opt_gen)
                scaler_gen.update()

            # 记录损失
            epoch_g_loss.append(g_loss.item())
            epoch_d_loss.append(d_loss.item())
            epoch_wasserstein.append(wasserstein_distance.item())

            # 更新进度条
            loop.set_postfix({
                'D_loss': f'{d_loss.item():.4f}',
                'G_loss': f'{g_loss.item():.4f}',
                'W_dist': f'{wasserstein_distance.item():.4f}',
                'Alpha': f'{alpha:.3f}'
            })

        # 记录epoch平均指标
        metrics['g_loss'].append(np.mean(epoch_g_loss))
        metrics['d_loss'].append(np.mean(epoch_d_loss))
        metrics['wasserstein_distance'].append(np.mean(epoch_wasserstein))

        # 计算评估指标
        if (epoch + 1) % args.eval_interval == 0:
            gen.eval()
            with torch.no_grad():
                # 生成固定样本
                fake_images = gen(fixed_z, fixed_labels, alpha, step)

                # 计算评估指标
                if len(real_data_for_eval) > 0:
                    fid = calculate_fid(fake_images, real_data_for_eval)
                    cos_sim = calculate_cos_similarity(fake_images, torch.tensor(real_data_for_eval))

                    # SSIM和PSNR
                    fake_np = fake_images[0].cpu().numpy().squeeze()
                    real_np = real_data_for_eval[0].squeeze()
                    ssim = structural_similarity(fake_np, real_np, data_range=2.0)
                    psnr = peak_signal_noise_ratio(real_np, fake_np, data_range=2.0)

                    metrics['fid'].append(fid)
                    metrics['cos_sim'].append(cos_sim)
                    metrics['ssim'].append(ssim)
                    metrics['psnr'].append(psnr)

                # 保存生成的图像
                save_image(
                    denorm(fake_images),
                    os.path.join(out_dir, f'step_{step}_epoch_{epoch + 1}.png'),
                    nrow=int(math.sqrt(args.batch_size)),
                    normalize=True
                )

            gen.train()

        # 保存检查点
        if (epoch + 1) % args.save_interval == 0:
            save_checkpoint(
                gen, opt_gen, epoch,
                os.path.join(out_dir, f'generator_step_{step}_epoch_{epoch + 1}.pth')
            )
            save_checkpoint(
                critic, opt_critic, epoch,
                os.path.join(out_dir, f'discriminator_step_{step}_epoch_{epoch + 1}.pth')
            )

    # 保存最终指标
    for metric_name, values in metrics.items():
        np.save(os.path.join(out_dir, f'{metric_name}_step_{step}.npy'), values)

    # 保存训练曲线
    save_training_plots(metrics, out_dir)

    return metrics


def main():
    parser = argparse.ArgumentParser(description='Progressive GAN Training')

    # 基本参数
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'fmnist'])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs_per_step', type=int, default=30)
    parser.add_argument('--z_dim', type=int, default=16)
    parser.add_argument('--n_classes', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    # 模型参数
    parser.add_argument('--in_channels', type=int, default=16)
    parser.add_argument('--img_channels', type=int, default=1)

    # 训练参数
    parser.add_argument('--lr_gen', type=float, default=1e-3)
    parser.add_argument('--lr_critic', type=float, default=1e-3)
    parser.add_argument('--lambda_gp', type=float, default=10.0)
    parser.add_argument('--n_critic', type=int, default=1)
    parser.add_argument('--n_gen', type=int, default=1)
    parser.add_argument('--noise_type', type=str, default='normal', choices=['normal', 'uniform'])

    # 输出和检查点
    parser.add_argument('--out_dir', type=str, default='./progressive_results')
    parser.add_argument('--save_interval', type=int, default=10)
    parser.add_argument('--eval_interval', type=int, default=5)
    parser.add_argument('--load_checkpoint', type=str, default=None)
    parser.add_argument('--start_step', type=int, default=0)

    args = parser.parse_args()

    # 创建输出目录
    timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
    args.out_dir = os.path.join(args.out_dir, f'{args.dataset}_{timestamp}')
    os.makedirs(args.out_dir, exist_ok=True)

    # 保存配置
    with open(os.path.join(args.out_dir, 'config.txt'), 'w') as f:
        for key, value in vars(args).items():
            f.write(f'{key}: {value}\n')

    print(f"Training on device: {args.device}")
    print(f"Output directory: {args.out_dir}")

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

    # 初始化优化器
    opt_gen = optim.Adam(gen.parameters(), lr=args.lr_gen, betas=(0.0, 0.9))
    opt_critic = optim.Adam(critic.parameters(), lr=args.lr_critic, betas=(0.0, 0.9))

    # 混合精度训练
    scaler_gen = torch.cuda.amp.GradScaler()
    scaler_critic = torch.cuda.amp.GradScaler()

    # 固定噪声和标签用于可视化
    if args.noise_type == "normal":
        fixed_z = torch.randn(args.batch_size, args.z_dim, 1, 1).to(args.device)
    else:
        fixed_z = torch.rand(args.batch_size, args.z_dim, 1, 1).to(args.device)

    fixed_labels = torch.randint(0, args.n_classes, (args.batch_size,)).to(args.device)

    # 加载检查点
    start_epoch = 0
    if args.load_checkpoint:
        start_epoch = load_checkpoint(args.load_checkpoint, gen, opt_gen)
        load_checkpoint(args.load_checkpoint.replace('generator', 'discriminator'), critic, opt_critic)

    # 设置训练模式
    gen.train()
    critic.train()

    # Progressive训练
    resolutions = [4, 8, 16, 28]

    for step in range(args.start_step, len(resolutions)):
        print(f"\n{'=' * 80}")
        print(f"PROGRESSIVE TRAINING - STEP {step}")
        print(f"Resolution: {resolutions[step]}x{resolutions[step]}")
        print(f"{'=' * 80}")

        # 训练当前步骤
        metrics = train_progressive_step(
            args, step, gen, critic, opt_gen, opt_critic,
            scaler_gen, scaler_critic, fixed_z, fixed_labels,
            args.out_dir, start_epoch if step == args.start_step else 0
        )

        # 重置start_epoch
        start_epoch = 0


        print(f"Completed training for step {step}")
        print(f"Final metrics - FID: {metrics['fid'][-1] if metrics['fid'] else 'N/A'}")
        print(f"Final metrics - SSIM: {metrics['ssim'][-1] if metrics['ssim'] else 'N/A'}")

    print("\n" + "=" * 80)
    print("PROGRESSIVE TRAINING COMPLETED!")
    print("=" * 80)


if __name__ == "__main__":
    main()



