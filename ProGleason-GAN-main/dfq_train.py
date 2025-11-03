import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import torch.nn.functional as F
from tqdm import tqdm
import os
from math import log2
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.datasets as datasets

# 导入您的模型
from dfq_models import Generator, Discriminator2


class Config:
    """训练配置"""

    def __init__(self):
        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.LEARNING_RATE_GENERATOR = 1e-3
        self.LEARNING_RATE_DISCRIMINATOR = 1e-3
        self.BATCH_SIZES = [32, 32, 16, 8]  # 对应 4x4, 8x8, 16x16, 28x28
        self.PROGRESSIVE_EPOCHS = [30, 30, 30, 30]  # 每个分辨率训练的epoch数
        self.Z_DIM = 16  # 噪声维度
        self.IN_CHANNELS = 16  # 模型内部通道数
        self.CHANNELS_IMG = 1  # 图像通道数 (灰度图)
        self.N_CLASSES = 10  # 类别数 (MNIST: 10类)
        self.LAMBDA_GP = 10  # 梯度惩罚系数
        self.CRITIC_ITERATIONS = 1  # 每个生成器更新前的判别器更新次数
        self.START_TRAIN_AT_IMG_SIZE = 4  # 开始训练的图像尺寸
        self.SAVE_MODEL = True
        self.LOAD_MODEL = False
        self.RESULTS_DIR = "./results"
        self.CHECKPOINT_GEN = "./checkpoints/generator.pth"
        self.CHECKPOINT_CRITIC = "./checkpoints/discriminator.pth"

        # 对应您的分辨率序列
        self.RESOLUTIONS = [4, 8, 16, 28]


config = Config()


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


def get_loader(img_size, batch_size):
    """获取数据加载器"""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # 归一化到[-1, 1]
    ])

    dataset = datasets.MNIST(
        root="./data",
        train=True,
        transform=transform,
        download=True
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    return loader, dataset


def save_checkpoint(model, optimizer, filename):
    """保存模型检查点"""
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(checkpoint, filename)
    print(f"=> Saving checkpoint to {filename}")


def load_checkpoint(checkpoint_file, model, optimizer, lr):
    """加载模型检查点"""
    print(f"=> Loading checkpoint from {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location=config.DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    # 调整学习率
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr



def generate_examples(gen, step, n_examples=64):
    """生成样例图像用于可视化"""
    gen.eval()
    alpha = 1.0

    with torch.no_grad():
        noise = torch.randn(n_examples, config.Z_DIM, 1, 1).to(config.DEVICE)
        labels = torch.randint(0, config.N_CLASSES, (n_examples,)).to(config.DEVICE)
        fake_imgs = gen(noise, labels, alpha, step)

    gen.train()
    return fake_imgs


def train_fn(critic, gen, loader, dataset, step, alpha, opt_critic, opt_gen,
             scaler_gen, scaler_critic):
    """单个epoch的训练函数"""
    loop = tqdm(loader, leave=True)
    cuda = torch.cuda.is_available()
    FloatTensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    LongTensor = torch.cuda.LongTensor if cuda else torch.LongTensor

    for batch_idx, (real, labels) in enumerate(loop):
        real = real.to(config.DEVICE)
        cur_batch_size = real.shape[0]
        labels = Variable(labels.type(LongTensor))

        # 训练判别器 (Critic)
        for _ in range(config.CRITIC_ITERATIONS):
            noise = torch.randn(cur_batch_size, config.Z_DIM, 1, 1).to(config.DEVICE)

            with torch.cuda.amp.autocast():
                fake = gen(noise, labels, alpha, step)
                critic_real = critic(real, labels, alpha, step)
                critic_fake = critic(fake.detach(), labels, alpha, step)

                # 计算梯度惩罚
                gp = gradient_penalty_ACGAN(
                    critic, real, fake, alpha, step, labels, device=config.DEVICE
                )

                # WGAN-GP损失
                loss_critic = (
                        -(torch.mean(critic_real) - torch.mean(critic_fake))
                        + config.LAMBDA_GP * gp
                        + (0.001 * torch.mean(critic_real ** 2))  # 正则化项
                )

            opt_critic.zero_grad()
            scaler_critic.scale(loss_critic).backward()
            scaler_critic.step(opt_critic)
            scaler_critic.update()

        # 训练生成器
        with torch.cuda.amp.autocast():
            gen_fake = critic(fake, labels, alpha, step)
            loss_gen = -torch.mean(gen_fake)

        opt_gen.zero_grad()
        scaler_gen.scale(loss_gen).backward()
        scaler_gen.step(opt_gen)
        scaler_gen.update()

        # 更新alpha (渐进式过渡参数)
        alpha += cur_batch_size / (
                (config.PROGRESSIVE_EPOCHS[step] * 0.5) * len(dataset)
        )
        alpha = min(alpha, 1)

        # 更新进度条
        loop.set_description(
            f"Step {step} | Loss Critic: {loss_critic.item():.4f} | "
            f"Loss Generator: {loss_gen.item():.4f} | Alpha: {alpha:.3f}"
        )

    return alpha


def main():
    """主训练函数"""
    print(f"Training on device: {config.DEVICE}")

    # 初始化模型
    gen = Generator(
        z_dim=config.Z_DIM,
        n_classes=config.N_CLASSES,
        in_channels=config.IN_CHANNELS,
        img_channels=config.CHANNELS_IMG
    ).to(config.DEVICE)

    critic = Discriminator2(
        in_channels=config.IN_CHANNELS,
        n_classes=config.N_CLASSES,
        img_channels=config.CHANNELS_IMG
    ).to(config.DEVICE)

    # 初始化优化器和混合精度缩放器
    opt_gen = optim.Adam(
        gen.parameters(),
        lr=config.LEARNING_RATE_GENERATOR,
        betas=(0.0, 0.99)
    )
    opt_critic = optim.Adam(
        critic.parameters(),
        lr=config.LEARNING_RATE_DISCRIMINATOR,
        betas=(0.0, 0.99)
    )

    scaler_critic = torch.cuda.amp.GradScaler()
    scaler_gen = torch.cuda.amp.GradScaler()

    # 加载预训练模型 (如果需要)
    if config.LOAD_MODEL:
        load_checkpoint(config.CHECKPOINT_GEN, gen, opt_gen, config.LEARNING_RATE_GENERATOR)
        load_checkpoint(config.CHECKPOINT_CRITIC, critic, opt_critic, config.LEARNING_RATE_DISCRIMINATOR)

    # 设置为训练模式
    gen.train()
    critic.train()

    # 确定开始训练的步骤
    start_step = 0
    for i, res in enumerate(config.RESOLUTIONS):
        if res == config.START_TRAIN_AT_IMG_SIZE:
            start_step = i
            break

    print(
        f"Starting training from step {start_step} (resolution {config.RESOLUTIONS[start_step]}x{config.RESOLUTIONS[start_step]})")

    # 渐进式训练
    for step in range(start_step, len(config.RESOLUTIONS)):
        img_size = config.RESOLUTIONS[step]
        batch_size = config.BATCH_SIZES[step]
        num_epochs = config.PROGRESSIVE_EPOCHS[step]

        print(f"\n{'=' * 50}")
        print(f"Training Step {step}: {img_size}x{img_size} resolution")
        print(f"Batch size: {batch_size}, Epochs: {num_epochs}")
        print(f"{'=' * 50}")

        # 获取当前分辨率的数据加载器
        loader, dataset = get_loader(img_size, batch_size)

        alpha = 1e-5  # 开始时使用很小的alpha值

        # 训练当前分辨率
        for epoch in range(num_epochs):
            print(f"\nEpoch [{epoch + 1}/{num_epochs}] - Resolution {img_size}x{img_size}")

            alpha = train_fn(
                critic, gen, loader, dataset, step, alpha,
                opt_critic, opt_gen, scaler_gen, scaler_critic
            )

            # 每10个epoch生成样例图像
            if (epoch + 1) % 10 == 0:
                fake_imgs = generate_examples(gen, step)
                print(f"Generated {fake_imgs.shape[0]} example images")

        # 保存模型检查点
        if config.SAVE_MODEL:
            if not os.path.exists(config.RESULTS_DIR):
                os.makedirs(config.RESULTS_DIR)
            if not os.path.exists("./checkpoints"):
                os.makedirs("./checkpoints")

            save_checkpoint(
                gen, opt_gen,
                filename=os.path.join(config.RESULTS_DIR, f'generator_step_{step}.pth')
            )
            save_checkpoint(
                critic, opt_critic,
                filename=os.path.join(config.RESULTS_DIR, f'discriminator_step_{step}.pth')
            )

        print(f"Completed training for step {step} (resolution {img_size}x{img_size})")

    print("\n" + "=" * 50)
    print("Training completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
