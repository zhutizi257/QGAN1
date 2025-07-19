import os
import argparse
import math
import sys

import numpy as np
import torch
import struct
from torch.utils.data import DataLoader
from torch.optim import Adam
from torchvision.utils import save_image
import torchvision.transforms as transforms
from utils.dataset import load_mnist, load_fmnist, denorm, select_from_dataset, DigitsDataset, load_Emnist
from utils.wgan import compute_gradient_penalty
# from models.QGCC import PQWGAN_CC
from models.QINR import PQWGAN_CC
from models.QGQC import PQWGAN_QC
from utils.compute_fid_kl import calculate_fid, calculate_cos, BoundarySeekingLoss
from skimage.metrics import structural_similarity, peak_signal_noise_ratio


def train(classes_str, dataset_str, patches, layers, n_data_qubits, batch_size, out_folder, checkpoint, randn,
          patch_shape, qcritic):
    # 将传入的 classes_str 列表元素转换为唯一整数字符串表示的类别列表
    classes = list(set([int(digit) for digit in classes_str]))
    device = torch.device("cuda:1")  # 设置训练设备为 cuda:1
    n_epochs = 20  # 总训练轮数（目前未使用，固定用 iteration 控制）
    image_size = 28  # 默认图像尺寸为 28×28
    channels = 1  # 单通道灰度图

    # 根据指定的数据集加载相应数据子集（每类 500 张图）
    if dataset_str == "mnist":
        dataset = select_from_dataset(load_mnist(image_size=image_size), 500, classes)
    elif dataset_str == "fmnist":
        dataset = select_from_dataset(load_fmnist(image_size=image_size), 500, classes)
    elif dataset_str == "optdigits-data":
        image_size = 8  # Optdigits 图像为 8×8
        classes = int(np.array(classes))
        transform = transforms.Compose([transforms.ToTensor()])
        dataset = DigitsDataset(csv_file="./datasets/optdigits-data/optdigits.tra", transform=transform, label=classes)
    elif dataset_str == "Emnist":
        dataset = select_from_dataset(load_Emnist(image_size=image_size), 500, classes)

    ancillas = 1  # 设置辅助量子比特数量
    # 如果已传 data qubits 数量，直接加辅助 qubit
    if n_data_qubits:
        qubits = n_data_qubits + ancillas
    else:
        # 否则根据 image_size 和 patches 数估算所需 qubit 数
        qubits = math.ceil(math.log(image_size ** 2 // patches, 2)) + ancillas

    # 判别器学习率设定：若使用量子 critic，lr 较高
    if qcritic:
        lr_D = 0.01
    else:
        lr_D = 0.00012
    lr_G = 0.00001  # 生成器学习率
    b1 = 0  # Adam optimizer 参数 β1
    b2 = 0.9  # Adam optimizer 参数 β2
    latent_dim = qubits  # latent 向量维度与 qubit 数一致
    lambda_gp = 10  # WGAN‑GP 中梯度惩罚项系数
    n_critic = 1  # 每次训练中判别器步骤数
    n_gen_step = 1  # 每次训练中生成器步骤数
    sample_interval = 10  # 每多少 step 保存样本
    num_iterations = 2000  # 总训练迭代次数

    # 初始化指标存储列表
    all_fid = []
    all_KL = []
    all_d_loss = []
    all_g_loss = []
    all_ssim = []
    all_cos_sim = []

    # 构造结果目录路径，包含所有实验参数信息
    out_dir = f"{out_folder}/dig_num_{classes_str}_patch_num_{patches}_layers_num_{layers}_batch_size_num_{batch_size}_gen_K_{n_gen_step}_{dataset_str}_lr_G_{lr_G}_lr_D_{lr_D}"
    if randn:
        out_dir += "_randn"
    if patch_shape[0] and patch_shape[1]:
        out_dir += f"_{patch_shape[0]}x{patch_shape[1]}ps"
    os.makedirs(out_dir, exist_ok=True)  # 创建目录（若不存在）

    # 构建 GAN 模型：根据是否使用量子 critic 来选择类
    if qcritic:
        gan = PQWGAN_QC(
            image_size=image_size, channels=channels,
            n_generators=patches, n_gen_qubits=qubits, n_ancillas=ancillas,
            n_gen_layers=layers, patch_shape=patch_shape,
            n_critic_qubits=10, n_critic_layers=175
        )
    else:
        gan = PQWGAN_CC(
            image_size=28, channels=1,
            in_features=args.in_features, out_features=1,
            hidden_features=args.hidden_features, hidden_layers=args.hidden_layers,
            spectrum_layer=args.spectrum_layer, use_noise=args.use_noise
        )
    critic = gan.critic.to(device)  # 将 critic 移至设备
    generator = gan.generator.to(device)  # 将 generator 移至设备

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=1)

    # 准备优化器，Adam 优化器分别用于 generator 和 critic
    optimizer_G = Adam(generator.parameters(), lr=lr_G, betas=(b1, b2))
    optimizer_C = Adam(critic.parameters(), lr=lr_D, betas=(b1, b2))

    # 构建固定的 latent 向量（用于生成持续可比的样本图像）
    if randn:
        fixed_z = torch.randn(batch_size, latent_dim, device=device)
    else:
        fixed_z = torch.rand(batch_size, latent_dim, device=device)

    wasserstein_distance_history = []  # 存储每步 Wasserstein 距离
    saved_initial = False  # 是否已保存初始样本
    batches_done = 0  # 完成的批次数计数器

    # 如果从 checkpoint 恢复训练
    if checkpoint != 0:
        wasserstein_distance_history = list(np.load(out_dir + "/wasserstein_distance.npy"))
        saved_initial = True
        batches_done = checkpoint

    counter = 0  # 全局迭代次数计数器
    train_data = []  # 用于存储某类真实样本（用于 FID 计算）
    classes = int(np.array(classes))
    # 遍历 dataloader，从指定类别中抽取部分样本作为 ground-truth用
    for (data, labels) in dataloader:
        for x, y in zip(data, labels):
            if y == classes:
                print(x.shape)
                train_data.append(x.numpy().reshape([1, 784]))
    sys.exit()
    train_data_new = np.array(train_data)
    new_train_data = np.squeeze(train_data_new, axis=1)[:500, :]  # 取 500 个样本计算 FID

    # 开始主训练循环
    while True:
        for i, (real_images, _) in enumerate(dataloader):
            # 初次生成固定样本及 real_samples 并保存
            if not saved_initial:
                # 将随机数据生成具体图像 batch_size * latent_dim（qubits的个数）
                fixed_images = generator(fixed_z)
                # 反归一化，将图像张量还原到原始像素值范围
                save_image(denorm(fixed_images), os.path.join(out_dir, '{}.png'.format(batches_done)), nrow=5)
                save_image(denorm(real_images), os.path.join(out_dir, 'real_samples.png'), nrow=5)
                saved_initial = True

            real_images = real_images.to(device)  # 移动 real_images 到设备
            optimizer_C.zero_grad()  # 清零 critic 梯度

            # 随机生成 z latent 用于生成 fake_images
            if randn:
                z = torch.randn(batch_size, latent_dim, device=device)
            else:
                z = torch.rand(batch_size, latent_dim, device=device)
            fake_images = generator(z)  # 用 generator 生成假图像

            real_validity = critic(real_images)  # 判别器对真实图像的评分
            fake_validity = critic(fake_images)  # 判别器对生成图像的评分

            # 计算 gradient penalty 用于 WGAN‑GP
            gradient_penalty = compute_gradient_penalty(critic, real_images, fake_images, device)
            # 判别器损失：-E[real] + E[fake] + λ GP
            d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gradient_penalty
            # Wasserstein 距离估计
            wasserstein_distance = torch.mean(real_validity) - torch.mean(fake_validity)
            wasserstein_distance_history.append(wasserstein_distance.item())

            d_loss.backward()  # 反向传播 critic
            optimizer_C.step()  # 更新 critic 权重

            optimizer_G.zero_grad()  # 清零 generator 梯度
            for jj in range(n_gen_step):
                # 重复生成 fake_images（generator 多步训练）
                fake_images = generator(z)
                fake_validity = critic(fake_images)
                g_loss = -torch.mean(fake_validity)  # generator 目标最大化判别器评分
                g_loss.backward()
                optimizer_G.step()

                print(
                    f"[[Batch {i}/{len(dataloader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}] [Wasserstein Distance: {wasserstein_distance.item()}]")
                np.save(os.path.join(out_dir, 'wasserstein_distance.npy'), wasserstein_distance_history)
                batches_done += n_critic

                # 每隔 sample_interval 批次保存生成样本
                if batches_done % sample_interval == 0:
                    fixed_images = generator(fixed_z)
                    save_image(denorm(fixed_images), os.path.join(out_dir, '{}.png'.format(batches_done)), nrow=5)
                    print("saved images and state")
            counter += 1
            print(f'Iteration: {counter}')
            # 用当前 generator 输出与真实图像计算评估指标
            # fid_fixed_images = generator(fixed_z)  # 用固定 latent 生成样本
            # fid_real_images = new_train_data
            # fid = calculate_fid(fid_fixed_images, fid_real_images)
            # cos_sim = calculate_cos(fid_fixed_images, real_images)
            # a_ssim = fid_fixed_images.detach().cpu().numpy().reshape(image_size, image_size)
            # b_ssim = real_images.detach().cpu().numpy().reshape(image_size, image_size)
            # ssim = structural_similarity(a_ssim, b_ssim, data_range=1)
            # psnr = peak_signal_noise_ratio(b_ssim, a_ssim)

            # 使用固定的潜在向量（fixed_z）通过生成器生成一批图像样本
            # fixed_z 是固定噪声输入，确保每次评估时生成的图像具有可比性
            fid_fixed_images = generator(fixed_z)  # 输出形状: [batch_size, channels, height, width]

            # 从训练数据中提取真实图像（new_train_data 是预处理后的真实图像数据）
            # new_train_data 形状: [num_samples, 784]（MNIST 展平后的 28x28=784 维向量）
            fid_real_images = new_train_data

            # 计算 FID (Frechet Inception Distance) 指标
            # FID 衡量生成图像与真实图像在特征空间的分布距离，值越小表示生成质量越高
            # 输入需为 [N, height, width, channels] 或 [N, channels, height, width] 的张量
            fid = calculate_fid(fid_fixed_images, fid_real_images)

            # 计算余弦相似度（Cosine Similarity）
            # 衡量生成图像与真实图像在像素空间的全局相似性，范围 [-1, 1]，1表示完全相似
            cos_sim = calculate_cos(fid_fixed_images, real_images)

            # 将生成图像和真实图像转换为 NumPy 数组并调整形状，用于 SSIM/PSNR 计算
            # detach(): 切断梯度反向传播
            # cpu(): 将数据从 GPU 移到 CPU
            # numpy(): 转换为 NumPy 数组
            # reshape(image_size, image_size): 从 [batch_size, 1, 28, 28] 变为 [28, 28]（单张图像）
            a_ssim = fid_fixed_images.detach().cpu().numpy().reshape(image_size, image_size)  # 生成图像
            b_ssim = real_images.detach().cpu().numpy().reshape(image_size, image_size)  # 真实图像

            # 计算 SSIM (Structural Similarity Index)
            # 评估两幅图像在亮度、对比度、结构上的相似性，范围 [0, 1]，1表示完全相同
            # data_range=1: 输入图像像素值范围已归一化到 [0, 1]
            ssim = structural_similarity(a_ssim, b_ssim, data_range=1)

            # 计算 PSNR (Peak Signal-to-Noise Ratio)
            # 衡量图像重建质量，单位 dB，值越大表示质量越高（通常 20-40 dB 为可接受范围）
            # 参数顺序为 (真实图像, 生成图像)
            psnr = peak_signal_noise_ratio(b_ssim, a_ssim)
            # 存储指标
            all_ssim.append(ssim)
            all_fid.append(fid)
            all_KL.append(psnr)
            all_g_loss.append(g_loss.detach().cpu().numpy())
            all_d_loss.append(d_loss.detach().cpu().numpy())
            all_cos_sim.append(cos_sim)
            # 如果达到了设置的 iteration 次数，则退出循环
            if counter == num_iterations:
                break
        if counter == num_iterations:
            # 保存所有指标为 .npy 文件用于结果分析
            np.save(f'{out_dir}/FID_{classes_str}', all_fid)
            np.save(f'{out_dir}/KL_{classes_str}', all_KL)
            np.save(f'{out_dir}/g_loss_{classes_str}', all_g_loss)
            np.save(f'{out_dir}/d_loss_{classes_str}', all_d_loss)
            np.save(f'{out_dir}/cos_sim_{classes_str}', all_cos_sim)
            np.save(f'{out_dir}/ssim_{classes_str}', all_ssim)
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("-cl0", "--classes0", help="classes to train on", default=[0], type=str)
    parser.add_argument("-cl1", "--classes1", help="classes to train on", default=[1], type=str)
    parser.add_argument("-cl2", "--classes2", help="classes to train on", default=[2], type=str)
    parser.add_argument("-cl3", "--classes3", help="classes to train on", default=[3], type=str)
    parser.add_argument("-cl4", "--classes4", help="classes to train on", default=[4], type=str)
    parser.add_argument("-cl5", "--classes5", help="classes to train on", default=[5], type=str)
    parser.add_argument("-cl6", "--classes6", help="classes to train on", default=[6], type=str)
    parser.add_argument("-cl7", "--classes7", help="classes to train on", default=[7], type=str)
    parser.add_argument("-cl8", "--classes8", help="classes to train on", default=[8], type=str)
    parser.add_argument("-cl9", "--classes9", help="classes to train on", default=[9], type=str)

    parser.add_argument("-d", "--dataset", help="dataset to train on", default="mnist", type=str)#optdigits-data,mnist
    parser.add_argument("-p", "--patches", help="number of sub-generators", default=4, type=int, choices=[1, 2, 4, 7, 14, 28])
    parser.add_argument("-l", "--layers", help="layers per sub-generators", default=2, type=int)
    parser.add_argument("-q", "--qubits", help="number of data qubits per sub-generator", type=int, default=5)
    parser.add_argument("-b", "--batch_size", help="batch_size", default=1, type=int)
    parser.add_argument("-o", "--out_folder", help="output directory", default='./My-Enhanced-resutls', type=str)
    parser.add_argument("-c", "--checkpoint", help="checkpoint to load from", type=int, default=0)
    parser.add_argument("-rn", "--randn", help="use normal prior, otherwise use uniform prior", action="store_true")
    parser.add_argument("-ps", "--patch_shape", help="shape of sub-generator output (H, W)", default=[None, None], type=int, nargs=2)
    # 用于决定是否启用 量子判别器
    parser.add_argument("-qc", "--qcritic", help="use quantum critic", action="store_true")


    parser.add_argument('--in_features', type=int, default=6) #in_features=1 sound; in_features=2 image
    parser.add_argument('--hidden_features', type=int, default=6)
    parser.add_argument('--hidden_layers', type=int, default=2)
    parser.add_argument('--spectrum_layer', type=int, default=2)
    parser.add_argument('--use_noise', type=float, default=0)
    args = parser.parse_args()

    train(args.classes0, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("0 finsih")
    train(args.classes1, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("1 finsih")
    train(args.classes2, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("2 finsih")
    train(args.classes3, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("3 finsih")
    train(args.classes4, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("4 finsih")
    train(args.classes5, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("5 finsih")
    train(args.classes6, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("6 finsih")
    train(args.classes7, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("7 finsih")
    train(args.classes8, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("8 finsih")
    train(args.classes9, args.dataset, args.patches, args.layers, args.qubits, args.batch_size, args.out_folder, args.checkpoint, args.randn, tuple(args.patch_shape), args.qcritic)
    print("9 finsih")
