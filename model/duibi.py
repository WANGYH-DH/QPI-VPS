import matplotlib.pyplot as plt
import torch
from pytorch_msssim import ssim
from PIL import Image
import numpy as np

# 1. 定义 PSNR 函数
def torchPSNR(tar_img, prd_img):
    """
    计算 PSNR (Peak Signal-to-Noise Ratio)
    :param tar_img: 目标图像 (Torch 张量)
    :param prd_img: 预测图像 (Torch 张量)
    :return: PSNR 值
    """
    imdff = torch.clamp(prd_img, 0, 1) - torch.clamp(tar_img, 0, 1)  # 限制范围 [0, 1]
    rmse = (imdff**2).mean().sqrt()  # 计算 RMSE
    ps = 20 * torch.log10(1 / rmse)  # PSNR 公式
    return ps

# 2. 定义 SSIM 函数
def torchSSIM(tar_img, prd_img):
    """
    计算 SSIM (Structural Similarity Index Measure)
    :param tar_img: 目标图像 (Torch 张量)
    :param prd_img: 预测图像 (Torch 张量)
    :return: SSIM 值
    """
    return ssim(tar_img, prd_img, data_range=1.0, size_average=True)

# 3. 将 NumPy 数组转换为 Torch 张量
def numpy_to_torch(img_numpy):
    """
    将 NumPy 图像转换为 Torch 张量
    :param img_numpy: 输入图像，NumPy 数组，范围 [0, 1]
    :return: Torch 张量，形状为 [1, 1, H, W]
    """
    return torch.tensor(img_numpy, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # 增加 batch 和 channel 维度

# 4. 从文件加载图像并转换为 NumPy 数组
def load_image_as_numpy(image_path):
    """
    加载图像并转换为 NumPy 数组
    :param image_path: 图像文件路径
    :return: NumPy 数组，像素值范围为 [0, 1]
    """
    image = Image.open(image_path).convert('L')  # 转换为灰度图像
    return np.array(image, dtype=np.float32) / 255.0  # 将像素值归一化到 [0, 1]

# 5. 主函数
if __name__ == "__main__":
    # 图像路径（替换为你的图像路径）
    target_image_path = r"H:\guiyihua111\139_label240.tif"
    predicted_image_path = r"H:\guiyihua111\62_u_kan240.tif"

    # 载入目标图像和预测图像为 NumPy 数组
    # target_numpy = load_image_as_numpy(target_image_path)
    # predicted_numpy = load_image_as_numpy(predicted_image_path)
    target_image = Image.open(target_image_path)
    predicted_image = Image.open(predicted_image_path)

    target_numpy = np.array(target_image)
    predicted_numpy = np.array(predicted_image)

    # 转换为 Torch 张量
    target_image = numpy_to_torch(target_numpy)
    predicted_image = numpy_to_torch(predicted_numpy)

    # 计算 PSNR
    psnr_value = torchPSNR(target_image, predicted_image)

    # 计算 SSIM
    ssim_value = torchSSIM(target_image, predicted_image)

    # 输出结果
    print(f"PSNR: {psnr_value.item():.2f} dB")
    print(f"SSIM: {ssim_value.item():.4f}")

