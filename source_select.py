import numpy as np
import torch
import torch.nn.functional as F


def Source_Select(model, Source_data, Target_data, domain_size):
    """
    自适应源域选择：基于特征空间质心距离 (Centroid Distance)
    寻找与目标域分布最相似的源域被试
    """
    num_domains = int(len(Source_data) / domain_size)
    min_dist = float('inf')
    min_Source_id = -1

    # 动态获取模型当前所在的设备 (GPU/CPU)
    device = next(model.parameters()).device

    # 1. 提取目标域的整体特征质心
    # 必须使用 torch.no_grad() 斩断梯度，节约显存且防止干扰主干训练
    target = Target_data.float().to(device)
    with torch.no_grad():
        # 这里使用 shallow 提取浅层特征，保留更多原始生理分布信息
        # 如果你想对比高阶语义，可以改为 model.deep.de_fc1(model.shallow(target))
        t_features = model.shallow(target)
        t_centroid = t_features.mean(dim=0)

    # 2. 遍历评估当前所有的源域候选者
    for i in range(num_domains):
        source_tmp = Source_data[i * domain_size:(i + 1) * domain_size]
        source = source_tmp.float().to(device)

        with torch.no_grad():
            s_features = model.shallow(source)
            s_centroid = s_features.mean(dim=0)

        # 3. 计算源域与目标域特征中心的均方误差 (MSE)
        # MSE 在数学上等价于利用线性核函数计算的 MMD (最大均值差异)
        dist = F.mse_loss(s_centroid, t_centroid).item()

   
        if dist < min_dist:
            min_dist = dist
            min_Source_id = i

    return min_Source_id