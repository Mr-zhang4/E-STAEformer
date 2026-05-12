import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 导入你修改过的模型类
from STAEformer import STAEformer
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
def get_model_config(is_ours=True):
    """
    返回模型配置。
    关键区别在于 is_ours=True 时开启环境感知模块。
    """
    # 基础配置 (根据你的日志 STAEformer-MTD...64bath.log)
    args = {
        "num_nodes": 553,
        "in_steps": 12,
        "out_steps": 12,
        "steps_per_day": 96,
        "input_dim": 6,
        "output_dim": 1,
        "input_embedding_dim": 24,
        "tod_embedding_dim": 24,
        "dow_embedding_dim": 24,
        "adaptive_embedding_dim": 80,
        "feed_forward_dim": 256,
        "num_heads": 4,
        "num_layers": 3,
        "dropout": 0.1,
        "use_mixed_proj": True,
        # === 关键区别 ===
        "use_env_dyn_bias": is_ours,       # Baseline为False, Ours为True
        "use_env_temporal_bias": is_ours,  # 只有Ours开启
        "use_gated_fusion": is_ours,       # 只有Ours开启
        "weather_emb_dim": 24,
        "weather_node_emb_dim": 16,
        "gate_init_bias": -3.0
    }
    return args

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==========================================
    # 1. 实例化两个模型
    # ==========================================
    # (A) Baseline Model
    print("正在初始化 Baseline 模型...")
    cfg_base = get_model_config(is_ours=False) # 关掉创新模块
    model_base = STAEformer(**cfg_base).to(device)
    
    # (B) Ours Model
    print("正在初始化 Ours 模型...")
    cfg_ours = get_model_config(is_ours=True)  # 开启创新模块
    model_ours = STAEformer(**cfg_ours).to(device)

    # ==========================================
    # 2. 加载各自的权重 (请修改路径!)
    # ==========================================
    # ### 请修改这里 ###
    path_base = "/home/zhangqun/STAEformer/saved_models/STAEformer-MTD-2026-01-10-22-44-47.pt" # 你跑的一版普通权重的路径

    path_ours = "/home/zhangqun/STAEformer/saved_models/STAEformer-MTD-2026-01-17-15-43-59.pt"    # 你加了模块后跑的最好权重的路径
    
    if os.path.exists(path_base):
        model_base.load_state_dict(torch.load(path_base, map_location=device), strict=False)
        print("✅ Baseline 权重加载成功")
    else:
        print(f"⚠️ 警告: 找不到 Baseline 权重 {path_base}，使用随机参数")

    if os.path.exists(path_ours):
        model_ours.load_state_dict(torch.load(path_ours, map_location=device), strict=False)
        print("✅ Ours 权重加载成功")
    else:
        print(f"⚠️ 警告: 找不到 Ours 权重 {path_ours}，使用随机参数")

    model_base.eval()
    model_ours.eval()

    # ==========================================
    # 3. 构造下雨测试数据 (必须对齐!)
    # ==========================================
    # 模拟一个 Batch 的数据 (真实情况请用 DataLoader 加载)
    # 假设第 4 维 (index 4) 是 Precip (降雨)
    x_input = torch.randn(1, 12, 553, 6).to(device)
    
    # 手动制造“强降雨”场景：把所有节点的降雨特征设为 10.0
    x_input[..., 4] = 10.0 
    # 或者制造“局部暴雨”：只让节点 0-100 下雨
    # x_input[:, :, 0:100, 4] = 10.0

    # ==========================================
    # 4. 同时推理
    # ==========================================
    with torch.no_grad():
        _, (_, attns_s_base) = model_base(x_input, return_attn=True)
        _, (_, attns_s_ours) = model_ours(x_input, return_attn=True)

    # ==========================================
    # 5. 绘图对比
    # ==========================================
    # 取最后一层, 第0个样本, 第0个头, 第11个时间步
    layer_idx = -1
    t_step = 11
    head_idx = 0
    
    # 还原 Shape: (B, Heads, T, N, N)
    attn_base = attns_s_base[layer_idx].view(1, 4, 12, 553, 553)
    attn_ours = attns_s_ours[layer_idx].view(1, 4, 12, 553, 553)
    
    # 提取 (N, N) 矩阵
    mat_base = attn_base[0, head_idx, t_step, :, :].cpu().numpy()
    mat_ours = attn_ours[0, head_idx, t_step, :, :].cpu().numpy()

    # --- 聚焦局部区域 ---
    target_node = 100 # Case Study 的主角
    # 找出 Ours 关注度最高的 15 个邻居，看看 Baseline 在这些邻居上关注度如何
    row_ours = mat_ours[target_node, :]
    top_indices = np.argsort(row_ours)[-15:][::-1] # 降序
    
    # 提取子矩阵 (15x15)
    sub_base = mat_base[top_indices, :][:, top_indices]
    sub_ours = mat_ours[top_indices, :][:, top_indices]

    # --- 统一色阶 (关键!) ---
    vmin = min(sub_base.min(), sub_ours.min())
    vmax = max(sub_base.max(), sub_ours.max())

    # 画图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    sns.heatmap(sub_base, ax=axes[0], cmap="Reds", vmin=vmin, vmax=vmax, cbar=False, square=True)
    axes[0].set_title("(a) STAEformer (Baseline)", fontsize=16)
    axes[0].set_xlabel("Attended Neighbors (Source/ Key)", fontsize=12)
    axes[0].set_ylabel("Attending Neighbors (Target/ Query)", fontsize=12)

    sns.heatmap(sub_ours, ax=axes[1], cmap="Reds", vmin=vmin, vmax=vmax, cbar=True, square=True)
    axes[1].set_title("(b) E-STAEformer (Ours)", fontsize=16)
    axes[1].set_xlabel("Attended Neighbors (Source/ Key)", fontsize=12)
    axes[1].set_ylabel("Attending Neighbors (Target/ Query)", fontsize=12)
    #axes[1].set_yticks([]) # 右图不显示 Y 轴标签
    #sns.heatmap(...,yticklabels=True)

    plt.suptitle(f"Attention Weight Comparison under Rainfall (Node {target_node})", fontsize=18, y=1.02)
    plt.tight_layout()
    
    save_path = "Comparison_Heatmap3.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 对比图已保存: {save_path}")
    plt.show()

if __name__ == "__main__":
    main()
