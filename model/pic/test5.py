import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# 确保能导入您的模型文件
# 假设您的模型文件名为 STAEformer_update.py，并且在当前目录下
from STAEformer import STAEformer

def main():
    # ==========================================
    # 1. 配置模型参数 (直接来自您的日志文件)
    # ==========================================
    # 这些是从您的 STAEformer-MTD...64bath.log 中提取的参数
    model_args = {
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
        # 您的创新模块开关
        "use_env_dyn_bias": True,
        "use_env_temporal_bias": True,
        "use_gated_fusion": True,
        "weather_emb_dim": 24,
        "weather_node_emb_dim": 16,
        "gate_init_bias": -3.0
    }

    # ==========================================
    # 2. 初始化模型并加载权重
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = STAEformer(**model_args).to(device)

    # ### 需要您修改 1 ###
    # 请填入您训练好的 .pth 权重文件路径 (例如 'saved_models/STAEformer_best.pth')
    weights_path = "/home/zhangqun/STAEformer/saved_models/STAEformer-MTD-2026-01-17-15-43-59.pt" 
    
    if os.path.exists(weights_path):
        print(f"正在加载权重: {weights_path}")
        # strict=False 是为了防止因为增加了 return_attn 导致的微小不匹配(通常不会)
        model.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
    else:
        print(f"⚠️ 警告: 找不到权重文件 {weights_path}，将使用随机初始化参数演示。")

    model.eval()

    # ==========================================
    # 3. 准备测试数据 (模拟或加载真实数据)
    # ==========================================
    print("正在准备数据...")
    
    # ### 需要您修改 2 ###
    # 这里为了演示，我随机生成了一个数据。
    # ***为了画出论文能用的图，您必须在这里加载真实的测试集数据！***
    # 例如使用您的 dataloader 取一个 batch
    
    # 模拟输入: (Batch=1, Time=12, Nodes=553, Feats=6)
    # 假设第 5、6 维是降雨数据，我们手动把它们设大，模拟“下大雨”
    real_input = torch.randn(1, 12, 553, 6).to(device)
    real_input[..., 4] = 10.0  # 模拟强降雨 (假设第4列是雨量)

    # ==========================================
    # 4. 运行模型并提取 Attention
    # ==========================================
    with torch.no_grad():
        # 这里的 return_attn=True 就是我们刚才修改模型添加的功能
        prediction, (attns_t, attns_s) = model(real_input, return_attn=True)

    print("推理完成，成功提取注意力权重！")

    # ==========================================
    # 5. 画图 (Case Study 节点)
    # ==========================================
    # 取最后一层 (Layer -1) 的空间注意力 (Spatial Attention)
    # attns_s 是一个 list，每个元素 shape 为 (B*Heads, T, N, N)
    last_layer_attn = attns_s[-1] 
    
    # 还原维度 -> (B, Heads, T, N, N)
    B = real_input.shape[0]
    Heads = model_args['num_heads']
    N = model_args['num_nodes']
    T = model_args['in_steps']
    
    last_layer_attn = last_layer_attn.view(B, Heads, T, N, N)

    # --- 绘图配置 ---
    target_node = 100  # 您 Case Study 里的那个节点
    target_time = 11   # 最后一个时间步 (T-1)
    head_id = 0        # 选择第0个头 (或者您可以对 Heads 求平均)

    # 提取 Attention Matrix (N, N)
    # 含意：节点 target_node 在 t=11 时，关注了哪些邻居？
    # 注意：Attention 矩阵通常是 (Target, Source)，即 row 关注 col
    attn_matrix = last_layer_attn[0, head_id, target_time, :, :].cpu().numpy()
    
    # 获取 target_node 这一行的注意力分布
    node_attention = attn_matrix[target_node, :] # shape (N,)

    # 找出关注度最高的 Top 15 个邻居
    top_indices = np.argsort(node_attention)[-15:]
    
    # 提取这 15x15 的局部矩阵画热力图
    sub_matrix = attn_matrix[top_indices, :][:, top_indices]

    # 画图
    plt.figure(figsize=(8, 6))
    sns.heatmap(sub_matrix, cmap="Reds", annot=False, cbar=True)
    plt.title(f"Spatial Attention Heatmap (Node {target_node}) under Rainfall", fontsize=14)
    plt.xlabel("Attended Neighbors", fontsize=12)
    plt.ylabel("Target Neighbors", fontsize=12)
    
    save_name = "Attention_Vis.pdf"
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"图已保存为: {save_name}")
    plt.show()

if __name__ == "__main__":
    main()
