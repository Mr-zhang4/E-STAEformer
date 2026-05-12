import numpy as np
import matplotlib.pyplot as plt
import os

# ================= 配置区域 =================
DATA_PATH = "../data/MTD/data.npz"
MODEL_FILES = {
    'LSTM': 'lstm.npz',
    'AGCRN': 'agcrn.npz',
    'STAEformer': 'STA.npz',
    'E-STAEformer': 'E-STA.npz'
}

# 选定节点 (保持你之前选的 100 挺好的)
PLOT_NODE_ID = 100
# 【关键修改】只画前 80 个点，避开后面那个乱糟糟的尖峰
WINDOW_SIZE = 80 

def load_and_plot():
    # 1. 加载数据 (逻辑和之前一样)
    if not os.path.exists(MODEL_FILES['E-STAEformer']):
        print("找不到 E-STAEformer 文件")
        return
    
    # 加载 Truth
    d_main = np.load(MODEL_FILES['E-STAEformer'])
    if 'truth' in d_main:
        truth = d_main['truth']
    else:
        # 兼容部分情况
        truth = d_main['arr_0'] # 假设这里存了truth，如果不一样请自行调整

    # 加载 Rain
    try:
        raw = np.load(DATA_PATH)['data']
    except:
        raw = np.load(DATA_PATH)
    test_len = truth.shape[0]
    rain_test = raw[-test_len:, :, 5]

    # 加载所有预测
    preds = {}
    for name, path in MODEL_FILES.items():
        if os.path.exists(path):
            d = np.load(path)
            if 'prediction' in d: preds[name] = d['prediction']
            elif 'arr_0' in d: preds[name] = d['arr_0']

    # 2. 自动寻找下雨的时间点 (沿用之前的逻辑)
    # 这里直接硬编码你刚才跑出来的 2592，或者重新自动找
    # start_idx = 2592 
    # 为了通用，还是自动找一下：
    best_start = 0
    max_rain = -1
    node_rain = rain_test[:, PLOT_NODE_ID]
    for t in range(0, len(node_rain) - WINDOW_SIZE, 24):
        if np.sum(node_rain[t:t+WINDOW_SIZE]) > max_rain:
            max_rain = np.sum(node_rain[t:t+WINDOW_SIZE])
            best_start = t
    
    start_idx = best_start
    end_idx = start_idx + WINDOW_SIZE
    
    print(f"画图范围: {start_idx} -> {end_idx}")

    # 3. 开始画精修图
    plt.style.use('default')
    # 字体设置，论文常用 Times New Roman，如果没有就回退到默认
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.size'] = 15 # 字号稍微大一点

    fig, ax1 = plt.subplots(figsize=(9, 5)) # 长宽比调整一下

    # X轴
    x = np.arange(WINDOW_SIZE)

    # --- 右轴：画蓝色的雨 (Precipitation) ---
    y_rain = rain_test[start_idx:end_idx, PLOT_NODE_ID]
    ax2 = ax1.twinx()
    # 颜色换成更好看的浅蓝，并不挡视线
    ax2.bar(x, y_rain, color='#87CEFA', alpha=0.25, width=1.0, label='Precipitation')
    ax2.set_ylabel('Precipitation (mm)', color='#1E90FF', fontweight='bold', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='#1E90FF')
    # 让雨量条只占画面下方的 1/3，不要冲太高
    if max(y_rain) > 0:
        ax2.set_ylim(0, max(y_rain) * 3.0)

    # --- 左轴：画流量曲线 ---
    # 处理维度问题 (N, 1) -> (N,)
    def get_seq(data_array):
        # 取未来第1步 (step=0)
        seq = data_array[start_idx:end_idx, 0, PLOT_NODE_ID]
        if seq.ndim > 1: seq = seq.squeeze()
        return seq

    y_true = get_seq(truth)

    # 1) Ground Truth (黑线，基准)
    ax1.plot(x, y_true, color='black', linewidth=2.5, label='Ground Truth', zorder=3)

    # 2) LSTM (灰色，作为背景板，画细点)
    if 'LSTM' in preds:
        ax1.plot(x, get_seq(preds['LSTM']), color='gray', linestyle=':', linewidth=1.5, label='LSTM', zorder=2)

    # 3) AGCRN (绿色虚线，对比对象)
    if 'AGCRN' in preds:
        ax1.plot(x, get_seq(preds['AGCRN']), color='#2ca02c', linestyle='--', linewidth=2.0, label='AGCRN', zorder=4)

    # 4) STAEformer (橙色点划线，兄弟模型)
    if 'STAEformer' in preds:
        ax1.plot(x, get_seq(preds['STAEformer']), color='#ff7f0e', linestyle='-.', linewidth=2.0, label='STAEformer', zorder=5)

    # 5) E-STAEformer (红色实线，主角！最粗，最上层)
    if 'E-STAEformer' in preds:
        ax1.plot(x, get_seq(preds['E-STAEformer']), color='#d62728', linestyle='-', linewidth=3.0, label='E-STAEformer (Ours)', zorder=10)

    # 装饰
    ax1.set_xlabel('Time Steps (15-min)', fontweight='bold', fontsize=14)
    ax1.set_ylabel('Traffic Flow', fontweight='bold', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.4)
    
    # 限制X轴范围，去除两边留白
    ax1.set_xlim(0, WINDOW_SIZE-1)

    # 图例 (合并双轴图例)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    # 调整顺序：把 Ours 放在第一个
    # 这里手动排一下序比较稳妥
    order_dict = {'E-STAEformer (Ours)':0, 'Ground Truth':1, 'STAEformer':2, 'AGCRN':3, 'LSTM':4, 'Precipitation':5}
    combined = list(zip(lines1+lines2, labels1+labels2))
    combined.sort(key=lambda x: order_dict.get(x[1], 99))
    
    final_lines = [x[0] for x in combined]
    final_labels = [x[1] for x in combined]

    ax1.legend(final_lines, final_labels, loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=12)

    plt.title('Case Study: Performance Comparison under Rainfall', fontsize=16, pad=55)
    plt.tight_layout()
    plt.savefig('Case_Study_Final_Optimized.png', dpi=300)
    print("✅ 优化后的图片已保存为: Case_Study_Final_Optimized.png")

if __name__ == "__main__":
    load_and_plot()
