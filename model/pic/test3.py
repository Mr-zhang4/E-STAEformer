import numpy as np
import matplotlib.pyplot as plt
import os

# ================= 配置区域 =================
# 数据文件路径 (根据你的实际情况修改)
DATA_PATH = "../data/MTD/data.npz"

# 你的模型预测结果文件
MODEL_FILES = {
    'LSTM': 'lstm.npz',            # 灰色背景线
    'AGCRN': 'agcrn.npz',          # 绿色对比线
    'STAEformer': 'STA.npz',# 橙色兄弟模型
    'E-STAEformer': 'E-STA.npz' # 红色主角 (Ours)
}

# 选定节点 (保持 100 号节点)
PLOT_NODE_ID = 100

# 只画前 80 个点 (约20小时)，避开尾部噪音，聚焦精华段
WINDOW_SIZE = 80 

# ===========================================

def load_and_plot():
    print("正在加载数据...")
    
    # 1. 检查主模型文件是否存在
    if not os.path.exists(MODEL_FILES['E-STAEformer']):
        print(f"❌ 错误：找不到主模型文件 {MODEL_FILES['E-STAEformer']}")
        return
    
    # 加载 Truth (从主模型文件里拿)
    d_main = np.load(MODEL_FILES['E-STAEformer'])
    if 'truth' in d_main:
        truth = d_main['truth']
    else:
        truth = d_main['arr_0'] # 容错

    # 加载 Rain (从原始数据里拿)
    try:
        raw = np.load(DATA_PATH)['data'] # (T, N, 6)
    except:
        raw = np.load(DATA_PATH)
        
    # 对齐时间轴：测试集通常是最后一部分
    test_len = truth.shape[0]
    rain_test = raw[-test_len:, :, 5] # 取第6通道(Index 5)

    # 加载所有模型的预测结果
    preds = {}
    for name, path in MODEL_FILES.items():
        if os.path.exists(path):
            d = np.load(path)
            # 兼容不同的保存key
            if 'prediction' in d: preds[name] = d['prediction']
            elif 'arr_0' in d: preds[name] = d['arr_0']
            print(f"✅ 已加载 {name}")
        else:
            print(f"⚠️ 跳过 {name} (文件不存在)")

    # 2. 自动寻找下雨的时间窗口
    # 逻辑：在测试集中滑动，找 80 步内降雨总量最大的区间
    print("正在寻找最佳下雨案例...")
    best_start = 0
    max_rain = -1
    node_rain = rain_test[:, PLOT_NODE_ID]
    
    # 步长设为24 (6小时) 加速搜索
    for t in range(0, len(node_rain) - WINDOW_SIZE, 24):
        current_rain_sum = np.sum(node_rain[t:t+WINDOW_SIZE])
        if current_rain_sum > max_rain:
            max_rain = current_rain_sum
            best_start = t
    
    start_idx = best_start
    end_idx = start_idx + WINDOW_SIZE
    print(f"锁定时间窗口: Step {start_idx} -> {end_idx}")

    # 3. 开始画图
    # 设置论文常用字体
    plt.style.use('default')
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.size'] = 14

    fig, ax1 = plt.subplots(figsize=(10, 5)) 

    # 准备 X 轴
    x = np.arange(WINDOW_SIZE)

    # 辅助函数：提取单条曲线数据，处理 (N,1) 维度问题
    def get_seq(data_array):
        # 取 start_idx 到 end_idx, 未来第1步(step=0), 指定节点
        # 数据形状可能是 (B, T_out, N) 或 (B, T_out, N, 1)
        if data_array.ndim == 4:
            seq = data_array[start_idx:end_idx, 0, PLOT_NODE_ID, 0]
        else:
            seq = data_array[start_idx:end_idx, 0, PLOT_NODE_ID]
        return seq

    y_true = get_seq(truth)

    # === 【关键点1】动态计算 Y 轴上限，留出 35% 空白给图例和标题 ===
    max_val = np.max(y_true)
    if 'E-STAEformer' in preds:
        max_val = max(max_val, np.max(get_seq(preds['E-STAEformer'])))
    
    # 强制拉高 Y 轴
    ax1.set_ylim(0, max_val * 1.35)

    # --- 右轴：画雨 (浅蓝色背景) ---
    y_rain = rain_test[start_idx:end_idx, PLOT_NODE_ID]
    ax2 = ax1.twinx()
    # 颜色设为浅蓝，透明度调低，不干扰视线
    ax2.bar(x, y_rain, color='#87CEFA', alpha=0.3, width=1.0, label='Precipitation')
    ax2.set_ylabel('Precipitation (mm)', color='#1E90FF', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#1E90FF')
    # 让雨量条只占画面底部 1/3
    if max(y_rain) > 0:
        ax2.set_ylim(0, max(y_rain) * 3.0)

    # --- 左轴：画流量曲线 ---
    # 1. Ground Truth (黑色基准)
    ax1.plot(x, y_true, color='black', linewidth=2.5, label='Ground Truth', zorder=3)

    # 2. LSTM (灰色背景)
    if 'LSTM' in preds:
        ax1.plot(x, get_seq(preds['LSTM']), color='gray', ls=':', lw=1.5, label='LSTM', zorder=2)

    # 3. AGCRN (绿色虚线 - 强对比)
    if 'AGCRN' in preds:
        ax1.plot(x, get_seq(preds['AGCRN']), color='#2ca02c', ls='--', lw=2.0, label='AGCRN', zorder=4)

    # 4. STAEformer (橙色点划线 - 消融对比)
    if 'STAEformer' in preds:
        ax1.plot(x, get_seq(preds['STAEformer']), color='#ff7f0e', ls='-.', lw=2.0, label='STAEformer', zorder=5)

    # 5. E-STAEformer (红色实线 - 主角，最粗，最上层)
    if 'E-STAEformer' in preds:
        ax1.plot(x, get_seq(preds['E-STAEformer']), color='#d62728', ls='-', lw=3.0, label='E-STAEformer (Ours)', zorder=10)

    # --- 装饰与排版 ---
    ax1.set_xlabel('Time Steps (15-min)', fontweight='bold')
    ax1.set_ylabel('Traffic Flow', fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.set_xlim(0, WINDOW_SIZE-1)

    # === 【关键点2】图例放进图内左上角 ===
    # 合并双轴图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    
    # 自定义排序：让 Ours 排第一，Truth 排第二，雨量排第三
    priority = {'E-STAEformer (Ours)':0, 'Ground Truth':1, 'Precipitation':2, 'STAEformer':3, 'AGCRN':4, 'LSTM':5}
    # 组合并排序
    combined = sorted(zip(lines1+lines2, labels1+labels2), key=lambda x: priority.get(x[1], 99))
    
    # 生成最终图例：分2列，背景半透明
    ax1.legend([x[0] for x in combined], [x[1] for x in combined], 
               loc='upper left', ncol=2, frameon=True, fontsize=11, framealpha=0.9)

    # === 【关键点3】标题位置优化 ===
    plt.title('Traffic Forecasting Performance under Rainfall Event', fontsize=16, pad=15)
    
    plt.tight_layout()
    save_path = 'Case_Study_Final_Fix.png'
    plt.savefig(save_path, dpi=300)
    print(f"🎉 完美版图片已保存为: {save_path}")

if __name__ == "__main__":
    load_and_plot()
