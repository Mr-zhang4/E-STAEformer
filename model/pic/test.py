import numpy as np
import matplotlib.pyplot as plt
import os

# ================= 配置区域 =================
# 你的数据文件路径
DATA_PATH = "../data/MTD/data.npz"  # 原始数据路径
# 模型预测结果文件 (如果没有跑某个模型，可以注释掉对应的行)
MODEL_FILES = {
    'LSTM': 'lstm.npz',
    'AGCRN': 'agcrn.npz',
    'STAEformer': 'STA.npz',
    'E-STAEformer': 'E-STA.npz'  # Ours
}

# 画图设置
PLOT_NODE_ID = 100         # 选择一个受影响明显的节点 (如果不满意可以换 100, 250, 300 试试)
FUTURE_STEP = 0            # 预测未来第几步的效果? (0表示未来15分钟, 11表示未来3小时)
# 注意：Case Study 通常画一条"时间序列曲线"，即固定预测步长，看连续时间的变化
# 或者画"多步预测曲线"，即看某个时刻对未来的预测。
# 这里我们采用：连续时间的流量变化曲线 (所有模型都取未来第1步或第3步的预测值连成线)

# ===========================================

def load_data():
    print("正在加载数据...")
    
    # 1. 加载主模型数据 (作为基准)
    if not os.path.exists(MODEL_FILES['E-STAEformer']):
        print(f"❌ 错误：找不到主模型文件 {MODEL_FILES['E-STAEformer']}，无法定位测试集。")
        return None, None, None
        
    main_data = np.load(MODEL_FILES['E-STAEformer'])
    truth = main_data['truth']  # Shape: (Test_Size, 12, N, 1)
    
    # 2. 加载原始降雨数据，并对齐测试集
    # 假设测试集是按顺序切分的最后一部分
    try:
        raw_data = np.load(DATA_PATH)['data'] # (Total_Time, N, 6)
    except:
        raw_data = np.load(DATA_PATH)
        
    test_len = truth.shape[0]
    # 取原始数据的最后 test_len 长度作为测试集的降雨数据
    rain_test = raw_data[-test_len:, :, 5] # Shape: (Test_Size, N)
    
    # 3. 加载所有模型的预测结果
    preds = {}
    for name, path in MODEL_FILES.items():
        if os.path.exists(path):
            print(f"Loading {name}...")
            d = np.load(path)
            # 兼容保存格式 (有的可能是 'prediction', 有的可能是 'arr_0')
            if 'prediction' in d:
                preds[name] = d['prediction']
            else:
                preds[name] = d['arr_0'] # 容错
        else:
            print(f"⚠️ 跳过 {name} (文件不存在)")
            
    return rain_test, truth, preds

def find_rainy_period(rain_data, node_id, window=48):
    """自动寻找该节点雨下得最大的时间窗口"""
    # rain_data shape: (Test_Size, N)
    node_rain = rain_data[:, node_id]
    
    # 简单滑动窗口找最大雨量和
    max_rain = -1
    best_start = 0
    
    # 遍历寻找 (步长设大一点加速)
    for t in range(0, len(node_rain) - window, 24):
        current_rain = np.sum(node_rain[t:t+window])
        if current_rain > max_rain:
            max_rain = current_rain
            best_start = t
            
    return best_start

def plot_comparison(rain, truth, preds, start_idx, node_id, window=96):
    """
    画图函数
    window=96 表示画 24小时的数据 (假设15分钟一步)
    """
    end_idx = start_idx + window
    
    # 准备 x 轴
    x_axis = np.arange(window)
    
    # 提取该时间段的数据
    # 注意：我们取 step=0 (未来15分钟预测) 连起来作为流量曲线
    # 或者是 step=2 (未来45分钟) 看模型的中期预测能力
    step = 0
    if truth.ndim == 4:
        y_true = truth[start_idx:end_idx, step, node_id, 0]
    else:
        y_true = truth[start_idx:end_idx, step, node_id]
    y_rain = rain[start_idx:end_idx, node_id]
    
    # 设置字体
    plt.style.use('default')
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 14
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    # --- 1. 画降雨 (右轴, 柱状图) ---
    ax2 = ax1.twinx()
    ax2.bar(x_axis, y_rain, color='#1f77b4', alpha=0.15, width=1.0, label='Precipitation')
    ax2.set_ylabel('Precipitation (mm)', color='#1f77b4', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#1f77b4')
    ax2.set_ylim(0, max(y_rain)*3.0) # 让雨量条只占底部，不遮挡曲线
    
    # --- 2. 画流量 (左轴, 折线图) ---
    # Ground Truth
    ax1.plot(x_axis, y_true, color='black', linewidth=2.5, label='Ground Truth')
    
    # 定义颜色和线型，区分不同模型
    styles = {
        'LSTM':         {'color': 'grey',    'ls': ':',  'lw': 1.5},
        'AGCRN':        {'color': 'green',   'ls': '--', 'lw': 1.5},
        'STAEformer':   {'color': 'orange',  'ls': '-.', 'lw': 2.0},
        'E-STAEformer': {'color': '#d62728', 'ls': '-',  'lw': 2.5} # 红色实线，最显眼
    }
    
    # 画模型预测
    for name, y_pred_all in preds.items():
        if name not in styles: continue
        # 提取对应时间段、节点、步长的预测值
        if y_pred_all.ndim == 4:
            y_p = y_pred_all[start_idx:end_idx, step, node_id, 0]
        else:
            y_p = y_pred_all[start_idx:end_idx, step, node_id]
        
        s = styles[name]
        ax1.plot(x_axis, y_p, color=s['color'], linestyle=s['ls'], linewidth=s['lw'], label=name)
    
    ax1.set_xlabel('Time Steps (15-min)', fontweight='bold')
    ax1.set_ylabel('Traffic Flow', fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # --- 合并图例 ---
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    # 把 E-STAEformer 放在第一个或者显眼的位置
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', 
               bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False)
    
    plt.title(f'Case Study: Multi-Model Comparison under Rainfall', pad=30)
    plt.tight_layout()
    
    save_path = 'Case_Study_All_Models.png'
    plt.savefig(save_path, dpi=300)
    print(f"✅ 画图完成！图片已保存为: {save_path}")
    plt.show()

if __name__ == "__main__":
    # 1. 加载
    rain, truth, preds = load_data()
    
    if truth is not None:
        # 2. 自动寻找下雨案例
        print("正在寻找最佳下雨案例...")
        start_idx = find_rainy_period(rain, PLOT_NODE_ID)
        print(f"锁定时间起点: {start_idx}, 节点: {PLOT_NODE_ID}")
        
        # 3. 画图
        plot_comparison(rain, truth, preds, start_idx, PLOT_NODE_ID)
