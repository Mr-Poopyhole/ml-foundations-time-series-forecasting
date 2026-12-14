import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from D_i import collect_sample_errors
from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)

def compute_window_features(X_windows):
    """根据输入窗口 X 计算三个统计量"""
    anchor = X_windows[:, -1]
    local_level = np.mean(X_windows, axis=1)
    local_std = np.std(X_windows, axis=1)
    input_deviation = anchor - local_level
    return local_level, local_std, input_deviation

def block_bootstrap_indices(n_samples, block_size, n_bootstraps):
    """
    生成 Block Bootstrap 的索引
    返回 shape: (n_bootstraps, n_samples)
    """
    n_blocks = int(np.ceil(n_samples / block_size))
    # 每个 block 可能的起始点
    max_start = n_samples - block_size
    
    boot_indices = np.zeros((n_bootstraps, n_samples), dtype=int)
    
    for i in range(n_bootstraps):
        # 随机选择起始点生成连续的 block
        starts = np.random.randint(0, max_start + 1, size=n_blocks)
        # 展开成索引
        blocks = [np.arange(s, s + block_size) for s in starts]
        idx = np.concatenate(blocks)[:n_samples] # 截断多余的部分
        boot_indices[i] = idx
        
    return boot_indices

def analyze_statistical_stability(X_windows, sample_errors, split="val", target_alpha=1.00, n_bootstraps=2000, block_size=24):
    """
    使用 Block Bootstrap 验证特征与 d_i 相关性的统计稳定性。
    """
    # 1. 计算原始 d_i 和 特征
    mae_abs = sample_errors[target_alpha]["absolute"]
    mae_delta = sample_errors[target_alpha]["delta"]
    d_i = mae_abs - mae_delta
    
    level, std, dev = compute_window_features(X_windows)
    
    features_dict = {
        "Local Level": level,
        "Local Std": std,
        "Input Deviation": dev
    }
    
    n_samples = len(d_i)
    
    # 2. 计算原始 Spearman rho (Original rho)
    original_rhos = {}
    for name, feat_data in features_dict.items():
        rho, _ = stats.spearmanr(feat_data, d_i)
        original_rhos[name] = rho
        
    # 3. Block Bootstrap 重采样
    print(f"[{split.upper()}] 正在进行 Block Bootstrap (n={n_bootstraps}, block_size={block_size})...")
    boot_indices = block_bootstrap_indices(n_samples, block_size, n_bootstraps)
    
    bootstrap_rhos = {name: [] for name in features_dict.keys()}
    
    for i in range(n_bootstraps):
        idx = boot_indices[i]
        d_i_boot = d_i[idx]
        
        for name, feat_data in features_dict.items():
            feat_boot = feat_data[idx]
            # 忽略常数列导致的 nan 警告
            with np.errstate(all='ignore'): 
                rho, _ = stats.spearmanr(feat_boot, d_i_boot)
            bootstrap_rhos[name].append(rho)
            
    # 4. 计算 95% 置信区间
    results = []
    for name in features_dict.keys():
        rhos = np.array(bootstrap_rhos[name])
        # 剔除可能产生的 nan (例如重采样后特征全相同)
        rhos = rhos[~np.isnan(rhos)] 
        
        lower = np.percentile(rhos, 2.5)
        upper = np.percentile(rhos, 97.5)
        
        results.append({
            "Split": split.capitalize(),
            "Feature": name,
            "Original rho": f"{original_rhos[name]:+.3f}",
            "95% CI": f"[{lower:+.3f}, {upper:+.3f}]"
        })
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    all_results = []
    
    for split in ["val", "test"]:
        # 获取误差数据
        sample_errors, _, _ = collect_sample_errors(split=split)
    
        # 获取 X_windows
        CURRENT_DIR = Path(__file__).resolve().parent
        DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
        lookback = 168; horizon = 24
        df = load_dataset(DATA_PATH, "date")
        train_end, val_end, test_end = get_split_boundaries(len(df))
        _, val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
        
        values = df["OT"].to_numpy()
        if split == "val":
            X_eval, _ = make_windows(values, val_starts, lookback, horizon)
        else:
            X_eval, _ = make_windows(values, test_starts, lookback, horizon)
            
        # 运行 Block Bootstrap 分析 (block_size 默认设为 horizon，保证包含一个完整预测周期)
        df_res = analyze_statistical_stability(
            X_eval, sample_errors, split=split, 
            n_bootstraps=2000, block_size=24 
        )
        all_results.append(df_res)

    # 整合结果并输出表格
    final_table = pd.concat(all_results, ignore_index=True)
    print("\n" + "="*70)
    print("=== 统计稳定性验证结果 (Block Bootstrap) ===")
    print("="*70)
    print(final_table.to_string(index=False))