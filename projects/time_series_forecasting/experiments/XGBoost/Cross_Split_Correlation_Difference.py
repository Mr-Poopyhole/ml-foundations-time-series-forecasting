import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from D_i import collect_sample_errors
from time_series_forecasting.data import (
    load_dataset, get_split_boundaries, get_split_starts, make_windows
)

def compute_window_features(X_windows):
    anchor = X_windows[:, -1]
    local_level = np.mean(X_windows, axis=1)
    local_std = np.std(X_windows, axis=1)
    input_deviation = anchor - local_level
    return local_level, local_std, input_deviation

def block_bootstrap_indices(n_samples, block_size, n_bootstraps):
    n_blocks = int(np.ceil(n_samples / block_size))
    max_start = n_samples - block_size
    boot_indices = np.zeros((n_bootstraps, n_samples), dtype=int)
    for i in range(n_bootstraps):
        starts = np.random.randint(0, max_start + 1, size=n_blocks)
        blocks = [np.arange(s, s + block_size) for s in starts]
        idx = np.concatenate(blocks)[:n_samples]
        boot_indices[i] = idx
    return boot_indices

# 提取 Val 和 Test 数据的通用函数
def get_split_data(split, current_dir):
    sample_errors, _, _ = collect_sample_errors(split=split)
    DATA_PATH = current_dir.parent.parent / "data" / "raw" / "ETTh1.csv"
    lookback, horizon = 168, 24
    df = load_dataset(DATA_PATH, "date")
    train_end, val_end, test_end = get_split_boundaries(len(df))
    _, val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    values = df["OT"].to_numpy()
    
    starts = val_starts if split == "val" else test_starts
    X_eval, _ = make_windows(values, starts, lookback, horizon)
    
    mae_abs = sample_errors[1.00]["absolute"]
    mae_delta = sample_errors[1.00]["delta"]
    d_i = mae_abs - mae_delta
    
    level, std, dev = compute_window_features(X_eval)
    features = {"Local Level": level, "Local Std": std, "Input Deviation": dev}
    return d_i, features

def run_cross_split_difference():
    CURRENT_DIR = Path(__file__).resolve().parent
    
    # 1. 提取数据
    d_val, feats_val = get_split_data("val", CURRENT_DIR)
    d_test, feats_test = get_split_data("test", CURRENT_DIR)
    
    n_bootstraps = 2000
    block_size = 24 # 建议使用 horizon 或者 24/48 等能覆盖一个周期的块长
    
    print("正在生成 Val 和 Test 的 Block Bootstrap 索引...")
    idx_val = block_bootstrap_indices(len(d_val), block_size, n_bootstraps)
    idx_test = block_bootstrap_indices(len(d_test), block_size, n_bootstraps)
    
    results = []
    
    for feat_name in feats_val.keys():
        # 计算原始 rho
        rho_val_orig, _ = stats.spearmanr(feats_val[feat_name], d_val)
        rho_test_orig, _ = stats.spearmanr(feats_test[feat_name], d_test)
        delta_rho_orig = rho_val_orig - rho_test_orig
        
        boot_deltas = []
        
        # 2. 分别对 Val 和 Test 进行 2000 次 Bootstrap
        for i in range(n_bootstraps):
            # Val 采样
            iv = idx_val[i]
            with np.errstate(all='ignore'):
                rho_v, _ = stats.spearmanr(feats_val[feat_name][iv], d_val[iv])
            
            # Test 采样
            it = idx_test[i]
            with np.errstate(all='ignore'):
                rho_t, _ = stats.spearmanr(feats_test[feat_name][it], d_test[it])
            
            # 3. 计算差值
            if not np.isnan(rho_v) and not np.isnan(rho_t):
                boot_deltas.append(rho_v - rho_t)
                
        # 4. 得到 95% CI
        boot_deltas = np.array(boot_deltas)
        lower = np.percentile(boot_deltas, 2.5)
        upper = np.percentile(boot_deltas, 97.5)
        
        results.append({
            "Feature": feat_name,
            "ρ Val": f"{rho_val_orig:+.3f}",
            "ρ Test": f"{rho_test_orig:+.3f}",
            "Δρ": f"{delta_rho_orig:+.3f}",
            "95% CI": f"[{lower:+.3f}, {upper:+.3f}]"
        })

    # 输出最终表格
    df_res = pd.DataFrame(results)
    print("\n" + "="*75)
    print("=== Cross-Split Correlation Difference (Δρ) ===")
    print("="*75)
    print(df_res.to_string(index=False))

if __name__ == "__main__":
    run_cross_split_difference()