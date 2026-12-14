import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from statsmodels.stats.multitest import multipletests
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
        boot_indices[i] = np.concatenate(blocks)[:n_samples]
    return boot_indices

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
    
    d_i = sample_errors[1.00]["absolute"] - sample_errors[1.00]["delta"]
    level, std, dev = compute_window_features(X_eval)
    features = {"Local Level": level, "Local Std": std, "Input Deviation": dev}
    return d_i, features

def run_cross_split_difference_with_robustness():
    CURRENT_DIR = Path(__file__).resolve().parent
    d_val, feats_val = get_split_data("val", CURRENT_DIR)
    d_test, feats_test = get_split_data("test", CURRENT_DIR)
    
    n_bootstraps = 2000
    # 定义需要测试的 Block Length 集合
    block_lengths = [96, 192, 384] 
    
    all_results = []

    for L in block_lengths:
        print(f"\n正在计算 Block Length = {L} 的 Bootstrap 结果...")
        idx_val = block_bootstrap_indices(len(d_val), L, n_bootstraps)
        idx_test = block_bootstrap_indices(len(d_test), L, n_bootstraps)
        
        # 临时存储此 L 下的原始 p-value 以供 Holm 校正使用
        raw_pvals = []
        temp_results = []
        
        for feat_name in feats_val.keys():
            rho_val_orig, _ = stats.spearmanr(feats_val[feat_name], d_val)
            rho_test_orig, _ = stats.spearmanr(feats_test[feat_name], d_test)
            delta_rho_orig = rho_val_orig - rho_test_orig
            
            boot_deltas = []
            for i in range(n_bootstraps):
                iv, it = idx_val[i], idx_test[i]
                with np.errstate(all='ignore'):
                    rho_v, _ = stats.spearmanr(feats_val[feat_name][iv], d_val[iv])
                    rho_t, _ = stats.spearmanr(feats_test[feat_name][it], d_test[it])
                if not np.isnan(rho_v) and not np.isnan(rho_t):
                    boot_deltas.append(rho_v - rho_t)
                    
            boot_deltas = np.array(boot_deltas)
            lower = np.percentile(boot_deltas, 2.5)
            upper = np.percentile(boot_deltas, 97.5)
            
            # 近似计算双侧 p-value (基于 Bootstrap 分布)
            # 若 Δρ 原本为正，我们看有多少次重采样小于 0；反之亦然。
            p_val = 2 * min(np.mean(boot_deltas <= 0), np.mean(boot_deltas >= 0))
            p_val = min(p_val, 1.0) # 限制最大值为 1
            
            raw_pvals.append(p_val)
            temp_results.append({
                "Block L": L,
                "Feature": feat_name,
                "Δρ": delta_rho_orig,
                "95% CI": f"[{lower:+.3f}, {upper:+.3f}]",
                "Raw p-value": p_val
            })
            
        # 对三个特征进行 Holm 校正
        reject, pvals_corrected, _, _ = multipletests(raw_pvals, alpha=0.05, method='holm')
        
        for i, res in enumerate(temp_results):
            res["Holm p-value"] = pvals_corrected[i]
            res["Sig (Holm)"] = "Yes" if reject[i] else "No"
            all_results.append(res)

    # 输出最终结果表
    df_final = pd.DataFrame(all_results)
    
    # 格式化打印
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    df_final["Δρ"] = df_final["Δρ"].map("{:+.3f}".format)
    df_final["Raw p-value"] = df_final["Raw p-value"].map("{:.4f}".format)
    df_final["Holm p-value"] = df_final["Holm p-value"].map("{:.4f}".format)
    
    print("\n" + "="*90)
    print("=== 稳健性检验：Cross-Split Correlation Difference (不同 Block Length) ===")
    print("="*90)
    print(df_final.to_string(index=False))

if __name__ == "__main__":
    run_cross_split_difference_with_robustness()