# 实验阶段

## 1. EDA

## 2. Baseline
  ### - Last Value
  ### - Seasonal Naive

## 3. ML建模
### - LinearRegression
### - XGBoost
 
## 4. DL建模
### - LSTM
### - Transform



# EDA阶段

## Task 1.1 — 数据完整性与原始序列分析

### 实验目的

验证数据是否具有连续、规则的时间索引，观察 OT 的整体变化特征。

### 实验方法

- 解析 date 为时间戳。
- 根据起止时间和小时频率计算理论观测数量。
- 检查缺失、重复时间戳及相邻时间戳的间隔。
- 绘制完整 OT 时间序列。

### 实验结果

| 检查项 | 实际结果 |
| --- | ---: |
| 原始数据行数 | 17,420 |
| 理论时间戳数量 | 17,420 |
| 缺失时间戳 | 0 |
| 重复时间戳 | 0 |
| 观测间隔 | 1 小时 |
| 不同时间间隔数量 | 1 |

### 观察与结论

- 2016 年夏季 OT 峰值超过 40，2017 年夏季峰值明显降低，2018 年初整体温度处于更低水平。
- 夏季相对较高、冬季相对较低，提示数据可能包含年度季节性，但约两年的样本不足以确认其稳定性。
- 不同时间段的数值水平存在明显差异，后续需考虑分布变化及模型的样本外泛化能力。
建模启发： 保持原始时间顺序；规则的小时级采样允许将 24、168 等固定滞后解释为一天、一周。


 ## Task 1.2 — 滚动均值（Rolling Mean）

### 实验目的

研究不同窗口长度对短期波动、长期变化及时间滞后的影响。

### 实验方法

计算后向滚动均值：
\[
\bar{x}_t^{(w)}=\frac{1}{w}\sum_{i=0}^{w-1}x_{t-i}
\]
选择窗口 w = 24, 168, 720，将结果与原始 OT 绘制在同一坐标系中。

### 核心操作：

for w in (24, 168, 720):
    rolling_mean = ot.rolling(window=w).mean()
    # 与原始序列对比可视化

### 实验结果

| 窗口 | 对应时间尺度 | 观察结果 |
| ---: | --- | --- |
| 24 | 1 天 | 能跟随较多短期变化 |
| 168 | 1 周 | 曲线更平滑，局部波动减弱 |
| 720 | 30 天 | 低频变化更突出，响应相对滞后 |

### 分析

- 滚动均值具有低通滤波效果，较长窗口能削弱高频成分，但也会压缩局部信息。对于线性趋势，后向移动平均对应的时间滞后为 $(w-1)/2$ 个采样间隔；720 小时窗口对应约 15 天。实际序列中峰值的滞后不一定等于这一数值。

- 滚动均值不能严格区分趋势、季节性与残差，因此后续引入 STL 分解。

- 建模启发： 历史窗口内的滚动统计量可以作为候选特征，但应通过消融实验判断其价值；窗口越长不等于预测越准确。禁止用包含预测起点之后数据的居中滚动统计量作为特征。


 ## Task 1.3 — 滚动标准差与平稳性初探

### 实验目的

研究局部波动强度是否随时间变化，并初步判断序列的统计性质。

## 实验方法

使用 168 小时滚动窗口计算样本标准差：
\[
s_t^{(w)}=\sqrt{\frac{1}{w-1}\sum_{i=0}^{w-1}(x_{t-i}-\bar{x}_t^{(w)})^2}
\]
rolling_std = ot.rolling(window=168).std()

### 实验结果与分析

- 2016 年末出现较明显的滚动标准差峰值；2017 年末至 2018 年初局部波动相对较小。
- 不同时间段的局部波动强度不同。
- 滚动均值和滚动标准差未呈现稳定、明显的同步变化。
- 滚动统计量的变化提示可能存在非平稳性或时变波动，但有限样本的滚动统计量本身也会随机变化，因此不能仅凭图像证明总体均值或方差不恒定。
弱平稳性要求均值和方差不随时间变化，自协方差仅取决于滞后：
\[
\mathbb{E}[X_t]=\mu,\qquad
\operatorname{Var}(X_t)=\sigma^2,\qquad
\operatorname{Cov}(X_t,X_{t-k})=\gamma(k)
\]
- 关键认识： 波动强度变化与周期性是不同的概念。周期振幅可以随时间改变，而周期仍然存在。

- 建模启发： 关注不同时间段的误差与泛化表现，不应假设所有时期的数据分布完全一致。


## Task 1.4 — 自相关函数（ACF）

### 实验目的

研究 OT 的时间依赖关系，并识别可能的周期结构。

对于弱平稳序列，自相关函数为：
\[
\rho(k)=\frac{\operatorname{Cov}(X_t,X_{t-k})}
{\operatorname{Var}(X_t)}
\]

### 实验方法

分别绘制原始 OT 和一阶差分序列的 ACF，最大滞后阶数为 336（14 天）。
\[
\Delta X_t=X_t-X_{t-1}
\]
from statsmodels.graphics.tsaplots import plot_acf

plot_acf(ot, lags=336)
ot_diff = ot.diff().dropna()
plot_acf(ot_diff, lags=336)

### 实验结果

| 特征 | 原始 OT | 一阶差分 OT |
| --- | --- | --- |
| 整体自相关水平 | 较高 | 明显降低，多数非零滞后接近 0 |
| 衰减特征 | 整体缓慢衰减 | 低频持续性明显减弱 |
| Lag=336 | 约 0.82 | 出现日周期对应的局部峰值 |
| Lag=24、48、72… | 峰值叠加于高相关背景 | 重复出现较明显的正相关峰值 |
| Lag=24 | 较高 | 约 0.16 |


### 分析与结论

- 原始 OT 具有较强持续性。较长滞后的高自相关可能来自趋势或低频变化，不代表远期历史一定具有额外预测价值。
- 一阶差分将研究对象从油温水平变为相邻一小时的油温变化量，削弱了长期水平变化产生的相关性。
- 差分 ACF 在 24 的整数倍滞后处反复出现峰值，为日周期相关结构提供了较强的探索性证据。
- Lag=168 也是 24 的整数倍，仅凭该处峰值不能确认存在独立周周期。
- 建模启发： 将 Last Value 与周期为 24 小时的 Seasonal Naive 作为基准；在后续实验中比较 24、48、168、336 小时等输入窗口，以及历史同一时刻的特征是否有增益。


## Task 1.5 — 偏自相关函数（PACF）

### 实验目的

区分总体滞后相关性与控制中间滞后变量后的额外线性关联，为 AR 模型选择和特征工程提供依据。

### 实验方法

对一阶差分后的 OT 进行 ACF / PACF 对比，建议使用相同的最大滞后阶数 72。PACF 的候选估计方法为 Yule-Walker MLE（method="ywm"）。

### 理论与实验学习结论

| 模型 | ACF 的典型表现 | PACF 的典型表现 |
| --- | --- | --- |
| AR(p) | 拖尾 | p 阶后截尾 |
| MA(q) | q 阶后截尾 | 拖尾 |
| ARMA(p,q) | 通常拖尾 | 通常拖尾 |


上述形态是满足相应条件的理想模型的理论特征，不是对真实序列的确定性判据。
- ACF(24) 较高可能包含中间 23 个滞后变量解释的关联。
- PACF(24) 衡量控制 Lag=1 至 Lag=23 后剩余的线性关联，而不是因果效应。
- 若平稳序列的 PACF 在 Lag=1、2 显著、之后近似截尾，可以将 AR(2) 作为候选模型。
- 若差分序列的 PACF(24) 显著，可以尝试使用昨日对应时段的差分值作为特征，但仍需用样本外预测误差验证其价值。
已完成 PACF 原理与思考题分析。未获得差分序列 PACF 图或完整数值输出，故不在此断言 OT 的具体 AR 阶数；STL 残差的实际 PACF 结果见 Task 1.7。


## Task 1.6 — ADF 单位根检验

### 实验目的

进一步检验原始序列和差分序列的单位根性质，避免仅凭 ACF 或滚动统计图判断平稳性。

### 实验设置

from statsmodels.tsa.stattools import adfuller

adfuller(ot, regression="c", autolag="AIC")
adfuller(ot.diff().dropna(), regression="c", autolag="AIC")
- 原假设 $H_0$：序列存在单位根。
- 备择假设 $H_1$：序列不存在单位根（在所设定的模型与确定性项条件下）。
- 显著性水平：$\alpha=0.05$。
- 回归项：包含常数项（c）。
- 滞后阶数选择：AIC。

### 实验结果

| 指标 | 原始 OT | 一阶差分 OT |
| --- | ---: | ---: |
| ADF Statistic | -3.487964 | -26.383420 |
| p-value | 0.008302 | 0.000000（显示精度） |
| Used Lags | 44 | 44 |
| Observations | 17,375 | 17,374 |
| 5% 水平的检验决策 | 拒绝单位根原假设 | 拒绝单位根原假设 |


差分序列 p-value 显示为 0.000000，并不表示数学上严格等于零。

### 分析与结论

- 两种序列在 5% 显著性水平下均拒绝单位根原假设，差分序列提供了更强的反对单位根的统计证据。

- 原始序列 ACF 缓慢衰减与 ADF 拒绝单位根不矛盾。例如，平稳 AR(1) 过程 $X_t=0.99X_{t-1}+\varepsilon_t$ 的理论 ACF 为 $\rho(k)=0.99^k$，同样具有缓慢衰减特征。

- ADF 检验只针对给定设定下的单位根问题，不能证明数据满足弱平稳性的全部条件，也不能排除确定性趋势、季节性、时变方差或结构变化。

- 建模启发： 不因差分后的 ADF 统计量更负就认定必须差分。保留原始水平预测作为对照，在后续实验中检验差分或相对变化量预测是否真正改善泛化。


## Task 1.7 — STL 分解与残差分析

### 实验目的

将 OT 分离为趋势、季节性及残差成分，研究日周期的稳定性与残差中的剩余时间依赖。

### 实验设置

STL（Seasonal-Trend decomposition using LOESS）采用加性分解：
\[
X_t=T_t+S_t+R_t
\]
from statsmodels.tsa.seasonal import STL

result = STL(ot, period=24, robust=True).fit()
- period=24：日周期假设，与差分 ACF 的重复峰值对应。
- robust=True：通过稳健拟合降低部分异常观测的影响。
- 对趋势、季节及残差绘图；放大最初连续 168 小时的 Seasonal 成分。
- 对残差绘制 ACF / PACF，实际提交图覆盖 Lag=0 至 40。

### 实验结果

#### Trend
- STL 趋势与 720 小时滚动均值在整体变化方向上较为一致，但短期起伏更多。
- 局部回归能够更灵活地适应局部变化，且通常使用当前时刻两侧的信息，因此没有后向滚动均值那样固定的相位滞后。
- Trend 的平滑尺度由分解参数决定，不应直接将其视为唯一真实的长期趋势。
#### Seasonal
- 季节成分围绕零上下波动，不同时期的振幅存在变化。
- 最初七天的 Seasonal 局部图中，各天的曲线形态并非完全重复。
- 与差分 ACF 结合，结果支持存在日周期相关性，但不足以证明日周期形态固定不变。
- 周期振幅变化可能与季节、负载或运行状态有关，具体原因尚未验证。
#### Residual
- 残差大致围绕零波动，存在局部尖峰，且不同时间段的波动强度有差异。

残差 ACF 的图像近似读数：
| Lag（小时） | ACF |
| ---: | ---: |
| 1 | 0.91 |
| 2 | 0.85 |
| 5 | 0.71 |
| 12 | 0.51 |
| 24 | 0.34 |
| 40 | 0.09 |

残差 PACF 在 Lag=1 处约为 0.91，Lag=2 约为 0.11，Lag=3 约为 0.06，后续多数滞后值接近零，但并非都严格不显著。

### 分析与结论
- STL 残差仍有明显短期自相关，不能视为白噪声。
- 在目前展示的 40 阶范围内，残差 ACF 呈较平滑的衰减，Lag=24 处虽仍为正，但没有像差分 ACF 那样突出的日周期峰值。
- 残差形态提示存在 AR 型短期依赖，可考虑 AR(1) 作为简单候选，并比较更高阶模型；不能直接认定残差服从纯 AR(1)。
- STL 的目标是分解所设定的趋势和周期成分，并不保证残差完全无结构。
- 建模启发： 可进一步研究分解式预测、短期残差建模，以及利用时间变化量或历史水平的不同预测策略。

***数据泄漏警告： 完整时间序列上的 STL 分解仅用于 EDA。由于局部平滑可能利用未来观测，不得将全序列分解得到的 Trend、Seasonal、Residual 直接作为后续预测特征。若使用分解式模型，须确保每个预测起点只依赖当时可获得的历史信息。***


## 阶段总结与研究假设

| EDA 发现 | 后续建模假设 | 验证方式 |
| --- | --- | --- |
| 原始序列具有强持续性 | 最近观测对短期预测有价值 | Last Value baseline |
| 差分序列有 24 小时重复峰值 | 历史日周期信息可能改善预测 | Seasonal Naive baseline；加入/去掉日周期特征 |
| 较长滞后与长期水平变化有关 | 更长输入窗口未必带来额外收益 | 固定预测长度，对比不同 Lookback |
| 不同时期的水平及波动强度不同 | 模型可能受时间分布变化影响 | 按时间留出验证集与测试集，分时段分析误差 |
| 原始与差分均拒绝单位根 | 差分并不是建模的必然要求 | 原始水平预测与变化量预测对比 |
| STL 残差保留短期依赖 | 剩余结构可能具有预测价值 | AR 候选模型或无泄漏的分解式预测实验 |


## 后续阶段的初始预测协议

在结束 EDA 后，确定以下初始配置：

| 参数 | 初始选择 |
| --- | --- |
| 预测目标 | OT |
| 任务类型 | 单变量、多步预测 |
| Lookback | 168 小时（7 天） |
| Horizon | 24 小时（1 天） |
| 数据划分 | 按时间顺序 70% / 15% / 15% |
| 评价指标 | MAE、RMSE（原始数值尺度） |
| 基准模型 | Last Value、Seasonal Naive（周期 24） |


设 $t$ 为最后一个已观测时刻，构造：
\[
X_t=[x_{t-167},\ldots,x_t],\qquad
Y_t=[x_{t+1},\ldots,x_{t+24}]
\]

# Baseline构造

Baseline 的主要作用是建立简单、可靠的性能参考，判断后续复杂模型是否真正学到了有价值的时间序列规律。

本阶段实现了：

1. Last Value Baseline
2. Seasonal Naive Baseline

## Task 2.1 — Last Value Baseline

### 实验目标

建立最简单的持续性预测基准，研究 OT 序列的短期持续性。

### 实验设置

假设未来 24 小时的 OT 均等于最后一个已观测值。

\[
\hat y_{t+h}=y_t,\qquad h=1,\ldots,24
\]

对于每个输入窗口：

\[
X_t=[y_{t-167},\ldots,y_t]
\]

取最后一个值：

\[
a_t=y_t
\]

并重复 24 次：

\[
\hat Y_t=[a_t,a_t,\ldots,a_t]
\]

### 实验实现

使用 NumPy 实现：

```python
last_value = X[:, -1:]

pred = np.repeat(
    last_value,
    HORIZON,
    axis=1
)
```

输出形状：

\[
(B,24)
\]

### 实验结果

- OT 序列具有较强的短期持续性。
- 相邻时刻的 OT 通常变化较缓慢。
- 最后一个观测值可以作为具有竞争力的预测参考。

### 分析与结论

- 如果 Last Value 已经具有较好的预测性能，说明当前预测任务中存在较强的局部持续性。

- 后续复杂模型必须证明自己能够提取超越简单持续性假设的信息。

---

## Task 2.2 — Seasonal Naive Baseline

### 实验目标

结合 EDA 阶段发现的日周期结构，建立基于历史周期复制的预测基准。

### 实验设置

设定季节周期：

\[
S=24
\]

使用输入窗口最后一个完整周期作为未来预测的参考。

\[
\hat y_{t+h}=y_{t+h-S}
\]

对于当前：

\[
HORIZON=S=24
\]

因此，未来 24 小时直接对应过去 24 小时的观测值。

### 实验实现

```python
last_season = X[:, -season_length:]

repeats = HORIZON // season_length + 1

pred = np.tile(
    last_season,
    (1, repeats)
)[:, :HORIZON]
```

当预测长度超过季节长度时，循环复制历史周期并截取需要的预测长度。

### 实验结果

- EDA 中差分序列的 ACF 在 Lag=24、48、72 等位置出现周期性相关峰值。
- STL 分解也显示出明显的日内季节成分。
- Seasonal Naive 提供了一个能够利用日周期结构的简单参考。

### 分析与结论

Seasonal Naive 并不一定优于 Last Value。

虽然序列存在日周期，但 OT 本身变化缓慢，相邻时刻的观测值有时比相隔 24 小时的观测值更加接近。

因此，存在周期结构并不意味着简单复制周期一定是最佳预测策略。

### 注意事项

- Anchor 来自输入窗口，不使用未来目标数据。
- 当前 `HORIZON=24`，恰好对应一个完整日周期。
- 如果未来修改 Horizon，需要注意周期复制和截取逻辑。

---

## 阶段总结

历史实验记录中的指标：

| Model | MAE ↓ | RMSE ↓ |
|---|---:|---:|
| Last Value | 1.2701 | 1.6883 |
| Seasonal Naive | 1.5888 | 2.0185 |

Last Value 和 Seasonal Naive 都能够提供有效的性能参考。

后续模型不仅需要优于简单基准，还需要在统一的数据划分和预测协议下进行公平比较。

---


# ML建模

本阶段完成：
- Linear Regerssion
- XGBoost

## Task 3.1 — Linear Regression

### 实验目的

研究历史 OT 序列与未来 24 小时 OT 之间的线性映射关系，建立传统机器学习模型的基础参考。

重点关注：

- 多步预测的实现方式。
- 历史不同时间位置对预测结果的贡献。
- 模型在验证集分布变化下的表现。

### 实验设置 — 多输出线性预测

采用 Direct Multi-step Forecasting。

输入：

\[
X\in\mathbb R^{N\times168}
\]

输出：

\[
Y\in\mathbb R^{N\times24}
\]

建立多输出线性映射：

\[
\hat Y=XW+b
\]

其中：

\[
W\in\mathbb R^{168\times24}
\]

\[
b\in\mathbb R^{24}
\]

每个预测步长都有一组对应的线性权重。

与 Recursive Forecasting 不同，模型不需要将前一步预测结果继续作为下一步输入。

### 实验实现

使用 Scikit-learn：

```python
from sklearn.linear_model import LinearRegression

model_lr = LinearRegression()

model_lr.fit(
    X_train,
    Y_train
)

pred_lr = model_lr.predict(X_val)
```

模型一次性输出未来 24 个时间步。

### PS ： Why No OT Standardization?

当前 Linear Regression 实验直接使用原始 OT 数值。

对于普通线性回归，如果输入和输出进行一致的可逆线性变换，并在预测后正确逆变换，那么预测结果在数学上具有等价性。

因此，单纯对 OT 进行 Z-score 标准化，并不会从根本上改变普通线性回归的表达能力。

需要注意，正则化模型不同。

对于 Ridge，特征尺度会改变正则化项相对于数据拟合项的作用强度，因此需要考虑 α 与特征尺度之间的关系。

### 实验结果

通过观察 Linear Regression 的权重，分析不同历史 Lag 对未来预测的影响。

实验中观察到：

- 不同历史位置具有不同的回归系数。
- 某些与日周期相关的历史位置，在预测较远步长时具有较明显的系数。
- 不同预测步长对应的权重分布并不完全相同。

### 注意

回归系数的绝对值并不等于该特征对某个样本预测结果的实际贡献。

对于：

\[
\hat y=b+\sum_jw_jx_j
\]

第 \(j\) 个特征的实际线性贡献与：

\[
w_jx_j
\]

有关。

因此，不能仅凭系数大小判断某个 Lag 对预测结果的重要程度。

另外，历史 Lag 之间存在较强相关性，多重共线性可能导致单个系数的解释不稳定。

### 验证集评估

| Model | Validation MAE ↓ | Validation RMSE ↓ |
|---|---:|---:|
| Linear Regression | **1.1678** | **1.5481** |

### 分析与结论

- Linear Regression 在当前验证集上表现出较强的预测能力。
- 其表现优于此前记录的 Last Value 基准。
- 预测性能与简单模型相比已经具有明显竞争力。

ETTh1 当前单变量预测任务中，历史 OT 与未来 OT 之间存在可以被线性模型有效利用的关系。

复杂非线性模型不一定能够在当前数据划分上取得更好的预测性能。

---


## Task 3.2 — Ridge Regression

### 实验目的

研究 L2 正则化对多输出线性回归模型泛化能力的影响。

此前的 Linear Regression 没有显式限制权重大小。

考虑到输入窗口中相邻 Lag 和周期性 Lag 之间存在较强相关性，可能出现系数不稳定或过拟合问题。

因此引入 Ridge Regression。

### 实验设置

Ridge 在原始线性回归目标中加入 L2 正则化项：

\[
\mathcal L(W)=
\|Y-XW-b\|_F^2
+\alpha\|W\|_F^2
\]

其中：

- 第一项衡量模型拟合误差。
- 第二项惩罚过大的模型权重。
- α 控制正则化强度。

当 α 增大时，模型参数会受到更强的约束。

### 实验分析

通过改变正则化强度，观察：

- Training Error 的变化。
- Validation Error 的变化。
- 回归系数的变化。
- 模型泛化能力的变化。

### 实验结果

实验中观察到，适当引入 L2 正则化后：

- 训练误差有所上升。
- 验证误差有所下降。
- 模型权重受到约束。

### 分析与结论

这一现象符合 Bias-Variance Tradeoff：

正则化牺牲部分训练集拟合能力，通过限制参数复杂度，可能降低模型方差并改善泛化性能。

不过，验证误差下降并不意味着所有 α 设置都有效，需要结合实际参数搜索结果判断。


## Task 3.3 — Feature Scaling and Alpha

### 实验目的

实验中讨论了没有标准化输入特征时 α 的合理性。

考虑 Ridge 的目标函数：

\[
\|Y-XW\|_F^2+\alpha\|W\|_F^2
\]

如果特征矩阵的尺度发生变化，数据拟合项与正则化项之间的相对比例也会发生变化。

例如，如果 \(X^TX\) 整体变为原来的 2 倍，那么在相应的目标函数尺度下，保持相同相对正则化强度，需要将 α 调整为原来的约一半。

因此：

**α 不是一个脱离特征尺度而独立存在的参数。**

不能仅凭 α 数值很小，就断定正则化一定不够强。

## ***TODO***

当前记录没有保留完整的 α 搜索范围、每个 α 对应的具体 MAE/RMSE 数值及最终选定参数。

因此，这里只记录已经观察到的正则化现象，不给出未经核实的最优 α 或具体性能提升数值。

后续应补充：

- α 搜索范围。
- Training / Validation 指标表。
- 系数范数随 α 变化的曲线。
- 最终选定的 α。

---


## Task 4.1 — XGBoost

### 实验目的

研究树模型在当前 ETTh1 单变量多步预测任务中的表现，并与线性模型进行比较。

重点关注：

- 树模型的非线性拟合能力。
- 特征交互关系。
- 训练集与验证集分布差异。
- 树模型在不同数值范围上的泛化表现。

### 实验设置 — Direct Multi-step Forecasting

采用 24 个独立的 XGBoost 回归模型。

对于每个预测步长：

\[
\hat y_{t+h}=f_h(X_t)
\]

其中：

\[
h=1,\ldots,24
\]

每个模型独立学习一个预测步长的映射关系。

因此：

- Linear Regression 使用多输出矩阵进行联合拟合。
- 当前 XGBoost 实现通过循环训练 24 个独立模型。
- 不同 Horizon 的 XGBoost 模型没有显式的目标间信息共享。

### PS ： Why XGBoost?

XGBoost 通过多棵决策树的加法组合进行预测：

\[
\hat y(x)=\sum_{k=1}^{K}f_k(x)
\]

树模型可以通过特征空间划分，捕捉非线性关系和特征交互。

相比线性回归，它具有更强的非线性表达能力。

但更强的表达能力并不保证更好的跨时间段泛化能力。

### 实验设置 — Absolute Forecasting

直接使用历史 168 小时的 OT 作为特征，预测未来 24 小时的绝对 OT。

\[
X_t=[y_{t-167},\ldots,y_t]
\]

\[
\hat Y_t=f(X_t)
\]

不进行 Anchor-based Transformation。

### 实验结果

| Metric | Train | Validation |
|---|---:|---:|
| MAE | 1.5564 | 2.6089 |
| RMSE | Not recorded | 3.2085 |

- 训练集 MAE 明显低于验证集 MAE。
- 验证集 MAE 和 RMSE 均较高。
- 验证集预测存在明显偏移现象。

此前的分布探索发现，训练集和验证集的 OT 数值分布存在明显差异。

### 分析与结论

一种可能的解释是：

训练集与验证集之间存在明显的数值水平变化，而树模型的分段常数预测方式使其在训练数据覆盖范围之外难以像线性模型一样沿着趋势平滑外推。

因此，Absolute XGBoost 在当前验证时段表现不佳。

但目前不能将这一现象完全归因于外推能力不足，也不能仅凭训练误差和验证误差的差距就断定过拟合是唯一原因。

---

## Task 4.2 — Delta XGBoost

### 实验目的

Absolute XGBoost 在验证集上的表现较差。

结合训练集与验证集的 OT 分布差异，提出以下假设：

**如果将预测目标从绝对温度转变为相对于历史参考值的变化量，是否能够减轻模型对绝对数值水平的依赖？**

因此引入 Delta Forecasting。

### 实验设置 — Anchor-based Transformation

对每个输入窗口，取最后一个已观测值作为 Anchor：

\[
a_t=y_t
\]

输入变换：

\[
X_t^\Delta=X_t-a_t
\]

目标变换：

\[
Y_t^\Delta=Y_t-a_t
\]

模型学习：

\[
\hat Y_t^\Delta=f(X_t^\Delta)
\]

最终恢复到原始 OT 尺度：

\[
\boxed{
\hat Y_t=\hat Y_t^\Delta+a_t
}
\]

这里的 Anchor 必须来自预测时刻已经观测到的历史数据。

不能使用未来目标序列中的值作为 Anchor，否则会造成数据泄漏。

### PS : Delta Forecasting vs First-order Differencing

需要区分两个概念。

一阶差分：

\[
\Delta y_t=y_t-y_{t-1}
\]

描述相邻时间点之间的变化。

Anchor-based Delta Forecasting：

\[
y_{t+h}-a_t
\]

描述相对于同一个历史参考点的变化。

对于多步预测，所有未来预测目标都可以使用同一个历史 Anchor 建立参考系。

因此，两者不是同一种变换。

### 对比试验

本实验保持 XGBoost 的模型配置不变，只改变输入与预测目标的表示方式。

Control Group:

- Absolute XGBoost

Experimental Group:

- Delta XGBoost

主要变化：

- Absolute：直接学习绝对 OT。
- Delta：学习相对于最后一个历史 OT 的变化量。

### 实验结果

| Metric | Absolute XGBoost | Delta XGBoost |
|---|---:|---:|
| Train MAE | 1.5564 | 1.5443 |
| Validation MAE | 2.6089 | **1.1933** |
| Validation RMSE | 3.2085 | **1.5610** |

Validation MAE 相对下降：

\[
\frac{2.6089-1.1933}{2.6089}
\times100\%
\approx54.3\%
\]

1. Delta XGBoost 的 Validation MAE 明显低于 Absolute XGBoost。
2. Delta XGBoost 的 Validation RMSE 也显著下降。
3. 两者训练 MAE 非常接近。
4. Delta XGBoost 在当前验证集上取得了接近 Linear Regression 的性能。

### 分析与结论

实验结果支持以下判断：

局部相对表示有助于减轻模型对绝对 OT 水平的依赖，并改善当前验证时段的预测性能。

这可能与训练集和验证集之间的分布差异有关。

但不能直接得出：

- Delta Forecasting 消除了所有 Distribution Shift。
- Absolute XGBoost 的表现不佳完全由过拟合造成。
- Delta Forecasting 在所有时间区间都优于 Absolute Forecasting。

这些仍需要更多实验验证。


## Task 4.3 —  Anchor Robustness

当前 Anchor 使用输入窗口最后一个观测值。

如果最后一个观测值恰好是异常值，那么 Anchor 可能影响整个窗口和未来目标的相对表示。

一个值得进一步研究的方向是使用最近若干个观测值的中位数：

\[
a_t=
\operatorname{median}
(y_{t-k+1},\ldots,y_t)
\]

这样可能降低单个异常观测对参考系的影响。

但这会改变当前实验的参考基准，因此应作为独立的消融实验，而不是直接修改现有结果。

---

## Task 5.1 — Forecast Horizon Error Analysis

### 实验目的

整体 MAE 和 RMSE 将未来 24 个预测步长的误差汇总为一个指标。

但不同模型可能在不同预测距离上具有不同的性能。

因此进一步研究每个 Forecast Horizon 的预测误差。

### 实验设置

对于第 \(h\) 个预测步长：

\[
MAE_h=
\frac{1}{N}
\sum_{i=1}^{N}
|y_{i,h}-\hat y_{i,h}|
\]

其中：

\[
h=1,2,\ldots,24
\]

分别计算：

- Last Value
- Linear Regression
- Delta XGBoost

的逐步 MAE。

### 实验结果

根据实验曲线：

1. 三个模型的 MAE 整体上随着预测步长增加而上升。
2. Linear Regression 和 Delta XGBoost 的逐步误差比较接近。
3. Linear Regression 在大部分预测步长上略有优势。
4. Last Value 在短期预测中仍具有竞争力。
5. 随着预测距离增加，Last Value 与另外两个模型的差距逐渐扩大。

### 分析与结论

预测距离增加时，历史信息对远期目标的约束能力通常会下降，因此误差可能增大。

但这种关系不是必然单调的。

例如，数据存在明显的日周期性时，某些相隔 24 小时的预测位置可能具有更强的历史参照价值。

此外，当前模型均采用 Direct Multi-step Forecasting。

因此，不应将逐步 MAE 增长简单归因于 Recursive Forecasting 的误差累积。


---

## 阶段总结

### 模型对比

以下结果仅合并目前能够确认的 Validation 指标：

| Model | Validation MAE ↓ | Validation RMSE ↓ |
|---|---:|---:|
| Linear Regression | **1.1678** | **1.5481** |
| Delta XGBoost | 1.1933 | 1.5610 |
| Absolute XGBoost | 2.6089 | 3.2085 |

Baseline 指标由于最初评估脚本使用了 `X_test`、`Y_test`，单独记录在 Section 2.3，不直接与本表混合。

Ridge 的完整数值结果尚待补充。

### 关键发现

- ***Simple Baselines Are Competitive***

    Last Value 和 Seasonal Naive 提供了重要的预测性能参考。

    复杂模型必须证明自己能够超过简单的持续性和周期性假设。

- ***Linear Models Can Be Strong Forecasting Models***

    Linear Regression 在当前验证集上取得了最低的 MAE 和 RMSE。

    这说明模型复杂度并不是决定时间序列预测性能的唯一因素。

- ***Data Representation Matters***

    Delta XGBoost 相比 Absolute XGBoost 获得了显著的验证性能提升。

    局部相对表示可能比直接预测绝对数值更适合当前数据划分。

- ***Forecasting Performance Depends on Horizon***

    不同模型在不同预测步长上的性能并不完全一致。

    仅依赖整体 MAE 可能掩盖局部预测能力差异。

### 实验错误记录

实验中出现的模型变量覆盖问题说明：

- 模型命名应保持明确。
- 预测结果应单独保存。
- 不应在分析脚本中隐式触发模型训练。
- 评价指标必须与预测对象和真实目标严格对应。

---



# DL建模
本阶段主要完成
- LSTM
- Transform
---

**目前确立的实验协议**

|项目	|已确定的协议|
|---|--
|Dataset|	ETTh1|
|Target	|OT|
|Lookback|	168|
|Horizon|	24|
|Forecasting|	Direct Multi-step|
|Split	|70% / 15% / 15%|
|Scaler	|StandardScaler|
|Scaler Fit	|仅使用训练区间|
|LSTM Hidden Size|	64|
|LSTM Layers|	1|
|Optimizer|	Adam|
|Learning Rate|	0.001|
|Batch Size|    64|
|Max Epochs|	50|
|Selection|     最佳 Validation Loss|
|Metric|    原始尺度 MAE / RMSE|


EDA：发现序列存在非平稳性和日周期特征。



Baseline：LastValue 优于 SeasonalNaive。



Linear Regression：在当前实验条件下具有不错的泛化能力。



XGBoost Absolute：发现对分布变化敏感。



XGBoost Delta：发现相对变化预测能够缓解系统性偏差。



LSTM：完成直接多步预测实验，发现误差随预测步长增加。

## LSTM



