# MMRest 程序修复与最小实验准备

更新（2026-12-04）：A/B/C 九次正式运行及独立重载验收已完成，见 [正式结果](MOSI_ABC_RESULTS.md)。下文是 12 月 1 日的准备与短程验证记录；公式变体的完整实验仍未运行。

2026-12-01。本轮完成程序/评估修复、显式数学变体配置、小张量验证和短程端到端验证。**没有启动整套多随机种子的完整训练**；18 个正式运行全部 pending，指标、均值和标准差为空。短程输出不能当作复现成绩。

## 已处理的问题

| 项目 | 当前行为 |
|---|---|
| 训练/评估传参 | `model.forward(..., y=None, c_sim_loss=None)` 签名保留；训练使用 `y=y, c_sim_loss=...`，验证、测试和独立重载入口使用 `c_sim_loss=...`。评估标签只用于计算指标，不传入 MMC forward。 |
| 几何分支 | `use_geometry=True` 且有缓存中心时计算 `base + gamma*avg_r`。分支失败抛出异常，不再静默退回基础预测。无中心首批是明确的正常冷启动。 |
| 消融 | `--use_mmc` 和 `--use_geometry` 独立控制。旧 `--contrast False` 明确映射为关闭 MMC loss，打印弃用说明；与显式开关冲突时拒绝执行。 |
| 选模 | 默认 `selection_rule=validation`，仅验证 MAE 控制 scheduler、早停和保存，结束后恢复验证最优状态并进行最终测试。历史 `official_joint` 只作旧行为对照；正式矩阵脚本固定 validation。 |
| 完整 checkpoint | v2 同时存主网络、独立 M0/Delta_M、中心/投票类别缓存、配置、epoch/选模状态、两个优化器、scheduler、Python/NumPy/Torch CPU/CUDA RNG、三个 DataLoader generator 状态。 |
| 旧文件 | 网络 state_dict-only 文件拒绝用于完整恢复；旧工具需要显式 `allow_network_only=True` 且警告限制。v1 完整推理状态可加载，但提示缺少 DataLoader RNG，并拒绝按新入口续训。 |
| 小数超参数 | v1/v2/xi/alpha_ 改为 float；显式 CLI 参数优先于数据集默认值。 |
| 数据集默认值 | MOSI：k/v1/v2/xi/alpha_/batch=7/.8/1/3/1/64；MOSEI：10/.7/.5/70/.7/128。两者任务 criterion 都记录为 L1Loss。 |
| 路径与日志 | 活动数据/BERT 路径使用本地工作区；`--data_path` 可指定包含 MOSI/MOSEI 子目录的数据根目录。已有缺失日志方法保留，只报告实际缓存数量。未重构无关遗留模块。 |
| 梯度累积 | 每窗口开始清梯度；所有微批执行 backward；完整窗口和最后不足窗口都 step。update_batch>1 对各微批目标按样本数加权，再除实际窗口样本总数，随后 clip 和更新。update_batch=1 保留原尺度。 |
| 随机性 | 新正式运行默认 `seed_protocol=complete`：Python、NumPy、Torch CPU/CUDA 及 DataLoader 均受控，train/valid/test generator 用 seed/seed+1/seed+2。K-means 独立 `cluster_seed=0`，预先固定。历史模式 `legacy_torch` 可显式选用。 |

旧版本的 `data_path='datasets'` 实际不控制数据路径；独立推理在读取 v1 时保留原本的工作区映射，并打印说明。v2 才应用保存的有效 `data_path`。本轮未改动官方快照或历史 checkpoint。

## 数学配置与默认值

| 参数 | 默认 | 备选 | 解释 |
|---|---|---|---|
| `triplet_rule` | `cluster` | `paper` | 原簇归属规则 / 样本情感类别等于中心 i 投票类别且不同于中心 j 类别；后者不额外限制样本属于 i。原簇内按真实情感类别构造的配对逻辑保留。 |
| `mmc_reduction` | `mean_n` | `sum` | 整体 MMC（含正则）除 N / 不除 N；N 是三个模态拼接后的 3B。 |
| `eta` | 0.01 | 显式浮点参数 | 总目标 `mean(L1) + eta * MMC`；没有根据测试集调此值。 |
| `projection` | `fig2` | `eq20` | 分子分别为 u^T M0 v / u^T M0 u，分母均 sqrt(v^T M0 v)，沿用数值截断。 |
| `gamma` | 0.05 | 显式浮点参数 | 最终预测的偏置权重，与 MMC 的 eta 分开记录。 |
| `use_mmc` | True | False | 是否将 MMC loss 加入目标。 |
| `use_geometry` | True | False | 是否执行几何预测偏置；关闭仍使用原神经融合和 MLP 预测。 |

在相同特征/状态下，`sum` 的 MMC loss 与梯度是 `mean_n` 的 N 倍。MOSI B=64 时 N=192；最后 B=4 时 N=12。任务 L1 仍是均值，所以保持 eta=.01 时两者不是等价训练目标。

图 2 与式 (20) 的冲突已在 [论文一致性核查](PAPER_CONSISTENCY.md) 记录：主文 PDF 第 4 页图 2 与第 5 页式 (20) 分子不同。默认保留图示/公开代码版本；没有作者解释，不能宣称哪个版本就是作者主表实验所用。数值用例 u=(1,0)、v=(0,2)、M0=diag(2,1) 时，fig2=0、eq20=1，测试已通过。

`avg_r` 是三个模态投影值的平均，仍进入 `base + gamma*avg_r`。历史 `avg_result` 仅保留为有明确注释的闲置计算，没有把它接到输出。

## 中心生命周期与消融语义

1. 初始无中心时，完整模型第一批的预测使用基础融合输出。
2. 训练先做模型 forward，再在当前训练 batch 的三模态特征上计算 MMC/聚类并更新缓存。因此预测使用前一训练 batch 的中心；缓存跨 epoch 保留。
3. 验证/测试只读取最后一次训练更新留下的中心、投票类别与度量矩阵，不重新聚类、不用评估标签投票。评估前后复制并核对缓存内容。
4. 最优 checkpoint 在同一个保存点一起捕获网络、度量矩阵和缓存。**缓存中心的特征产生于该批 optimizer step 之前**，这是保留的公开实现语义，不代表用保存后的网络重新计算了一遍中心。
5. 重载恢复同一组状态，不从测试数据补中心。本轮没有增加“全训练集重建固定中心”策略。
6. A（两个开关均关）不调用 MMC、不更新度量参数、不建立中心；B 更新 MMC/中心但预测不加几何项；C 两者均开。额外可表达的 geometry-only 组合仍仅用训练标签更新缓存，MMC 目标不计入 loss；它未列入本次 A/B/C 主对照。

## checkpoint 与续训范围

`src/main.py` 为每次运行建立独立目录（未指定时自动生成），已有目录拒绝覆盖。主要产物：

```text
config.json              # 最终解析配置、种子和开关
source.json/source.patch # Git 提交、是否有未提交代码、源码哈希与差异
environment.json         # Python/Torch/CUDA/GPU、依赖锁哈希
training.log             # 训练、验证与最终测试日志
epoch-trace.json         # 逐轮训练/验证值；短程模式另记活动参数哈希
best.pt                  # 完整验证最优状态
best.test-predictions.pt  # 模型确定后计算的参考测试预测
result.json              # 最终测试指标、协议、运行计数、短程标志
```

v2 支持**从验证最优 checkpoint 的 epoch 边界**继续训练（不是从任意中途 batch，也不是自动从最近结束的非最佳 epoch）。恢复 optimizer/scheduler、选模状态、全部 RNG 和 loader generator，拒绝除输出目录、恢复路径和总 epoch 预算之外的配置差异。

```powershell
& .venv/Scripts/python.exe src/main.py --dataset mosi --run_dir runs/my-resumed-run --resume runs/my-old-run/best.pt --num_epochs 200
```

须同时传入与旧运行一致的其他非默认参数，短程恢复也必须保留原短程限制。本机已验证 C 的“连续两轮”和“第一轮保存、重新建进程、恢复第二轮”的损失、验证 MAE 及活动参数哈希完全相同；不外推为跨硬件/库版本的逐位保证。

## 实际执行的验证

详见 `reports/engineering-verification.json`。

| 验证 | 实际结果 |
|---|---|
| 三元组 | 同类多个几何簇、簇内少数类别/平票、无负类、单簇；paper loss/梯度与独立枚举一致，cluster 与官方小例子完全一致。 |
| 损失尺度 | 六样本手算：cluster 原始总和 34.12，paper 674.12；除以 N=6 及 sum/mean_n 梯度倍数检查通过。 |
| 参数/公式/指标 | 浮点 CLI、MOSEI 默认值、contrast 映射、两个投影数值、梯度累积及尾窗口、零标签/裁剪/舍入/F1 小例子通过。 |
| A/B/C 短程 | 每组 seed=1111、2 epoch，每轮 3 个训练 batch，验证/最终测试各只取 1 个 batch；physical B=64、update_batch=2。每组主优化器 4 次更新；A 无 MMC 更新/几何前向，B 有 MMC 更新无几何前向，C 有 5 次训练几何前向（首批无缓存）。 |
| 单因素变体短程 | C_paper、C_sum、C_eq20 同样各完成上述少量 batch，均正常结束，未构成多种子完整训练。 |
| 六组重载 | 独立进程重建模型/度量状态，64 条短程参考测试预测最大误差均为 0；固定输入验证关闭 geometry 的基础输出，以及打开后的 `base + gamma*bias`。 |
| 完整旧 checkpoint | 原 v1 验证选模模型的全部 686 条测试预测误差为 0；明确标注不能用新入口恢复训练。 |
| 旧网络权重文件 | 显式拒绝冒充完整 MMRest 状态。 |
| 续训 | C 的 epoch 边界恢复与连续运行的第二轮训练损失、验证 MAE、活动参数 SHA256 完全一致。 |

A/B/C 原始短程输出位于 `runs/engineering-smoke-20261201/`；变体输出位于 `runs/engineering-variants-20261201/`。旧版路径兼容检查曾发现并修复旧 `data_path` 未生效语义与新入口冲突，修复后全量重载通过。所有短程测试指标只保存在标记了 `smoke_only=true` 的记录中，不用于评价模型优劣。

## MOSI 正式实验：已准备，尚未运行

配置文件：`experiments/mosi_minimal.json`。预先固定种子 **1111、2222、3333**，K-means seed=0；同一数据、骨干、batch=64、上限 200 epoch、patience=10、验证 MAE 选模。唯一变体如下：

| 名称 | MMC | geometry | 与 C 的额外差异 | 完整实验结果 |
|---|---|---|---|---|
| A | 关 | 关 | 基础融合 | 未运行 |
| B | 开 | 关 | 去除几何偏置 | 未运行 |
| C | 开 | 开 | cluster / mean_n / fig2 | 未运行 |
| C_paper | 开 | 开 | 只改 triplet_rule=paper | 未运行 |
| C_sum | 开 | 开 | 只改 mmc_reduction=sum，eta 不变 | 未运行 |
| C_eq20 | 开 | 开 | 只改 projection=eq20 | 未运行 |

每个变体均 3 个种子。正式计划文件为 `runs/mosi-plan-20261201/plan-results.json`；18 行均 pending/metrics=null，汇总 mean/std=null。历史实验不填入这套新协议的空单元格，因为本次默认补齐了 seed/数据打乱控制，不能假定与旧 seed=1111 的随机轨迹相同。

只准备计划（默认不启动训练；使用新的输出目录）：

```powershell
& .venv/Scripts/python.exe scripts/run_mosi_matrix.py --output runs/mosi-prepared --variants A B C C_paper C_sum C_eq20
```

用户决定开始后，执行 A/B/C 三种子正式实验（本轮**未执行**）：

```powershell
& .venv/Scripts/python.exe scripts/run_mosi_matrix.py --output runs/mosi-abc-full --variants A B C --execute
```

需要同时运行单因素变体时，显式扩展 `--variants A B C C_paper C_sum C_eq20`。脚本串行运行，逐项保存状态；某个变体只有在所有预定种子完成后才计算均值及**样本标准差（ddof=1）**，缺失结果不推测、不补零。只有一个完成种子的短程检查不提供样本标准差。

重新执行短程验证：

```powershell
& .venv/Scripts/python.exe scripts/test_engineering.py
& .venv/Scripts/python.exe scripts/test_triplets.py
& .venv/Scripts/python.exe scripts/test_checkpoint.py
& .venv/Scripts/python.exe scripts/run_mosi_matrix.py --output runs/mosi-smoke-new --variants A B C --seeds 1111 --smoke --execute
& .venv/Scripts/python.exe scripts/verify_geometry_checkpoint.py --checkpoint runs/mosi-smoke-new/C/1111/best.pt --output runs/mosi-smoke-new/C/1111/reload.json
```

历史 `run_geometry_experiment.py` 现在默认 validation，并写入独立新目录；`run_official_smoke.py` 运行当前工程源码，不能再称为未修改官方基线。需要历史精确行为应使用对应归档提交。

## 评估口径与本机配置

- MAE/Corr：原始连续预测，不先裁剪。
- Acc-7/5：预测和真值分别裁剪至 [-3,3]/[-2,2]，再用 `np.round`；半整数采用 NumPy 的就近偶数舍入。
- Acc-2 all：包含零标签，真值/预测以 `>=0` 为正。
- Acc-2 non0：排除真值等于 0 的样本，真值/预测以 `>0` 为正，预测恰好为 0 归负。
- F1：与相应 all/non0 二分类规则相同，`average='weighted'`，不是 macro F1。
- `result.json` 保留 MAE、Corr、Acc-5/7、Acc-2 all/non0、F1 all/non0（另有历史 Acc-3），均值/标准差以同字段汇总。

RTX 3060 Ti 8GB 上建议先用 **FP32、physical batch=64、update_batch=1、单进程串行**，与论文 MOSI batch 相同。本机此前 full run 峰值 allocated 约 4.0 GiB，本轮 B=64 的全部短程路径也无 OOM；不保证不同驱动/后台占用下完全相同。无需为了 8GB 主动降低 batch。

若确需 physical batch=32、update_batch=2，应建立单独配置并记录与论文 batch 的差异：梯度累积只是按样本数平均微批目标，不会把两批样本放在一起做 K-means 或构造样本对；`sum` 变体也遵循这个微批目标平均约定，因此均不能宣称与 physical B=64 的 MMC 等价。

MOSEI 数据仍未准备，本轮只核对其参数解析，未声称跑通 MOSEI。完整多种子训练、跨环境续训、训练集重建固定中心均未执行。每份完整 checkpoint 约 2.1 GB，计划所有 18 份时应预留相应存储空间。
