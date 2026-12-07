# 固定 k=6 的匹配训练对照

2026-12-06，`improvement` 分支。承接 [固定参数剪枝诊断](ADAPTIVE_PRUNING_DIAGNOSTIC.md)，增加 Fixed6S 和 Fixed6D 两组训练，用于检查从头使用 6 个簇与此前固定 7 簇、从 7 个候选自适应筛选的区别。

## 协议

沿用 seed=1111、12 个 epoch、batch_size=64、第一轮主任务预热、相同优化器与损失系数、raw 路由、fig2 几何和 gamma=.05。使用全部 1284 条训练样本和 229 条验证样本，只按验证 MAE 选择最佳模型，不加载测试集。

- Fixed6S：固定 6 个可学习原型，分配可微，无门控。
- Fixed6D：固定 6 个可学习原型，分配距离 logits 的梯度关闭，无门控。
- k=6 与 k=7 均在完整预热特征上独立运行 K-means（cluster_seed=0），因此中心初始化不同。共享预热特征不意味着共享初始中心。
- Fixed6S/Fixed6D 之间使用完全相同的 6 个初始中心；此前 k=7 和门控结果复用原 pilot，不挑选重跑。
- 同活动簇数的主要自适应对照是 GateS 最佳模型（6 簇）。此前 GateD、GateS0、GateD0 的最佳模型均为 7 簇，不能把它们的最佳指标称为 5/6 簇结果。

配置为 `experiments/mosi_fixed6_pilot.json`，源码快照、冻结计划和运行结果位于 `runs/fixed6-pilot-20261206/`。相对此前 pilot，训练源码仅改变配置解析和检查点持久化；模型、原型目标、优化器实现保持相同。

## 保存末轮状态

新增默认关闭的 `--save_last_checkpoint true`，要求显式 run_dir 和 validation 选模。训练结束（包括早停）后，在恢复最佳模型之前写入：

- `last.pt`：模型、metric、优化器、调度器、RNG、DataLoader RNG 和簇缓存的完整状态。
- `last.validation-predictions.pt`：实际末轮的验证预测及标签。
- `last-checkpoint.json`：末轮、最佳轮及各自验证 MAE。
- `last-prototype-population.json`：启用全训练集诊断时保存末轮统计。

`best.pt` 继续按原协议选取。末轮检查点的 `selection.rule=validation_last` 与最佳模型明确区分，**当前 trainer 仍只支持从 validation-best 检查点续训**，会拒绝把 last 当作 best 使用。完整保留末轮优化器状态不等于已实现末轮续训协议。

运行器会分别重载 best/last，并逐条核对完整验证预测；末轮状态审计还检查对应 epoch、优化器与 loader 状态、簇数量及与日志 MAE 的一致性。

## 结果

2/2 新训练完成，四份 best/last 的 229 条验证预测独立重载最大差异均为 **0**。详细审计见 [机器可读报告](reports/fixed6-pilot-20261206.json)。

| 模型 | 最佳轮 | 最佳活动簇数 | 最佳验证 MAE ↓ | 第 12 轮 MAE |
|---|---:|---:|---:|---:|
| Fixed7S（原 FixedS） | 12 | 7 | 0.690799 | 0.690799 |
| Fixed6S | 10 | 6 | 0.706738 | 0.707351 |
| GateS | 12 | 6 | 0.705807 | 0.705807 |
| Fixed7D（原 FixedD） | 10 | 7 | 0.707122 | 0.738209 |
| Fixed6D | 12 | 6 | 0.701735 | 0.701735 |
| GateD | 10 | 7 | 0.695827 | 0.705326（末轮 5 簇） |

固定 6 簇相对固定 7 簇：S 的最佳 MAE **增加 0.015940**，D 的最佳 MAE **降低 0.005387**，方向不同，不能得出“簇越少越好”的结论。

GateS 相对同为 6 个活动簇的 Fixed6S，最佳 MAE 仅低 **0.000931**。两者的 Acc-7 都为 45.8515%，Acc-5 分别为 55.8952% 和 54.5852%。该结果不足以确立自适应选择的稳定优势；候选数、初始化及训练轨迹仍不同，不能把差额单独归因于门控选择能力。

Fixed6D 最佳 Acc-5/7 为 55.0218%/45.4148%。Fixed6S/Fixed6D 的训练集 argmax 簇分配对模态的可预测率仍为 98.18%/100%，此前观察到的模态分离未因改为 6 簇而消失。

## 验收与限制

- 新旧四个固定簇数对照的第 1 轮训练损失、验证 MAE 和预热特征 SHA-256 完全一致；完整初始化样本数均为 3852（1284×3）。
- 两个 k=6 模型的初始中心完全一致，与 k=7 的初始中心不同。汇总没有把不同 k 的中心称为相同初始化。
- 每组均完成 252 个训练 batch（21×12），测试 batch 为零。独立重载只读取 train.pkl/dev.pkl。
- 四份检查点均含模型、metric、优化器和 loader 状态，预测与对应日志轮次一致，推理 metric 状态未变化。
- Fixed6S 的 best 为第 10 轮、last 为第 12 轮，参数哈希不同；Fixed6D 的 best/last 都为第 12 轮，参数哈希完全相同。这同时覆盖了最佳轮与末轮不同、相同两种情况。
- 原有 checkpoint、soft prototype 和门控行为检查通过；默认训练不启用额外末轮保存。

目前得到的是“固定 k 的影响依赖分配方式、自适应 6 簇尚无稳定优势”的单种子观察。下一步若继续比较效果，应预先固定配置，用新增种子复核 Fixed7S、Fixed6S、GateS 的配对差异，并采用相同训练与选模预算；不能继续依据 seed=1111 的微小差额挑选赢家。末轮状态保存已为这些后续诊断提供支持。

后续已完成 [4444/5555 新增种子配对复核](ADAPTIVE_K_MULTISEED.md)：两个新增种子上 GateS 均差于 Fixed6S 和 Fixed7S，seed=1111 的微小优势没有复现。

## 复查命令

```powershell
.\.venv\Scripts\python.exe scripts/run_adaptive_k_pilot.py --config experiments/mosi_fixed6_pilot.json --output runs/fixed6-pilot-new --execute
.\.venv\Scripts\python.exe scripts/summarize_fixed6_pilot.py --runs runs/fixed6-pilot-new --output reports/fixed6-pilot-new.json
```

输出运行目录须不存在。汇总器同时读取原始 `runs/adaptive-k-pilot-20261206/` 作为匹配参照。该设计仍是单种子短程探索，验证集已经用于选模和多轮方法比较，不能作为独立泛化证据。
