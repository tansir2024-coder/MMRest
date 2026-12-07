# 自适应簇数：连续门控最小版本

在 `improvement` 分支实现。默认配置仍为原来的 kmeans；固定容量 soft prototype 对照默认不启用门控。此版本在 Kmax 个候选簇内选择有效簇，不能扩展到 Kmax 以上。它是待检验的改进目标，不是原论文 MMC，也不是已经证明有效的最终方法。

## 定义与梯度

令第 0 个候选簇的门控固定为 1，其余 `g_j = sigmoid(a_j)`。训练时：

```
q_ij = softmax_j(-d_ij / temperature + log(g_j))
L = L_task + eta * (L_intra + v1*L_inter + L_semantic
                   + compact_weight*L_compact + v2*L_regularizer
                   + gate_penalty*gate_strength*sum_{j>0}(g_j))
```

`d` 保持此前 raw routing 的距离及冻结尺度；L2 路由仍可配置，本次 pilot 不使用。簇间项的负簇权重改为 `g_l / sum_{r!=j}(g_r)`，并排除正簇自身。这样筛选后的簇不会继续作为负簇参与评估。其他辅助项沿用现有实现。

`sum(g)` 是连续容量替代量，**不是离散簇数，也不是精确 L0 惩罚**。这不是 Hard Concrete。第 0 个簇固定打开，既保证至少一个有效簇，也避免所有门控同比缩小而归一化 q 不变的退化方向。但固定锚点引入了槽位偏好，模型可能塌缩到单簇；需要后续实验检验。

- `soft`：q 对特征、中心、门控都有梯度。
- `detached_soft`：先 detach 距离 logits，再加入 log(g)，因此 q 对特征/中心的分配梯度关闭，但门控仍可学习。中心仍可通过其他显式距离项更新。
- `hard` 与门控组合被拒绝。
- 门控使用独立 Adam，默认 lr=0.01；中心/情感参数用原 Adam，矩阵用 PSDAdam。门控预热期间不推进其 Adam 状态。

主任务的几何分支采用离散活动集合和最近两簇选择，**没有直接到门控 logits 的梯度**。本版本门控由情感、聚类、紧凑性辅助目标及容量惩罚学习；“主任务梯度训练 k”尚未实现。诊断分别记录这些梯度，不能将门控学习描述成主任务直接优化簇数。

## 训练和推理

默认 pilot 共 12 个 epoch：第 1 个 epoch 仅主任务；第 2 个 epoch 前从完整训练特征初始化 7 个候选中心；第 2、3 个 epoch 保持门控全开；第 4 个 epoch 起采用初始概率 0.9 的可学习门控。容量惩罚系数在第 4、5、6 个 epoch 分别乘 1/3、2/3、1，之后保持 1。这个 ramp 只作用于惩罚系数，门控先验在第 4 个 epoch 即完全启用。

训练辅助目标使用连续门控；验证/推理的 q 使用 `g >= 0.5` 的二值掩码。几何分支在训练和推理中均只使用该活动集合。活动中心和对应 Delta_M 以原始槽位索引一起筛选；中心、局部矩阵和优化器槽位始终保留，允许关闭的簇通过训练软门控再次启用。它不保证训练计算量减少。

只剩一个有效簇时缺少两中心方向，门控模型的几何修正明确设为零，对 fig2 和 eq20 都成立。未启用门控的旧模型行为不变。

必须区分三种量：

| 量 | 含义 |
|---|---|
| Kmax | 候选参数槽位数，本次为 7 |
| active_k | 阈值筛选后的离散簇数，用于几何和推理 |
| soft_capacity / effective_usage | 门控之和 / q 占用熵指数，均不能当成 active_k |

软训练与硬推理存在差异；跨过阈值会使几何集合离散改变。阈值和惩罚系数在 pilot 前固定，不根据本次验证结果追调。

## 保存与检查

门控 checkpoint 使用 v4：保存 gate logits、调度强度、活动槽位索引、门控 Adam 状态及原有完整模型/优化器状态。固定原型仍写 v3；旧 v1/v2/v3 读取路径保留。恢复时检查门控类型和活动中心缓存是否匹配。

`scripts/test_adaptive_prototypes.py` 验证有限差分、detach 梯度语义、预热精确等价、非连续槽位筛选、与物理移除簇的模型等价、生产 forward 的几何结果、单簇边界、容量单独驱动剪枝、推理状态不变，以及重载后下一次更新完全相同。旧 soft prototype、routing、对照和 checkpoint 测试同时通过。

## Pilot 设计

配置：`experiments/mosi_adaptive_k_pilot.json`。运行前保存源码和配置，结果在 `runs/adaptive-k-pilot-20261206/`。使用曾用于探索的 seed=1111，全量 1284 条训练数据、229 条验证数据；6 组各 12 个 epoch，不读取测试集。

| 变体 | q 距离梯度 | 门控 | 容量惩罚 |
|---|---|---|---|
| FixedS | 开 | 无 | 无 |
| FixedD | 关 | 无 | 无 |
| GateS | 开 | sigmoid | 0.02 |
| GateD | 关 | sigmoid | 0.02 |
| GateS0 | 开 | sigmoid | 0 |
| GateD0 | 关 | sigmoid | 0 |

无惩罚门控对照用于区分门控参数化本身和容量惩罚的作用。所有组从第 2 个 epoch 起按验证 MAE 选模，因此最佳 checkpoint 可能在门控启用前，报告需同时给出最佳与末轮状态。单种子短程 pilot 只能检验机制和暴露失败模式，不能证明泛化提升。

复现命令（输出目录必须不存在）：

```powershell
.\.venv\Scripts\python.exe scripts/test_adaptive_prototypes.py
.\.venv\Scripts\python.exe scripts/run_adaptive_k_pilot.py --output runs/adaptive-k-pilot-new --execute
.\.venv\Scripts\python.exe scripts/summarize_adaptive_k_pilot.py --runs runs/adaptive-k-pilot-new --output reports/adaptive-k-pilot-new.json
```

运行器会逐组训练，再独立重载完整验证集并检查预测和参数状态。汇总器检查完全相同的初始化、预热及门控启用前同类对照的损失、门控调度、各项门控梯度和测试集零访问记录。

## 本次结果

6/6 完成，所有 229 条验证预测独立重载的最大差异均为 0，推理未改变 metric 状态。初始化和第 1 轮预热在六组间完全相同，第 2、3 轮损失在每种分配模式的三个对照间完全相同。全部测试读取/评估为零。详见 [机器可读审计结果](reports/adaptive-k-pilot-20261206.json) 和 [门控行为检查](reports/adaptive-prototype-unit-checks.json)。

| 变体 | 最佳验证 MAE ↓ | 最佳 epoch | 最佳模型 active_k | 第 12 轮 active_k | 第 12 轮 soft_capacity |
|---|---:|---:|---:|---:|---:|
| FixedS | 0.690799 | 12 | 7 | 7 | 7 |
| FixedD | 0.707122 | 10 | 7 | 7 | 7 |
| GateS | 0.705807 | 12 | 6 | 6 | 5.6522 |
| GateD | 0.695827 | 10 | 7 | 5 | 5.2905 |
| GateS0 | 0.701483 | 9 | 7 | 6 | 5.8600 |
| GateD0 | 0.687147 | 11 | 7 | 5 | 5.3625 |

四个门控组首次跨过关闭阈值均发生在第 12 轮。S 两组关闭槽位 4；D 两组关闭槽位 5、6。它们的训练软门控仍有正权重，几何和推理则真正筛除这些槽位。带容量惩罚的 soft_capacity 更低，但在这次试验中没有得到比零惩罚对照更少的离散活动簇数。

配对结果：GateS 相对 FixedS 的最佳 MAE 增加 0.015009；GateD 相对 FixedD 降低 0.011295。容量惩罚相对零惩罚分别增加 MAE 0.004324（S）和 0.008680（D），本次没有观察到该惩罚带来的精度收益。不能据此宣布惩罚普遍无效，也不能从单种子选出正式胜者。

GateD0 的最佳 MAE 为 0.687147，发生在第 11 轮且仍为 7 簇；第 12 轮变为 5 簇后 MAE 为 0.7038。这两个状态同时经历了参数更新和活动集合变化，因此不能将回升严格归因于硬剪枝，但它提示需要检查训练软门控与推理硬门控的差异。GateS 是本次唯一选中更少簇的最佳模型，MAE 却差于其固定 7 簇对照。

结论：机制与工程链路已打通，真实训练确实会减少活动簇数；目前没有证明“减少簇数改善预测”。主任务到 gate logits 的直接梯度在全部诊断中为 0，而情感等辅助项的门控梯度非零。原默认配置保持不变。

后续已完成 [固定 checkpoint 的剪枝诊断](ADAPTIVE_PRUNING_DIAGNOSTIC.md)：GateS 在同一组参数下，6 簇/7 簇/无几何的 MAE 为 .705807/.714247/.718955，说明关闭槽位 4 在该模型上有局部收益，但仍差于单独训练的 FixedS。下一步优先补固定 k=6 的匹配对照，并保存末轮状态；不宜直接把这次最低验证 MAE 当作方法改进结论。

固定 k=6 对照现已完成，结果及末轮保存说明见 [后续对照记录](FIXED6_CONTROLS.md)。

2026-12-07 的 [新增种子复核](ADAPTIVE_K_MULTISEED.md) 未支持当前 GateS 优于固定 k：两个新增种子上均差于 Fixed6S/Fixed7S；后续应重新检验门控与主任务之间的训练信号，而非将单次剪枝视为整体改进证据。
