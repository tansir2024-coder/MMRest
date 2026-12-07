# 固定 k=7：匹配对照与单种子训练诊断

后续已完成 [路由空间 L2 规范化对照](ROUTING_NORMALIZATION.md)，本页保留原始路由的协议与结果。

2026-12-06。此轮只使用 MOSI 训练集 1284 条与验证集 229 条。目的是诊断第一阶段原型方案，不是正式测试集成绩或多种子结论。

## 已完成结果

三组使用相同 seed=1111、逐位相同的预热特征/初始中心/初始情感值，以及同一份训练源码。配置除 assignment 和输出目录外一致。仅按验证 MAE 选模，三组均在最佳轮次后十轮未改善时结束。全部 229 条验证预测独立重载的最大绝对差均为 0，测试 loader 未创建，测试评估次数均为 0。

| 版本 | 最佳验证 MAE ↓ | 验证 Acc-5 (%) ↑ | 验证 Acc-7 (%) ↑ | 最佳 / 结束 epoch |
|---|---:|---:|---:|---:|
| H7 硬分配 | 0.674390 | 53.71 | 44.54 | 17 / 27 |
| S7 可微软分配 | 0.680893 | 54.59 | 45.85 | 27 / 37 |
| D7 软权重但切断分配梯度 | 0.688858 | 57.21 | 48.03 | 13 / 23 |

S7 的 MAE 比 H7 高 0.006503，比 D7 低 0.007965。这个种子下，保留分配梯度改善了软权重方案的 MAE，但软分配整体没有超过匹配的硬分配。Acc-5/7 排序不同，不能声称任何方案全面胜出。所有指标均来自选模所用的验证集，不是独立测试证据，也未做显著性检验。

### 原型结构

以下是验证最优模型在完整训练集上的统计。有效使用数与分配熵来自训练结束后恢复最佳模型的统计；两种模态可辨识率来自独立重载模型的复核。

| 版本 | 概率质量有效使用数 | 平均分配熵 (nats) | argmax 有占用原型数 | 软/实际权重模态可辨识率 | argmax 模态可辨识率 |
|---|---:|---:|---:|---:|---:|
| H7 | 4.462 | 0 | 6 / 7 | 100.00% | 100.00% |
| S7 | 4.933 | 0.966 | 6 / 7 | 62.40% | 97.48% |
| D7 | 5.731 | 1.361 | 7 / 7 | 62.10% | 100.00% |

没有全部塌缩到单簇，但 H7/S7 各有一个原型从未成为最大权重归属；S7 对该原型仍可分配非零软权重。H7 的视觉、音频各聚成一个完整模态簇，文本由其余有占用簇进一步区分情感。S7 的 argmax 仍然高度区分模态：97.48% 的模态可辨识率说明，软概率看起来更混合，并不等价于已经学到了模态共享的情感区域。D7 的硬归属依旧完全分离模态。

### 梯度尺度

S7 最佳轮次首 batch 中，情感辅助项到特征接口的梯度范数约为任务项的 **0.058%**；到中心的梯度约为任务项的 **1.72%**。全训练过程中各轮首 batch 的前一个比例范围约为 **0.039%–0.097%**。这说明情感监督确实连通路由，但在当前系数下较弱，不能据此直接断言它导致了验证结果差异。

S7 首 batch 的簇内梯度/任务特征梯度比例最大约 6.75%，簇间项约 1.03%–1.50%。这些观测不支持“MMC 普遍压倒任务特征梯度”的解释；它们只覆盖每轮首 batch，并非全部网络参数或全部训练批次。H7/D7 情感项到特征和中心的路由梯度为零，符合硬分配/detach 的定义。

### 后续判断

暂不据此宣称软分配有效，也不直接叠加自适应 k。优先研究路由空间的模态差异与情感监督的实际强度，例如将路由空间规范化作为独立改动，继续使用 H7/S7/D7 对照。弱跨模态一致性或辅助项权重调整仍是假设，应分开验证，不能一并添加后归因于某个机制。待方案固定后再做预定三种子的正式比较。

机器可读证据：[配置/初始化/源码/早停/独立重载检查及完整诊断](reports/prototype-controls-20261206.json)。原始产物在 `runs/prototype-controls-deterministic-20261206/`。不合格的初始批次记录见 [排除原因](reports/prototype-controls-superseded.json)。

## 对照定义

| 版本 | 前向分配 | 分配梯度 |
|---|---|---|
| H7 | 最近欧氏原型的 one-hot 硬分配 | 无；不用 straight-through |
| S7 | softmax 软分配 | 保留 |
| D7 | 与 S7 相同的软分配数值 | detach 切断 |

三个版本的中心均为持久可学习参数，并始终绑定各自的局部度量矩阵。H7 的中心仍从紧致项、簇间项及几何预测获得梯度；情感项仍能训练原型情感参数，但不能通过硬分配训练路由。D7 用来区分软权重与分配梯度的影响。比较的是各自独立训练过程；S7 和 D7 只在相同状态、相同输入下前向目标严格相等，训练后不再要求表示一致。

预设共同配置：seed=1111、k=7、batch=64、update_batch=1、最多 200 epoch、patience=10、预热 1 epoch、temperature=1、eta=.01、gamma=.05、semantic=1、compact=.1、cluster 三元组期望及 constraint-weight 归一化。使用相同的训练集 K-means 初始化、优化器、局部度量与几何公式。配置仅允许 assignment 和输出目录不同。运行过程中不调整权重或温度。

初始化阶段用 `threadpoolctl.threadpool_limits(1)` 固定 CPU 归约线程，保证各版本初始中心逐位一致。第一批 `runs/prototype-controls-20261206/` 在 H7 完成、S7 运行期间发现预热特征哈希相同但中心哈希不同，已中止，不纳入最终比较。随后三组全部从头重跑到 `runs/prototype-controls-deterministic-20261206/`；不是按验证成绩挑选重跑。初始化和源文件一致性是汇总脚本的强制检查。

原 C 基线的旧结果保留用于历史背景。本轮 H7 不是旧 C：它已经包含持久原型、预热、新归一化与辅助目标。H7/S7 是匹配的硬/软方案对照；单独拿 S7 和旧 C 比较不能归因于软分配。

## 测试集隔离

`--skip_test True` 不创建测试 loader，不读取测试缓存，不执行最终测试。MOSI 的隔离加载路径只读取当前指定的 `train.pkl` 或 `dev.pkl`，缓存缺失即报错，禁止回退到含三个 split 的原始文件。验证最优 checkpoint 恢复后仅重新评估验证集，结果记录 `metrics_split=validation`，预测文件后缀为 `.validation-predictions.pt`。

目前隔离加载仅支持 MOSI，其他数据集会明确拒绝。此轮不会据验证结果自动启动正式测试或多种子实验。

## 诊断口径

每轮初始化后固定模型为 eval/no_grad，在完整训练集提取 3852 个 L/V/A 表示。采样结束恢复训练 loader 的 generator 状态，不改变下一轮的训练抽样顺序。标签仅用于统计，不更新原型或网络。

- `occupancy` 与 `effective_usage`：按实际分配权重统计使用情况。
- `argmax_counts`：即使软权重较均匀，也观察最近/最大权重原型的实际占用，避免把弥散分配误认为有效多簇结构。
- `mean_assignment_entropy`：越高表示单个样本的分配越弥散；H7 按定义为零。
- `modality_composition_LVA`：每个原型内的模态比例。
- `modality_mutual_information_nats`：原型与模态的互信息，0 表示独立；本数据三模态等量，完全分离上限为 ln(3)。
- `modality_predictability`：按每个原型的多数模态推断来源的加权正确率。三模态独立时为 1/3，完全分离时为 1。软分配版本按概率质量定义，不是独立分类器的泛化准确率。
- 原型情感均值、标准差、7-bin 分布及可学习的情感值：判断情感覆盖和类内混杂；空硬簇的均值/标准差用 0 占位，应结合 occupancy 忽略。
- 初始化尺度下的原型间距：检查中心是否接近重合。

梯度保留此前每轮首 batch 的分项记录，已乘 eta、未裁剪，并与任务梯度比较。报告里的每个比值仅对应一个损失分项；不把多个范数之和称为总 MMC 梯度。最佳轮次、梯度及聚类统计均来自被验证集选出的模型，不能作为独立泛化证据。

## 可复查命令

```powershell
& .venv/Scripts/python.exe scripts/test_prototype_controls.py
& .venv/Scripts/python.exe scripts/run_mosi_matrix.py --config experiments/mosi_prototype_diagnostic.json --output runs/prototype-controls-new --variants H7 S7 D7 --execute
& .venv/Scripts/python.exe scripts/verify_prototype_validation.py --checkpoint runs/prototype-controls-deterministic-20261206/H7/1111/best.pt --output runs/prototype-controls-deterministic-20261206/reload/H7.json --diagnose_train
```

S7/D7 按相同方式独立重载，再汇总：

```powershell
& .venv/Scripts/python.exe scripts/compare_prototype_controls.py --runs runs/prototype-controls-deterministic-20261206 --output reports/prototype-controls-20261206.json
```

测试覆盖：硬分配不使用伪梯度，D7/S7 同输入前向一致但路由梯度不同，硬中心仍有更新路径，checkpoint 保留 assignment 模式，缺失训练缓存不回退读取测试数据，模态统计与完全独立/完全分离的手工例子一致。

独立重载时额外计算最佳模型的 `train_weighted` 和 `train_argmax` 两套模态组成，避免把 softmax 本身造成的概率混合解释成模态对齐。该脚本对数据读取加守卫，只允许 `dev.pkl` 与显式请求的 `train.pkl`；验证/训练诊断前后 metric 状态逐值一致。
