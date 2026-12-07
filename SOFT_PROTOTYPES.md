# 固定 k 的持久软原型：第一阶段

后续：已补充 H7/S7/D7 匹配对照、测试集隔离与全训练集诊断，见 [单种子对照协议](PROTOTYPE_CONTROLS.md)。下文保留第一阶段实现和当时检查的记录。

后续自适应 k 的实现、梯度限制和六组短程对照见 [连续门控版本](ADAPTIVE_K.md)。

2026-12-06，`improvement` 分支。新增可选 `cluster_mode=soft_prototypes`；默认仍为原有 `kmeans`。本阶段固定 k=7，不学习簇数量，不实现门控、剪枝、模态一致性约束或新的几何推理公式。

## 实现与训练协议

- 第一个 epoch 仅训练原任务。随后以 `eval/no_grad` 在训练集提取 L/V/A 特征，只执行一次 K-means 初始化七个中心。正式运行使用全训练集；限批 smoke 使用限定的训练批次。验证/测试数据不参与初始化。
- 每个持久中心 c_j 始终绑定 Delta_M[j]。之后中心使用 Adam、M0/Delta_M 使用 PSDAdam；避免将形状恰好为方阵的中心参数误作半正定矩阵投影。
- 路由距离为 `mean_d((z-c_j)^2) / routing_scale`，其中 scale 是初始化训练特征的平均逐维方差，保存为冻结 buffer，最小为 1e-6。`q=softmax(-distance/temperature)`；默认温度 1，不做退火。该固定尺度不消除后续特征漂移，需要观察日志。
- 原型连续情感值为 `s_j=3*tanh(a_j)`，初值为初始化簇内训练标签均值（反变换前裁剪）。相同情感允许对应多个原型。
- 预测仍使用原来的最近双中心、fig2 投影及 gamma=.05。中心改为读取当前可学习参数，训练预测不再使用上一 batch 的中心。中心类别仅为兼容接口从 s_j 分箱，原代码的最终预测不使用类别中点表达式。
- 预热期的验证损失记录在日志中，但不参与最佳完整模型选择或消耗早停 patience；选模从初始化后开始。总 epoch 上限包含预热 epoch。这与原 C 的选模范围不同，比较时需要预热匹配的对照。
- 验证/测试不更新原型；恢复验证最优完整状态后测试一次。v3 checkpoint 保存原型、情感参数、初始化标志、路由尺度、矩阵、两个优化器、RNG 与 loader 状态。v1/v2 基线仍兼容；不同类型的 metric 不允许混载。

## 明确定义的新目标

这是改进目标，不等同于原论文 MMC，也不是只替换 K-means 的等价重写。

`L = MAE + eta * (L_intra + v1*L_inter + lambda_sem*L_sem + lambda_compact*L_compact + v2*L_reg)`

默认 eta=.01、v1=.8、lambda_sem=1、lambda_compact=.1、v2=1。各分项在内部归一化，不再将全部 MMC 统一除以 3B。

- **簇内项**：枚举当前物理 batch 的全部无序非自身样本对；原型 j 下权重为 q_aj*q_bj。同/异情感分箱各自计算加权平均距离 S_j、D_j。计算 `relu(S_j-D_j+xi)`，再按该原型的总配对权重求加权平均。缺少有效同类或异类对的原型不产生该项。无有效原型时为零。没有沿用原实现的每簇 4000 对抽样上限。
- **簇间项**：正中心按 q_ij 加权，负中心在其余 K-1 个中心上均匀取期望。损失为 `sum(q_ij * relu(d_ij-d_il+alpha*||c_j-c_l||^2), l!=j)/(N*(K-1))`。K=1 时为零。情感相近的不同中心仍可能作为负中心，这是保留 cluster 语义的已知限制；不混入 paper 三元组变体。
- **情感项**：`mean_i sum_j q_ij * SmoothL1(s_j,y_i)`，SmoothL1 默认 beta=1。标签仅作为监督，不输入路由函数；该写法不允许正负中心平均抵消来满足中性标签。
- **紧致项**：平均期望路由距离，帮助中心留在数据附近。
- **正则项**：`||M0||_F^2 / D`，避免末尾小 batch 因 N 较小而放大矩阵正则。

局部距离仍使用 `M0+Delta_M[j]+beta*I`，继承 PSD 投影机制。路由采用欧氏距离，几何推理仍采用局部度量；这两者暂不统一。软分配权重及其归一化分母均保留梯度，因此可能通过改变分配降低难约束；情感/紧致项提供约束，但不保证不会塌缩。

固定七个参数槽位并不意味着七个簇都被有效使用。`effective_usage=exp(H(mean_i q_i))` 只是占用统计，不是已学到自适应 k。

## 诊断与验证

`epoch-trace.json` 新增：

- 每轮最后一个训练 batch 的加权分项（已含内部系数，未乘 eta）、占用率、分配熵、有效使用数、原型情感值、K×7 情感分箱质量和 K×3 模态质量。模态列顺序为 L/V/A，质量需按行归一化后才能解释成组成比例。这些不是全训练集统计，尤其最后小 batch 需谨慎解释。
- 每轮第一个训练 batch 的各分项梯度范数，分别对 features、centers、sentiment_logits、M0、Delta_M 统计，已乘 eta、未裁剪；另记录未乘 eta 的任务梯度。该诊断使用相同特征值的独立计算图，不累积到参数 `.grad`。features 是三个聚类特征接口的联合范数，不是全部 backbone 参数。

数值测试覆盖非零有限梯度、中心梯度有限差分、联合置换原型/度量不变性、显式配对枚举、K=1/单样本/无异类对、正则对 batch 大小不变、推理状态不变、优化器参数分离、checkpoint 重载和下一步更新一致性。基线工程、checkpoint、A 组 checkpoint、三元组测试均通过。

已完成两轮限批 smoke，以及三轮真实 MOSI 集成检查：后者每轮覆盖 21 个训练 batch（1284 个样本，含 B=4 尾批），梯度累积窗口为 2；初始化使用 3852 个训练模态特征。验证与测试各限 1 batch。这些仅用于工程验证，不能与已有正式 C 的指标比较，不构成精度提升证据。

独立重载第 3 轮 checkpoint 的 64 条预测与保存值完全一致，最大绝对差为 0；几何开关恒等式及推理前后 metric 状态不变检查通过。随后从该 checkpoint 成功续训第 4 轮，未再次初始化原型。真实续训检查证明流程可运行；严格的下一步更新等价性由合成输入数值测试验证，不宣称已完成整段真实训练轨迹的等价性对照。

证据：[数值测试](reports/soft-prototype-unit-checks.json)、[独立重载](reports/soft-prototype-reload.json)、[集成检查与训练源码哈希核对](reports/soft-prototype-integration.json)。训练目录为 `runs/soft-prototype-integration-20261206/`，续训目录为 `runs/soft-prototype-resume-20261206/`。

## 使用方式

数值测试：

```powershell
& .venv/Scripts/python.exe scripts/test_soft_prototypes.py
```

核对已完成运行（不训练）：

```powershell
& .venv/Scripts/python.exe scripts/check_soft_prototype_run.py --run runs/soft-prototype-integration-20261206 --reload reports/soft-prototype-reload.json --resume runs/soft-prototype-resume-20261206 --output reports/soft-prototype-integration.json
```

短程检查（输出目录必须不存在）：

```powershell
& .venv/Scripts/python.exe scripts/run_mosi_matrix.py --config experiments/mosi_soft_prototypes.json --output runs/soft-prototype-smoke-new --variants S7 --seeds 1111 --smoke --execute
```

独立重载：

```powershell
& .venv/Scripts/python.exe scripts/verify_geometry_checkpoint.py --checkpoint runs/soft-prototype-integration-20261206/best.pt --output runs/soft-prototype-reload-new.json
```

准备正式计划（不启动训练）：

```powershell
& .venv/Scripts/python.exe scripts/run_mosi_matrix.py --config experiments/mosi_soft_prototypes.json --output runs/soft-prototype-plan-new --variants C S7 S7_no_semantic S7_no_compact
```

配置中的默认超参是待检验的起点，未根据此次限批测试指标调参。正式比较前仍需补齐持久硬分配、预热及归一化匹配对照，固定验证集调参预算，再进行预定种子的训练。现有配置里的 C/S7 比较只衡量整组方法变化，不能单独归因于软分配。

原有 `diagnose_triplets.py` 和 `diagnose_validation_geometry.py` 是针对旧基线目标的历史诊断，不用于 soft prototype checkpoint；新目标使用训练日志和本页的专用测试。
