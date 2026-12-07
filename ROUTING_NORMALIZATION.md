# 路由空间 L2 规范化：单变量方案检验

后续已完成 [三种子复核](PROTOTYPE_MULTISEED.md)：L2D 的单种子明显改善未在两个新增种子上稳定复现。本页保留最初单种子试验的记录。

2026-12-06。继 [H7/S7/D7 诊断](PROTOTYPE_CONTROLS.md) 后，检验向量长度差异是否干扰分配。此前三组的 argmax 模态可辨识率为 100% / 97.48% / 100%。本轮不学习 k，不加模态一致性约束，不调情感辅助系数，不读取测试集。

## 完成结果

三组规范化训练全部完成，并与历史 raw 对照逐项核对配置、预热和原始初始化。三组内部训练源码一致；跨轮配置只新增 route_norm=l2（以及输出目录）。历史 raw 与新 L2 共六份 checkpoint 均在当前代码下独立重载全部 229 条验证预测，最大绝对差均为 0。测试评估次数为 0，数据读取守卫只允许训练/验证缓存。

| 版本 | 原路由验证 MAE ↓ | L2 路由验证 MAE ↓ | L2 减原路由 | L2 最佳 / 结束 epoch |
|---|---:|---:|---:|---:|
| H7 硬分配 | .674390 | .671778 | −.002611 | 19 / 29 |
| S7 可微软分配 | .680893 | .680856 | −.000037 | 18 / 28 |
| D7 软权重、切断分配梯度 | .688858 | .670465 | −.018393 | 19 / 29 |

| 版本 | 验证 Acc-5 原→L2 (%) | 验证 Acc-7 原→L2 (%) | argmax 模态可辨识率 原→L2 (%) |
|---|---:|---:|---:|
| H7 | 53.71 → 57.21 | 44.54 → 48.47 | 100.00 → 100.00 |
| S7 | 54.59 → 55.46 | 45.85 → 44.54 | 97.48 → 98.99 |
| D7 | 57.21 → 58.08 | 48.03 → 49.34 | 100.00 → 100.00 |

在本种子下，D7 的验证指标改善较明显，H7 的 MAE 小幅改善，S7 的 MAE 几乎不变且 Acc-7 下降。不能把这个结果概括成“规范化让可学习分配变好”。原路由下 S7 的 MAE 优于 D7，规范化后排序反转；这只是分配梯度与路由度量可能存在相互影响的线索，不是已证实的机制。

规范化没有缓解模态分离。S7 的软权重模态可辨识率从 62.40% 升至 80.39%，argmax 从 97.48% 升至 98.99%；H7/D7 的 argmax 仍完全区分模态。这支持“仅去除向量长度不足以解决当前分离”的判断，但不证明模态分离本身必然导致预测变差，也不能据此确定均值偏移、坐标不对齐或其他因素中哪个是主因。

没有观察到全部塌缩为单簇。L2 H7/S7/D7 的概率质量有效使用数分别为 4.441/5.540/6.241，argmax 有占用原型数为 6/7/6。软权重的有效使用数增加不等于情感结构更好。L2 S7 最佳轮次首 batch 中，情感项到特征接口的梯度仍仅为任务项的约 0.083%，到中心约为 3.80%；这依然只是局部尺度诊断。

**当前处理：保持默认 route_norm=none，将 l2 保留为实验开关，不追加自适应 k。** 下一步更有依据的是先用预定多种子核验 raw/L2 与 S7/D7 的交互，尤其是 D7 的改善是否稳定，再决定是否改变分配目标。暂不以这个种子的最佳验证成绩直接选定最终模型。

本轮和上轮使用同一验证集，且该验证集同时负责选模；连续设计试验存在对验证集选优的影响。因此不宣称显著性或独立泛化提升。尚未启动正式三种子或测试集评估。

证据：[规范化三组完整检查](reports/prototype-l2-controls-20261206.json)、[与原路由逐项配对结果](reports/routing-normalization-20261206.json)。原始日志、权重、验证预测及六份重载记录位于 `runs/prototype-l2-20261206/`。

## 预定方案与解释边界

新增 `--prototype_route_norm l2`；默认 `none` 保留旧行为。路由采用

`u(z) = z / max(||z||_2, 1e-6)`

`distance(z,c) = mean_d((u(z)-u(c))^2) / s`

`s` 是预热训练特征经同一变换后的平均逐维方差，下限 1e-6，初始化后冻结并保存。温度仍为 1。非零向量下距离与余弦距离成比例；零向量按上述 eps 定义，不声称具有方向。

仍然只在原始训练特征上做一次单线程 K-means，原始初始中心与初始情感值保持和上轮逐位一致。规范化不增加学习参数，也不拟合验证/测试统计。之后根据 H7/S7/D7 分别采用 one-hot、可微 softmax、detach softmax。

只在路由距离中变换特征与中心，不原地修改存储的中心。簇内/簇间原始度量、间隔、矩阵正则、情感目标、几何推理及 gamma 均保持原实现。紧致项按定义使用路由距离，因此也变为规范化距离；损失形式和系数不变，但该项的数值和梯度会改变。路由尺度 `s` 一并在新空间校准，这是一整套规范化距离方案，不能把结果全部归因于单纯去掉向量长度，或声称温度的实际数值效应完全相同。

不同模态可能存在方向、均值或语义坐标差异，逐样本 L2 规范化不能保证消除这些差异。保留原始初始化是为了控制实验因素；本轮没有验证“在归一化空间重新聚类初始化”的变体。

此改动只作用于训练目标中的原型路由及其诊断。实际预测仍由原有 raw 局部度量选取两个几何中心；训练和推理的中心选择规则尚未统一，也没有将整个推理流程改成余弦路由。

## 运行协议

MOSI 训练 1284 条、验证 229 条，seed=1111，固定 k=7。batch=64、update_batch=1、预热 1 epoch、最多 200 epoch、patience=10、eta=.01、gamma=.05、temperature=1、semantic=1、compact=.1；仅验证 MAE 选模。从初始化后开始选模，恢复最佳状态后只重新评估验证集。三组全程 `skip_test=True`。

每轮全训练集诊断及首 batch 梯度诊断沿用上轮协议；规范化版本的中心间距统计在路由空间计算。独立重载时另外计算软权重和 argmax 模态组成，防止把概率变软误判为模态对齐。

比较对象是上一轮预先定义的 raw H7/S7/D7。规范化三组必须使用相同源码、相同预热和原始初始化；与历史对照的配置只允许 route_norm 和输出目录不同。历史 checkpoint 还会用当前代码独立重载，确认默认路径兼容。此轮不是多种子或独立测试证据，不因单个结果改权重或追加挑选种子。

## 检查与复查

新增测试覆盖：正比例缩放每个样本和中心时 L2 分配不变，路由尺度公式、零向量有限梯度、原始几何中心不被归一化、旧 raw 分配逐位一致、新 checkpoint 模式重载、历史 checkpoint 缺失字段时回退为 raw。原型/控制/旧 checkpoint 回归测试通过。

```powershell
& .venv/Scripts/python.exe scripts/test_routing_normalization.py
& .venv/Scripts/python.exe scripts/run_mosi_matrix.py --config experiments/mosi_prototype_l2.json --output runs/prototype-l2-new --variants H7 S7 D7 --execute
```

产物目录：`runs/prototype-l2-20261206/`。独立重载及统计命令：

```powershell
& .venv/Scripts/python.exe scripts/verify_prototype_validation.py --checkpoint runs/prototype-l2-20261206/H7/1111/best.pt --output runs/prototype-l2-20261206/reload/H7.json --diagnose_train
& .venv/Scripts/python.exe scripts/compare_prototype_controls.py --runs runs/prototype-l2-20261206 --output reports/prototype-l2-controls-20261206.json
```

S7/D7 按同样方式独立重载；历史 raw checkpoint 重载保存到新目录的 `raw-reload/`。最终配对汇总：

```powershell
& .venv/Scripts/python.exe scripts/compare_routing_normalization.py --raw_runs runs/prototype-controls-deterministic-20261206 --l2_runs runs/prototype-l2-20261206 --raw_report reports/prototype-controls-20261206.json --l2_report reports/prototype-l2-controls-20261206.json --output reports/routing-normalization-20261206.json
```
