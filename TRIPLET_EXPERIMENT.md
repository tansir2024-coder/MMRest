# MOSI：论文三元组定义对照

本页记录历史单种子实验。当前工程入口、seed 协议和输出路径已更新；新运行请按 [工程验证中的命令](ENGINEERING_VALIDATION.md)，不要将下文历史 checkpoint 路径误当成新运行输出。

后续的[固定输入损失分项诊断](TRIPLET_DIAGNOSTICS.md)分析了两种定义的有效约束及梯度尺度，不增加新的训练结果，也不更改本页实验配置。

本实验按用户要求实现论文列出的簇间三元组集合，并与原簇归属实现比较。它是单项公式候选复现，不是新模型设计，也不宣称已解决论文中的其他冲突和未披露约定。

已完成一次全量 MOSI 训练：第 17 轮早停，恢复第 7 轮验证最优模型，测试 MAE **0.7242718**。相同协议的原始损失版本 MAE 为 **0.7171672**。本次 Corr 提高，但 MAE、Acc-5/7 等指标下降，没有显示整体改善。

## 最终结果

准确率/F1 为百分数。前两列使用完全相同的验证选模协议，第三列仅作原始官方逻辑历史参考，第四列是已核查的论文表 1。

| 指标 | 原簇归属，同协议 | 论文三元组，同协议 | 最初官方逻辑 | 论文表 1 |
|---|---:|---:|---:|---:|
| 选中轮次 | 18 | 7 | 16 | 未确认 |
| MAE ↓ | 0.717167 | 0.724272 | 0.699462 | 0.683 |
| Corr ↑ | 0.786832 | 0.795576 | 0.802221 | 0.802 |
| Acc-5 ↑ | 52.92 | 52.48 | 53.21 | 56.42 |
| Acc-7 ↑ | 45.48 | 44.46 | 46.50 | 48.98 |
| Acc-2 all ↑ | 82.51 | 82.36 | 82.94 | 84.64 |
| Acc-2 non0 ↑ | 84.15 | 84.15 | 84.91 | 86.78 |
| F1 all ↑ | 82.45 | 82.27 | 82.85 | 84.75 |
| F1 non0 ↑ | 84.14 | 84.11 | 84.87 | 86.89 |

与同协议原实现相比：MAE 增加 **0.007105**，Corr 增加 **0.008744**，Acc-5 降低 **0.4373 个百分点**，Acc-7 降低 **1.0204 个百分点**。与论文相比：MAE 高 **0.041272**，Acc-5/7 分别低 **3.94/4.52 个百分点**。

这里只测试 seed=1111 一次，没有调参或挑选测试最优轮次。结果说明本次配置下，单独替换三元组集合没有恢复论文指标；不能据此否定论文集合定义，也不能认定找到差距的唯一原因。其余已知公式/实现差异和作者未披露约定仍然存在。

日志级完整曲线与差值见 `reports/mosi-triplet-comparison.json`；高精度新指标见 `reports/mosi-triplet-reload.json`。前者 F1/Acc-2 的差值来自四位小数日志，精确值应以重载报告为准。

## 唯一算法变量

`--triplet_rule cluster` 保留官方条件：样本属于簇 i，所有 j != i 的簇均作为负中心。

`--triplet_rule paper` 按主文第 4 页式 (9) 前的 T 定义以及第 5 页式 (10)–(11)：样本七档情感类别等于中心 i 的投票类别，且不同于中心 j 的投票类别。所有满足条件的中心组合都参与求和；不额外要求样本属于 i 的 receptive field。同情感类别的多个中心不合并，也不会互相作为负中心。

具体原文位置和解释边界见 [一致性核查](PAPER_CONSISTENCY.md)。本次保留 `1/(3B)` 的整体 MMC 归约、簇内配对、v1/v2/xi/alpha、几何公式、上一批中心缓存、初始化和优化器。因为这些内容有其他未确认问题，本次不能命名为“严格论文版”。

默认 `triplet_rule` 仍为 `cluster`；论文候选需显式开启。checkpoint 记录此选项，旧 checkpoint 缺少该字段时恢复为 `cluster`。新文件为 `pre_trained_models/mosi_validation_paper_full.pt`，不覆盖原实验。

## 公平比较的对象

主对照使用此前 `ae5b7c8` 的验证集选模实验：原始簇归属定义、已修复几何评估、仅按验证 MAE 保存完整模型，测试 MAE 为 0.7171672。复用该已完成运行，不另选更好的种子或轮次。新实验采用完全相同的 MOSI 数据、BERT、依赖版本、seed 1111、batch 64、epoch 上限 200 和 patience 10，训练后恢复验证最优模型，再评估测试集。

最初 MAE 0.6994616 的官方逻辑基线也可作为历史参考，但它同时存在几何评估缺失和测试参与选模。不能将新实验与它的差值全部归因于三元组修改。

## 实现验证

`scripts/test_triplets.py` 以固定的一维样本与中心隔离聚类随机性，检查完整 MMC loss 以及对特征、M0、Delta_M 的梯度：

- 独立逐项枚举论文定义，核对同标签多中心、簇内少数类别/投票平票、没有异类中心、单簇四种情形。
- 同时导入未修改的官方 `PyMMLCNLoss`；`cluster` 模式在这四个用例中与其 loss 和梯度逐值完全相等。
- 六样本反例的原始簇间和为 0 / 800，加 v1=0.8 并除以 N=6 后，完整损失差为 106.6667，与实际实现一致。
- checkpoint 测试覆盖 `paper` 选项保存/恢复，以及没有该字段的旧文件按 `cluster` 恢复。

实际运行另通过以下核验：

- 357 个训练 batch 和 357 次 MMC loss 计算，损失与预测有限；68 个验证 batch 加 11 个最终测试 batch，全部收到几何模块/缓存，无几何回退警告。
- 共 17 轮训练，只在恢复验证最优模型后遍历一次测试集。最佳验证 MAE 为 0.6997397927；选模核验通过。
- 新进程重载 checkpoint 后，全部 **686 条测试预测最大绝对误差为 0.0**，恢复的 `triplet_rule` 为 `paper`。
- 直接读取两份完整 checkpoint 的配置，补上旧文件默认 `triplet_rule=cluster` 后，训练配置和度量配置的差异都**只有 triplet_rule**。见 `reports/mosi-triplet-controls.json`。
- 运行总耗时 150.59 秒，CUDA 峰值 allocated 4005.47 MiB；由于早停轮次不同，总耗时不用于推断算法速度变化。
- 原官方快照 20 个文件及已记录的历史实验产物 SHA256 均保持不变。本次源码/产物哈希见 `reports/mosi-triplet-provenance.json`，源码快照在 `runs/mosi-validation-paper/experiment-source.zip`。

协议核验和运行计数分别见 `reports/mosi-triplet-protocol.json`、`reports/mosi-triplet-run.json`。代码保留两个可切换模式，不因本次测试成绩自动改变默认值。

## 重跑命令

项目根目录下运行：

```powershell
& .venv/Scripts/python.exe scripts/test_triplets.py
& .venv/Scripts/python.exe -u scripts/run_geometry_experiment.py --selection-rule validation --triplet-rule paper
& .venv/Scripts/python.exe scripts/verify_geometry_checkpoint.py --checkpoint pre_trained_models/mosi_validation_paper_full.pt --output runs/mosi-validation-paper/reload-check.json
& .venv/Scripts/python.exe scripts/check_validation_run.py --run-dir runs/mosi-validation-paper --baseline-log runs/mosi-validation/console.log --output reports/mosi-triplet-protocol.json
```

直接训练等价命令为：

```powershell
& .venv/Scripts/python.exe -u src/main.py --dataset mosi --batch_size 64 --num_epochs 200 --patience 10 --seed 1111 --selection_rule validation --triplet_rule paper
```

再次运行会更新论文候选的 checkpoint、测试参考预测和运行统计。若需保留多次实验，先归档对应产物。新实验原始日志位于 `runs/mosi-validation-paper/`；权重及原始日志保留本地，不上传 GitHub。
