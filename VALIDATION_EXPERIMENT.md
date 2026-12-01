# MOSI：仅依据验证集选模

本页记录历史实验。新工程入口使用独立运行目录和完整种子控制，见 [工程验证与命令](ENGINEERING_VALIDATION.md)；以下旧命令/路径保留用于解释历史结果。

核查更正：这是本项目采用的评估协议，论文只明确早停 patience=10，未明确 checkpoint 保存规则。已完成[论文一致性核查](PAPER_CONSISTENCY.md)，随后按用户要求开展[三元组对照](TRIPLET_EXPERIMENT.md)；本实验不称为严格论文复现。

本次只调整评估协议，保留上一实验的几何修复、MMC 损失、网络、数据、随机种子及训练超参数。目标是建立后续算法对照的统一基线，不以测试集指标是否提高来决定是否采用此协议。

2026-11-30 已完成：第 28 轮早停，选择第 18 轮，验证 MAE **0.6828971**，测试 MAE **0.7171672**。686 条测试预测在独立进程重载后完全一致。

## 结果

比较对象为上一轮“已修复几何评估、仍按官方联合规则选模”的实验。两次日志的全部 28 个验证 MAE 在四位小数精度上一致；联合规则选择第 16 轮，新规则选择验证 MAE 更低的第 18 轮。测试成绩下降，但不能因此改回用测试集帮助选择模型。

| 指标 | 几何修复＋联合选模 | 仅验证集选模 | 论文表 1 |
|---|---:|---:|---:|
| 选中轮次 | 16 | 18 | 未确认 |
| MAE ↓ | 0.699220 | 0.717167 | 0.683 |
| Corr ↑ | 0.802187 | 0.786832 | 0.802 |
| Acc-5 ↑ | 53.64% | 52.92% | 56.42% |
| Acc-7 ↑ | 46.94% | 45.48% | 48.98% |
| Acc-2 all ↑ | 82.80% | 82.51% | 84.64% |
| Acc-2 non0 ↑ | 84.76% | 84.15% | 86.78% |
| F1 all ↑ | 82.70% | 82.45% | 84.75% |
| F1 non0 ↑ | 84.72% | 84.14% | 86.89% |

新协议下 MAE 比上一实验增加 0.017947，比论文高 0.034167；Acc-5/7 比论文分别低约 3.50 个百分点。这是后续 MMC 算法对照的基线，不是已达到论文指标的复现结果。论文数值沿用根目录主文表 1 的核查记录，不能据本次实验推断作者实际采用的选模代码版本。

高精度结果见 `reports/mosi-validation-reload.json`，日志级逐轮对照见 `reports/mosi-validation-comparison.json`。后者的二分类差值受原日志四位小数精度限制。

## 协议

- `src/main.py` 默认 `--selection_rule validation`。
- 每轮训练后只计算验证 MAE，scheduler、早停和 checkpoint 保存均只依赖验证集。严格改善才更新最优状态，相等时保留先前轮次。
- 保存完整网络、度量矩阵和聚类缓存。训练阶段的 checkpoint 不包含测试预测或测试指标。
- 训练结束后恢复验证最优 checkpoint，执行一次测试集评估；测试预测单独写入 `.test-predictions.pt` 文件。
- 默认 MOSI checkpoint 为 `pre_trained_models/mosi_validation_full.pt`。原 `best_model.pt`、`mosi_geometry_full.pt` 和此前运行日志保留。
- `--selection_rule official_joint` 保留上一实验的联合选模行为，仅用于历史对照。观测脚本 `run_geometry_experiment.py` 为兼容历史命令，仍默认这个旧模式；新实验须明确传入 `--selection-rule validation`。

同样使用全量 MOSI（1284/229/686）、batch 64、seed 1111、epoch 上限 200、patience 10，其余参数不变。MMC 簇间样本定义等论文/代码差异尚未修改。本次仍只有一个随机种子，也没有实现精确断点续训。

## 验证证据

- 588 个训练 batch；28 次验证集遍历共 112 个 batch；训练结束后只有一次测试集遍历，共 11 个 batch。全部 123 个评估 batch 都收到几何模块与中心缓存，预测有限，无几何回退警告。
- 训练时保存的 checkpoint 中测试预测和标签均为空，选模状态只有验证 MAE、耐心计数和规则标识，没有测试 MAE。
- 独立进程恢复第 18 轮 checkpoint 后，再运行相同测试输入做一致性核验；686 条预测最大绝对误差为 **0.0**。这次额外推理只验证恢复正确性，不重新选择模型。
- checkpoint 回归测试覆盖带/不带测试参考预测的保存与恢复；`scripts/check_validation_run.py` 核验测试集遍历次数、选中轮次、验证最低值、重载结果及历史验证曲线。
- 观测脚本总耗时 **254.91 秒**，CUDA 峰值 allocated **4005.47 MiB**。当前每轮不再运行测试集，不应与上一实验直接比较训练性能。
- 之前记录的 5 个实验产物（含两份基线权重、几何修复权重和两份日志）SHA256 均未改变；`official/` 的 20 个文件仍与来源清单一致。

运行统计、协议核验和源码/产物哈希分别见 `reports/mosi-validation-run.json`、`reports/mosi-validation-protocol.json`、`reports/mosi-validation-provenance.json`。本次父提交为 `7077e95`，源码快照存放于 `runs/mosi-validation/`。

## 命令

在项目根目录运行新协议：

```powershell
& .venv/Scripts/python.exe -u scripts/run_geometry_experiment.py --selection-rule validation
```

或直接训练（不生成观测脚本的运行统计）：

```powershell
& .venv/Scripts/python.exe -u src/main.py --dataset mosi --batch_size 64 --num_epochs 200 --patience 10 --seed 1111 --selection_rule validation
```

重载新协议保存的模型，并与训练结束后的参考测试预测核对：

```powershell
& .venv/Scripts/python.exe scripts/verify_geometry_checkpoint.py --checkpoint pre_trained_models/mosi_validation_full.pt --output runs/mosi-validation/reload-check.json
& .venv/Scripts/python.exe scripts/check_validation_run.py
```

本次控制台日志为 `runs/mosi-validation/console.log`。重新训练会更新该协议的 checkpoint、测试预测文件及运行统计；需保留具体运行时先另行归档。代码与小型报告上传 GitHub，模型和原始日志保留本地。

## 下一次算法实验

固定本次验证选模协议，再单独核对并修正 MMC 簇间项的样本定义，保留其他损失权重、归一化和聚类更新规则。先用可手算的小样本确认实现符合论文定义，再跑同配置 MOSI，与本页基线比较；不要同时调整多个因素或依据测试成绩选择实现。算法对照完成后再补充多种子统计。
