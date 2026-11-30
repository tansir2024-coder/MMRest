# 官方代码运行验证

本页记录提交 `33c71be` 的历史运行；当前 `src/` 已包含后续评估和 checkpoint 修复，见 [几何分支修复实验](GEOMETRY_EXPERIMENT.md)。再次执行 smoke 脚本将使用当前源码。

2026-11-30 实测：原始快照在本机不能直接启动；接入本地数据/BERT 路径并补齐一个缺失日志方法后，在 RTX 3060 Ti 8GB 上完成 MOSI 一整轮训练、验证、测试和 checkpoint 保存。

## 三次运行

| 运行 | 改动 | 实际结果 |
|---|---|---|
| 原始 `official/MMRest/src/main.py` | 无 | BERT 路径为作者机器的 `/mnt/g/...`，启动时抛出 OSError |
| `src/` 工作副本 | 只替换本地路径 | 21 个训练 batch 完成，轮末因缺少 `_format_cluster_variance_log` 抛出 AttributeError |
| `src/` 工作副本 | 本地路径 + 缺失日志方法 | 退出码 0，完成全部训练、验证、测试和保存 |

未修改官方快照。对工作副本的改动只有 5 个文件，逐行差异见 `reports/official-local.patch`：config 数据根目录、data_loader 与 encoders 的 BERT 路径、create_dataset 的 PKL/CSV 路径，以及 solver 的日志方法。该日志方法仅报告缓存簇数，明确标明没有方差统计。

## 配置与结果

- MOSI：train 1284，valid 229，test 686，全量使用。
- batch size 64，seed 1111，epoch 1；其余保持官方默认设置。
- 21 个训练 batch，主 Adam 和 PSDAdam 各完成 21 次更新。
- 4 个验证 batch、11 个测试 batch。
- 预测和 MMC 损失有限；运行过程中没有 OOM。
- PyTorch 峰值 allocated 4005.5 MiB（约 3.91 GiB），reserved 4404.0 MiB（约 4.30 GiB）。这些值不包含全部桌面/GPU 驱动占用。
- 第二次运行的计时：官方 epoch 计时约 10.08 秒，观测脚本从开始到保存完成约 14.14 秒；数据缓存已存在，不含环境安装/下载时间，也不作为严格性能基准。
- 验证 MAE 0.9870（日志四位小数），测试 MAE 0.8521216、Corr 0.7275956、Acc-5 44.02%、Acc-7 38.05%。只有一轮，用于确认执行，不与论文最终结果作达标比较。

## 保留的官方行为

这次按用户要求检查官方代码能否运行，没有修正算法和评估差异：

- 21 次训练前向中，首批没有中心缓存，之后 20 批具备几何分支所需缓存和度量模块。
- 全部 15 次验证/测试前向都没有传入真正的 `c_sim_loss` 参数，因此跳过几何分支。观测钩子按原始函数签名检查，不纠正这个参数传递。
- 保留原三元组定义、损失归一化、跨 batch 中心缓存、测试 MAE 参与保存条件。
- 保留未使用的大型模块、重复初始化逻辑和现有参数解析类型。
- checkpoint 仍只保存网络 state_dict，不含独立 MMC 模块与中心缓存，不能据此认定完整模型保存/重载正确。

## 本地输出与运行方法

```powershell
# 附带批次/优化器计数的单轮验证
.\.venv\Scripts\python.exe scripts/run_official_smoke.py

# 直接运行最小适配后的官方入口
.\.venv\Scripts\python.exe src/main.py --dataset mosi --batch_size 64 --num_epochs 1 --seed 1111
```

从项目根目录运行。会更新本地日志、检查结果及同名 checkpoint；若需要保留某次结果，应先单独归档。

- `runs/official-smoke/00-original.log`：未修改入口的失败日志。
- `runs/official-smoke/01-paths-only.log`、`01-paths-only.json`：只适配路径时的运行和失败记录。
- `runs/official-smoke/02-minimal-repair.log`、`latest.json`：最小适配后的完整结果。
- `src/logs/`：官方训练器日志。
- `pre_trained_models/best_model.pt`：实际生成的 checkpoint。终端提示的 `MM.pt` 是官方遗留的错误文件名。
- `reports/official-smoke.json`：提交到 Git 的简要运行记录。

`scripts/run_official_smoke.py` 的钩子只观测前向和优化器调用，并对非有限预测/损失报错；不修改输入、损失或输出。完整训练日志和权重仅在本机保存。
