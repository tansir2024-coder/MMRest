# MMRest 论文复现

本项目用于复现 CVPR 2026 论文 **Multi-Metric Representation Learning Strategy Based on Clustering for Fine-Grained Multimodal Sentiment Analysis**。

## 当前状态

2026-12-04 已完成 [C_paper 正式三种子对照](TRIPLET_MULTISEED_RESULTS.md)：仅改变三元组选择规则，三份完整 checkpoint 重载预测一致。平均 MAE/Acc-5/7 未改善，二分类指标有所提高；sum/eq20 正式变体仍未运行。

已完成 [C 固定模型验证集偏置诊断](C_VALIDATION_GEOMETRY.md)：三个 checkpoint 在 gamma=.05 开/关时保持完整状态不变，平均 MAE 几乎不变；记录逐种子分类纠错、新增错误和方向分析，该诊断本身不训练。

2026-12-04 已完成 A/B/C 各三个种子的正式结果验收、九份完整 checkpoint 的全量独立重载，以及 A 组空中心/重复加载边界修复。详见 [正式结果与验证](MOSI_ABC_RESULTS.md)。此前工程配置与短程验证见 [工程验证与实验命令](ENGINEERING_VALIDATION.md)。

已完成[论文一致性核查](PAPER_CONSISTENCY.md)，随后按用户要求实现可切换的论文三元组定义，见[三元组对照实验](TRIPLET_EXPERIMENT.md)。仅验证集选模仍是本项目采用的协议；本次仅对照一个公式差异，不称为严格论文复现。

进一步完成[固定输入损失分项诊断](TRIPLET_DIAGNOSTICS.md)：只读取两个模型与训练集，比较有效约束、实际损失及梯度贡献，不更新参数或调参。

已完成环境、MOSI/BERT 数据准备、官方逻辑基线和几何评估修复实验。当前 `src/` 默认仅按验证 MAE 选模，早停后恢复完整状态并评估一次测试集，见 [验证集选模实验](VALIDATION_EXPERIMENT.md)。此前结果见 [几何分支修复实验](GEOMETRY_EXPERIMENT.md)和[官方运行验证](OFFICIAL_SMOKE.md)。保留的算法差异见 [复现说明](REPRODUCTION.md)。环境与数据使用方法分别见 [环境说明](ENVIRONMENT.md)、[数据准备](DATA.md)。

## 项目文件

- `official/`：官方提交 `f83742052509769d488b5a204003a53cf1e60967` 的原始源码快照。
- `src/`：适配本地路径、补齐日志方法、修复评估传参和 checkpoint，并默认仅按验证集选模的运行副本。
- `SOURCE_MANIFEST.json`：源码文件校验值和来源信息。
- `REPRODUCTION.md`：论文与代码对照、运行问题、数据要求、训练配置及验收步骤。
- `environment.repro.yml`：待安装验证的精简环境配置。
- `requirements-lock.txt`：本机验证后的 Windows/Python 3.8 完整依赖版本。
- `scripts/setup_environment.ps1`、`scripts/check_environment.py`：环境重建与 CUDA 检查脚本。
- `audit_official.py`、`audit_results.json`：离线参数及调用签名核查脚本与结果。
- 根目录 PDF：论文主文与补充材料。

## 分支约定

- `main`：初始复现基线及后续审核通过的改动。
- `codex/reproduce`：复现工程修复、环境配置和训练工作分支。

保留 `official/` 原始快照作为对照，复现改动在 `src/` 中进行。数据、权重、训练日志和临时文件不提交到 Git。

## 来源

官方仓库：[hurriedpi/MMRest](https://github.com/hurriedpi/MMRest)。官方源码的 MIT 许可保留在 [official/LICENSE](official/LICENSE)。论文及补充材料的权利归其各自权利人所有。
