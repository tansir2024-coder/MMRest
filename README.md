# MMRest 论文复现

本项目用于复现 CVPR 2026 论文 **Multi-Metric Representation Learning Strategy Based on Clustering for Fine-Grained Multimodal Sentiment Analysis**。

## 当前状态

已完成环境和 MOSI/BERT 数据准备，并在 `src/` 工作副本中仅适配路径、补齐日志方法后，跑通一轮全量 MOSI 训练、验证和测试。结果见 [官方运行验证](OFFICIAL_SMOKE.md)。这不是论文指标复现；保留的算法和评估差异见 [复现说明](REPRODUCTION.md)。环境与数据使用方法分别见 [环境说明](ENVIRONMENT.md)、[数据准备](DATA.md)。

## 项目文件

- `official/`：官方提交 `f83742052509769d488b5a204003a53cf1e60967` 的原始源码快照。
- `src/`：只适配本地路径并补齐缺失日志方法的运行副本。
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
