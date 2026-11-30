# MMRest 论文复现

本项目用于复现 CVPR 2026 论文 **Multi-Metric Representation Learning Strategy Based on Clustering for Fine-Grained Multimodal Sentiment Analysis**。

## 当前状态

已下载官方源码与补充材料，完成源码审计和离线参数核算。尚未完成训练环境安装、数据准备或训练验证；官方公开代码存在运行问题及论文与实现的差异，详见 [复现说明](REPRODUCTION.md)。

## 项目文件

- `official/`：官方提交 `f83742052509769d488b5a204003a53cf1e60967` 的原始源码快照。
- `SOURCE_MANIFEST.json`：源码文件校验值和来源信息。
- `REPRODUCTION.md`：论文与代码对照、运行问题、数据要求、训练配置及验收步骤。
- `environment.repro.yml`：待安装验证的精简环境配置。
- `audit_official.py`、`audit_results.json`：离线参数及调用签名核查脚本与结果。
- 根目录 PDF：论文主文与补充材料。

## 分支约定

- `main`：初始复现基线及后续审核通过的改动。
- `codex/reproduce`：复现工程修复、环境配置和训练工作分支。

保留 `official/` 原始快照作为对照。数据、权重、训练日志和临时文件不提交到 Git。

## 来源

官方仓库：[hurriedpi/MMRest](https://github.com/hurriedpi/MMRest)。官方源码的 MIT 许可保留在 [official/LICENSE](official/LICENSE)。论文及补充材料的权利归其各自权利人所有。
