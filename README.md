# MMRest 论文复现

本项目用于复现 CVPR 2026 论文 **Multi-Metric Representation Learning Strategy Based on Clustering for Fine-Grained Multimodal Sentiment Analysis**。

## 当前状态

截至 2026-12-07，已完成本地环境与 MOSI/BERT 数据准备、官方代码运行验证、几何评估与完整 checkpoint 修复，以及 A/B/C 和论文三元组规则的正式三种子对照。后续已实现可学习原型、软分配和自适应簇门控，并完成验证集探索实验。

`main` 保留初始源码审计基线，本页提供项目进展与分支导航；运行代码、实验配置和完整报告请查看对应工作分支。

| 阶段 | 已完成工作 | 结果与说明 |
|---|---|---|
| 工程复现 | 环境与数据准备、评估调用修复、完整状态保存与独立重载 | 正式实验只按验证 MAE 选模，恢复最佳模型后测试 |
| A/B/C 对照 | 基础融合 / 加 MMC / 再加几何分支，各三个固定种子 | 测试 MAE 均值分别为 0.7266 / 0.7138 / 0.7136 |
| C_paper 对照 | 将 C 的簇间三元组改为论文情感标签规则 | 测试 MAE 均值 0.7320；二分类指标略升，MAE 与 Acc-5/7 未改善 |
| 原型与门控探索 | 硬/软分配、路由 L2 规范化、三种子复核、自适应簇数与固定 6 簇对照 | 部分验证集对照出现收益，尚未证明稳定的测试集提升 |

论文报告的 MOSI MAE 为 0.683，目前正式复现结果尚未达到该成绩。论文与代码仍有已记录的公式和协议差异；改进阶段的验证集指标不能直接与上述测试集指标比较。

## 实验记录

- [复现分支与运行说明](https://github.com/zuotian1012/MMRest/tree/reproduce)
- [A/B/C 正式三种子结果](https://github.com/zuotian1012/MMRest/blob/reproduce/MOSI_ABC_RESULTS.md)
- [C_paper 正式三种子对照](https://github.com/zuotian1012/MMRest/blob/reproduce/TRIPLET_MULTISEED_RESULTS.md)
- [论文与代码一致性核查](https://github.com/zuotian1012/MMRest/blob/reproduce/PAPER_CONSISTENCY.md)
- [改进分支与最新进展](https://github.com/zuotian1012/MMRest/tree/improvement)
- [原型路由三种子研究](https://github.com/zuotian1012/MMRest/blob/improvement/PROTOTYPE_MULTISEED.md)
- [自适应簇数设计与实验](https://github.com/zuotian1012/MMRest/blob/improvement/ADAPTIVE_K.md)
- [固定 6 簇匹配对照](https://github.com/zuotian1012/MMRest/blob/improvement/FIXED6_CONTROLS.md)

## 项目文件

- `official/`：官方提交 `f83742052509769d488b5a204003a53cf1e60967` 的原始源码快照。
- `SOURCE_MANIFEST.json`：源码文件校验值和来源信息。
- `REPRODUCTION.md`：初始复现审计说明；最新运行与核查记录见 `reproduce` 分支。
- `environment.repro.yml`：初始精简环境配置；已验证环境与安装方法见 `reproduce` 分支的 `ENVIRONMENT.md`。
- `audit_official.py`、`audit_results.json`：离线参数及调用签名核查脚本与结果。
- 根目录 PDF：论文主文与补充材料。

## 分支约定

- [`main`](https://github.com/zuotian1012/MMRest/tree/main)：初始源码审计基线与项目导航。
- [`reproduce`](https://github.com/zuotian1012/MMRest/tree/reproduce)：复现工程修复、环境配置及正式 MOSI 对照实验。
- [`improvement`](https://github.com/zuotian1012/MMRest/tree/improvement)：可学习原型、路由与自适应簇数改进实验。

保留 `official/` 原始快照作为对照。数据、权重、训练日志和临时文件不提交到 Git。

## 来源

官方仓库：[hurriedpi/MMRest](https://github.com/hurriedpi/MMRest)。官方源码的 MIT 许可保留在 [official/LICENSE](official/LICENSE)。论文及补充材料的权利归其各自权利人所有。
