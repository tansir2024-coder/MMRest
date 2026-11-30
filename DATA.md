# MOSI 数据与 BERT 权重准备

2026-11-30 已完成首次 MOSI 实验所需文件的下载与检查。数据和预训练权重保存在本机，已被 Git 忽略；仓库只保存来源、检查脚本和校验结果。MOSEI 尚未下载，留待 MOSI 流程跑通后准备。

## 本地文件

| 文件 | 用途 | 大小 |
|---|---|---:|
| `official/MMRest/datasets/MOSI/mosi_data_noalign.pkl` | 非对齐音视频特征、标签、样本 ID | 340,956,297 字节 |
| `official/MMRest/datasets/MOSI/MOSI-label.csv` | 文本、标签、视频/片段 ID 和 split | 217,449 字节 |
| `pretrained/bert-base-uncased/model.safetensors` | BERT 预训练权重 | 440,449,768 字节 |
| 同目录 `config.json`、`vocab.txt`、`tokenizer.json`、`tokenizer_config.json` | 模型配置与分词器 | 已下载 |
| 同目录 `LICENSE`、`README.md` | 模型许可与说明 | 已下载 |

## 来源与完整性

MOSI 来自 MMRest 和 MMIM 官方 README 链接的同一 [Google Drive MOSI 文件夹](https://drive.google.com/drive/folders/1zEykzszVY1h8QRotCLQSK1qzTrePa_6P)：

- `mosi_data_noalign.pkl`：文件 ID `1i_IK8-HuQSvC9xuewvQhFOWPUhSMcsgn`。
- `MOSI-label.csv`：文件 ID `15OLx-t3MJ6rOaFqtPR1tb8LqiUG39czQ`。

特征文件已检查 HTTP 分段范围、最终文件长度、反序列化及下述数据语义。其 SHA256 为本地记录值，未取得作者独立发布的哈希，不能把本地哈希等同于作者认证。

BERT 来自 [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)，固定版本 `86b5e0934494bd15c9632b12f734a8a67f723594`。权重已对照官方 LFS SHA256 校验，小文件已对照仓库 Git blob SHA1 校验。权重 SHA256 为 `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`。

所有本地文件的大小和 SHA256 记录在 `data-check.json`。

## 数据检查结果

| split | 样本数 | 视觉数组形状 | 音频数组形状 | 视觉有效长度为 0 |
|---|---:|---|---|---:|
| train | 1284 | 1284 × 500 × 20 | 1284 × 375 × 5 | 1 |
| valid | 229 | 229 × 500 × 20 | 229 × 375 × 5 | 0 |
| test | 686 | 686 × 500 × 20 | 686 × 375 × 5 | 1 |

- 全部 2199 个样本 ID 唯一，split 之间无重叠。
- PKL 的 ID 数组为 N×3，第 1 列是样本 ID，其余列为时间信息；不能将整个 ID 数组展平作样本 ID。
- 已按 ID 将 PKL 与 CSV 对齐，所有标签和 split 一致，文本非空。
- 回归标签范围在 [-3,3]，视觉/音频特征无 NaN 或 Inf，音频没有有效长度为 0 的样本。
- 视觉零长度样本需要在数据加载器中以零帧/有效长度至少 1 的一致方式处理，不能将长度 0 直接交给 packed LSTM；本次未删除或修改原始样本。

已设置离线模式并从本地加载完整预训练 BERT 和 tokenizer，在 RTX 3060 Ti 上完成真实权重的前向计算，输出为 `[1,50,768]`，数值有限。与上一阶段使用随机小型 BERT 的环境检查不同，这次验证了已下载预训练模型的可用性。

## 重新检查

在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe scripts/check_mosi_data.py
```

脚本通过 `local_files_only=True` 加载 BERT，不联网；输出 `data-check.json`。仅对本项目官方来源的 PKL 使用该检查脚本。

## 下一步接入

后续工作副本应将数据根目录指向 `official/MMRest/datasets`，将 tokenizer 和 BERT 的路径统一指向 `pretrained/bert-base-uncased`，并以项目根目录解析这些相对路径。当前官方源码仍包含作者机器路径，尚未完成路径接入和完整训练验证。
