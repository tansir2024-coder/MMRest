# MMRest 复现准备与官方实现核查

2026-12-01 的工程修复状态与短程验证见 [ENGINEERING_VALIDATION.md](ENGINEERING_VALIDATION.md)。本文中对 `official/` 的问题描述是原快照审计，不代表这些问题在当前工作副本中仍未修复。

证据分级与实验身份更正见 [论文一致性核查](PAPER_CONSISTENCY.md)。本文的工程建议不等同于论文明示要求；尤其“仅按验证集选模”属于本项目评估协议，作者的保存规则仍待确认。后续获用户授权，只对照论文三元组定义，见 [三元组实验](TRIPLET_EXPERIMENT.md)。

核查日期：2026-11-30。当前官方快照不能直接作为已验证的论文复现版本：存在确定的运行阻断、训练和评估分支不一致，以及论文与代码的算法差异。后续已完成路径和日志适配、官方逻辑 MOSI 完整训练；当前工作副本又修复了评估传参并补齐 checkpoint，详见 [几何分支修复实验](GEOMETRY_EXPERIMENT.md)。以下关于官方源码的审计结论仍指未修改的 `official/` 快照。

## 来源和本地文件

- 官方仓库：https://github.com/hurriedpi/MMRest
- 固定提交：`f83742052509769d488b5a204003a53cf1e60967`。
- 原始源码：`official/`。Git HTTPS 克隆连接被重置后，从 GitHub API 下载此提交的 ZIP 解压，文件未经修改；这是源码快照，不含 `.git` 历史。
- 主文：根目录原有 CVPR 2026 PDF；方法在第 3–5 页，实验设置在第 6 页，主结果在第 7 页。
- 补充材料：`MMRest_supplemental.pdf`，来自 [CVF 官方补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_Multi-Metric_Representation_Learning_CVPR_2026_supplemental.pdf)，重点为第 1 页 B、E 节。
- `audit_official.py` 和 `audit_results.json`：离线参数计数与调用签名核查。用本机 PyTorch 2.3.0+cu121 的 meta device 构造非 BERT 模块，不下载权重、不分配大模型张量、不训练。
- `SOURCE_MANIFEST.json`：20 个官方文件已逐个对照 GitHub tree 的 blob SHA1 验证一致，同时记录本地 SHA256；所有官方 Python 文件通过 AST 语法解析。实际调用原 argparse 定义已确认 `--v1 0.7` 报 invalid int value。

以下源码位置均相对于 `official/MMRest/src/`。源码审计和参数核算已完成；随后已创建项目 `.venv` 并通过 CUDA 核心运算检查，详见 `ENVIRONMENT.md`。MOSI 数据和 BERT 权重已下载并通过检查，详见 `DATA.md`；MOSEI 尚未下载，也未训练。

## 关键疑点的结论

以下仍是官方快照审计。当前工作副本已修复评估传参和完整状态保存，并默认仅按验证集选模、结束后评估测试集，见 [验证集选模实验](VALIDATION_EXPERIMENT.md)。MMC 样本定义等算法差异仍未改动。

### 几何修正公式

`model.py:223–228` 实现 `r = (uᵀ M0 v) / sqrt(vᵀ M0 v)`，分母平方值截断到至少 1e-12。三模态平均后，`model.py:261` 将 `0.05 * avg_r` 加到 MLP 预测。因此代码支持图 2 的公式，正文公式 (20) 的分子 `uᵀ M0 u` 与实现不一致；补充材料没有对此作勘误。

代码同时计算了基于簇标签的 `base_near + bias` 和 `avg_result`，但它们不参与最终预测。复现时不要把这段未使用的计算误认为模型的输出公式。

### 聚类范围和更新顺序

`solver.py` 先调用 `model(...)`，再将当批文本、视觉、音频特征拼成 `[3B,64]`，调用 `PyMMLCNLoss.forward`。

- 每个训练 batch 都对 `feats.detach().cpu().numpy()` 重新做 CPU K-means，没有全训练集聚类或滑动平均中心。
- sklearn 参数为 `n_init=10, max_iter=100, random_state=0`；`--seed` 不会覆盖这里的 0。
- 簇标签是该簇内七档情感标签的多数票，平票时按 `np.unique` 的升序取第一个。
- 空簇被过滤；`_merge_by_category` 虽然定义，但没有调用，同标签的多个簇不会合并。
- 当批预测读取之前缓存的中心，随后当批 MMC loss 更新缓存。所以首个训练 batch 不加几何项，后续 batch 用上一批中心；跨 epoch 不清空缓存。
- 局部矩阵按 K-means 返回的簇编号存放。跨 batch 没有中心匹配/编号对齐，不能认为同一 `Delta_M[i]` 始终对应同一情感类别。
- 中心从 detach 的 NumPy 特征得到，不对聚类过程和中心反向传播；距离损失仍对原始特征和度量矩阵反向传播。

相关源码：`PyMMLCNLoss.py:217–347`、`model.py:185`、`solver.py:236–241`。

### 验证和测试实际上跳过了几何项

`model.forward` 的尾部参数是 `y=None, c_sim_loss=None`，但 `solver.py:315` 将 `self.c_sim_loss` 作为第九个位置实参传入，实际绑定到 `y`；真正的 `c_sim_loss` 仍为 None。

因此当前公开代码在训练时启用几何项，在验证/测试时不启用。离线签名检查已确认这个绑定关系。改成 `c_sim_loss=self.c_sim_loss` 可以恢复该分支；此时它将使用最近一次训练 batch 的缓存中心，而不是验证/测试标签。这个改动会改变评估结果，需要明确记录，不能把修复版结果称为原始脚本结果。

### MMC 损失还有两处实质差异

1. 主文式 (9)–(11) 按样本情感标签与中心投票标签的相同/不同构造三元组。代码 `PyMMLCNLoss.py:316–332` 按 **K-means 簇归属** 选正中心，其他所有簇都作负中心，即使它们投票标签相同；中心情感标签没有用于这段筛选。这是算法差异，不能只当作排版问题。
2. 代码将整个 MMC 损失（含正则）除以 `N=3B`，而正文式 (12) 没有这个归一化。相似/不相似对各自最多抽取 4000 对；使用无序非自身样本对。样本量和 batch size 会影响损失的实际尺度。

度量矩阵初始均为单位矩阵，实际距离为 `M0 + Delta_M[i] + 0.01 I`。`optimizers.py` 使用 PSDAdam 更新并进行对称化、特征分解、负特征值截断。异常回退最终只保证对称/对角项截断时，不构成严格的半正定保证，应记录是否触发。

### 0.37M 参数量的统计范围

按源码注释中的输入维度（文本 768、视觉 20、音频 5）及默认网络配置，离线计数得到：

| 统计范围 | 参数数 |
|---|---:|
| forward 实际使用的非 BERT 模块 | 372,745 |
| 独立 MMC 度量矩阵，k=7、d1=64 | 32,768 |
| 上两项合计 | 405,513 |
| 模型注册的全部非 BERT 模块 | 197,569,216 |

0.37M 与“forward 使用的非 BERT 模块、排除独立 MMC 矩阵”的计数吻合，这是根据代码数值作出的推断，作者没有明确解释统计口径。BERT 并未冻结，训练器为其设置了独立学习率。

注册参数远大于 0.37M 是因为模型构造函数保留了未调用的 Clip/TFN 等模块，仅 `tfn_tv/tfn_ta/tfn_av` 就各有 65,545,472 个参数。它们不在 forward 中使用，但占用参数存储、初始化和 checkpoint 空间。清理这些模块还可能改变随机数消耗及初始化结果，需要记录；不能认为删除后相同 seed 就一定得到相同轨迹。实际数据输入维度仍须下载后验证。

## 正式训练前需要处理的问题

| 优先级 | 问题及位置 | 处理方式 |
|---|---|---|
| 阻断 | `solver.py:277,340` 调用未定义的 `_format_cluster_variance_log` | 实现或移除该日志调用；否则 MOSI 至迟第一轮末失败，MOSEI 可能在轮内日志处失败 |
| 阻断 | 两处 BERT 路径及四处数据路径是作者机器上的 `/mnt/...` | 统一参数化成本地路径 |
| 阻断 | `config.py:100–107` 将 v1/v2/xi/alpha_ 定义为 int | 改为 float；默认的浮点常量可以保留，但 CLI 的 `--v1 0.7` 会被拒绝 |
| 结果 | 验证调用参数错位 | 使用关键字传参，验证几何分支确实运行 |
| 协议 | `solver.py:360` 同时要求验证改善和测试 MAE 改善才保存 | 本项目另设仅验证集选模协议；论文未明示保存规则，不能将这项调整称为已确认的论文修复 |
| 结果 | `utils/tools.py:15–20` 只保存 `model.state_dict()` | 另存 MMC 矩阵和缓存中心、簇标签、配置；续训还需 optimizer/scheduler/RNG 状态 |
| 结果 | MOSEI `create_dataset.py:313` 用 `index=i` 配对 CSV 文本和特征 | 下载数据后逐条核对 ID、顺序、split、标签，不能仅依据行数 |
| 工程 | `--data_path` 没有接入 Config 实际路径 | 配置一个统一的数据根目录 |
| 工程 | `main.py` 强制 cuda:0、CUDA 默认张量；DataLoader 使用 CUDA generator | 先做真实 batch 冒烟测试，避免直接迁移到 CPU；跨版本兼容需验证 |
| 工程 | 每 batch 都 zero_grad，`update_batch>1` 不构成正确梯度累积 | 保持 update_batch=1；不能用现有选项代替降低 batch 后的有效累积 |
| 工程 | 初始化循环缩进使先前参数被反复 Xavier 初始化 | 先记录现有行为；任何清理都应单独标记，避免无意改变基线 |

此外，MOSI 的 `print(label.sort())` 会原地沿最后一维排序；对单列回归标签通常无影响，但不应在多列标签上无审查保留。MOSEI 缓存文件名是 `trainsss.pkl`，不是 MOSI 的 `train.pkl`。原仓库没有提供独立完整推理入口。

## 环境

官方 `environment.yml` 是包含大量无关依赖的 Windows 全环境导出：Python 3.8.20、PyTorch 2.4.1/CUDA 12.4、NumPy 1.23.5、pandas 2.0.3、scikit-learn 1.3.2、SciPy 1.10.0、transformers 4.46.3、tokenizers 0.20.0。

该文件存在明显需要调整之处：

- 环境名实际是 `pytorch`，README 却写 `conda activate MMRest`；末尾 prefix 固定为作者的 `D:\anaconda3\envs\pytorch`。
- 混入 CUDA 10.2 和 12.4 包，以及大量 notebook、图像、病理等无关依赖。
- torchvision 固定为 0.20.0，而 PyTorch 官方为 torch 2.4.1 提供的配套版本是 0.19.1；0.20.0 配套 torch 2.5.0。[官方安装版本表](https://pytorch.org/get-started/previous-versions/)

根目录 `environment.repro.yml` 是据直接 import 精简的 Conda 候选环境：保留主要数值库版本、修正 torchvision 配套、取消作者路径。该 Conda 方案尚未执行求解或安装。本机实际已使用 uv/venv 安装同版本核心依赖，完整安装版本在 `requirements-lock.txt`，CUDA 检查结果在 `environment-check.json`。

本机检查：Windows，RTX 3060 Ti 8GB，驱动 610.88；当前 shell 找不到 conda。系统 Python 3.11 中存在 torch 2.3.0+cu121，但没有 transformers，不是论文环境。论文硬件为 RTX 4070 Ti SUPER 16GB；表 4 的 4.4GB 是作者配置下的测量，不能保证当前未清理快照在 8GB 卡上有相同占用。

保持正式 MOSI batch=64、MOSEI batch=128 为目标；先清理确认未使用的模块并测显存，再判断硬件是否够用。若改变 batch、精度或梯度累积，必须记录，因为 batch 直接影响 K-means 和 MMC 配对。

## 数据和预训练模型

README 提供 [Google Drive](https://drive.google.com/drive/folders/1djN_EkrwoRLUt7Vq_QfNZgCl_24wBiIK) 和 [百度网盘](https://pan.baidu.com/share/init?surl=Wxo4Bim9JhNmg8265p3ttQ)，提取码 `g3m2`。MOSI 文件已从该 Google Drive 下载并检查，具体来源和校验值见 `DATA.md`、`data-check.json`。

计划目录如下，需先修复 `create_dataset.py` 的绝对路径才能按此读取：

```text
official/MMRest/datasets/
  MOSI/
    mosi_data_noalign.pkl
    MOSI-label.csv
  MOSEI/
    mosei_senti_data_noalign.pkl
    MOSEI-label.csv
```

PKL 应含 `train/valid/test`，每个 split 使用 `vision/audio/labels/id`；CSV 使用 `text/video_id/clip_id`。源码根据补零帧推断音视频长度、截取尾部有效帧、替换 NaN/Inf；没有启用注释掉的逐样本 z-normalization。音视频特征维度从数据读取，不能仅依据旧注释固定。

| 数据集 | train | valid | test | 标签 |
|---|---:|---:|---:|---|
| MOSI | 1284 | 229 | 686 | 连续情感分数 [-3,3] |
| MOSEI | 16326 | 1871 | 4659 | 连续情感分数 [-3,3] |

使用英文 `bert-base-uncased` 权重、config 和 tokenizer 文件，两个 MODEL_PATH 必须一致。文本 tokenizer 固定 max_length=50，含特殊 token、截断并补齐到 50。BERT 参与微调。当前活动数据路径不读取 GloVe、不导入 CMU SDK；config 中的 GloVe/SDK 路径是遗留项，不需要先下载它们。数据已经是音视频特征，不需要为首次复现另行处理原始视频。

## 训练配置

前六行来自补充材料 B 节；batch 和早停来自主文；其他实现配置来自当前快照。`--dataset mosei` 不会自动切换 MOSI 默认参数。

| 参数 | MOSI | MOSEI | 代码位置或含义 |
|---|---:|---:|---|
| k | 7 | 10 | 初始聚类数 |
| v1 | 0.8 | 0.7 | 簇间损失权重 |
| v2 | 1.0 | 0.5 | M0 Frobenius 正则权重 |
| xi | 3.0 | 70.0 | 簇内 hinge margin |
| alpha_ | 1.0 | 0.7 | 中心间自适应 margin 系数 |
| d1 / d2 | 64 / 50 | 64 / 50 | 表示维度，部分层写死 |
| gamma / eta | 0.05 / 0.01 | 0.05 / 0.01 | 补充材料 B 明示；代码写死同值 |
| batch size | 64 | 128 | MOSEI 需显式设置 |
| metric beta | 0.01 | 0.01 | PyMMLCNLoss 默认值，不是 CLI 的 --beta |
| BERT lr | 5e-5 | 5e-5 | 代码默认 |
| main lr / metric lr | 1e-4 / 1e-4 | 1e-4 / 1e-4 | metric 使用 lr_main，只有 main optimizer 接 scheduler |
| weight decay | 1e-4 | 1e-4 | BERT、main、metric |
| epoch 上限 / early stopping | 200 / 10 | 200 / 10 | 验证损失 |
| scheduler | plateau, patience=20, factor=0.5 | 同左 | early stopping 可能更早触发 |
| grad clip / update_batch | 1.0 / 1 | 1.0 / 1 | main 与 metric 分别裁剪 |
| LSTM | 单层、单向、hidden/out=64 | 同左 | 单层情况下实际 dropout 传入 0 |
| MLP | 512→128→128→1，tanh，dropout=0.1 | 同左 | 四路 50 维特征拼接，经 Conv1D 200→512 |
| seed | 1111 | 1111 | 仅源码默认，不能认定是论文最优实验 seed |
| K-means seed | 0 | 0 | 独立于 --seed |

`--multiseed` 未实现多种子循环。主入口只设置 torch 随机种子，后续应明确 NumPy/Python/采样器种子策略及多次运行汇总方式。

下列命令是**修复上文阻断并配置数据/BERT 后**的启动模板，当前原始快照不能直接完整跑通：

```powershell
conda env create -f environment.repro.yml
conda activate MMRest
Set-Location official/MMRest/src
python main.py --dataset mosi --batch_size 64 --k 7 --v1 0.8 --v2 1.0 --xi 3.0 --alpha_ 1.0 --seed 1111
python main.py --dataset mosei --batch_size 128 --k 10 --v1 0.7 --v2 0.5 --xi 70.0 --alpha_ 0.7 --seed 1111
```

必须先将上述四个超参数的 argparse 类型改为 float。候选环境文件在项目根目录，而 `main.py` 在 `official/MMRest/src`，README 的启动命令省略了这个工作目录变化。

## 评估与验收

`utils/eval_metrics.py` 使用：MAE/Corr 对原始连续预测；Acc-7/5/3 分别截断到 [-3,3]/[-2,2]/[-1,1] 后 `np.round`；Acc-2 all 以 >=0 为正；non0 去掉真值为 0 的样本后以 >0 为正；F1 为 weighted。这里的 `np.round` 半整数规则不同于 MMC 的分箱边界，两者不能混用。

| 论文表 1 | MOSI | MOSEI |
|---|---:|---:|
| Acc-2 all / non0 | 84.64 / 86.78 | 83.42 / 86.88 |
| Acc-5 | 56.42 | 56.52 |
| Acc-7 | 48.98 | 54.72 |
| F1 all / non0 | 84.75 / 86.89 | 83.65 / 86.89 |
| MAE | 0.683 | 0.531 |
| Corr | 0.802 | 0.769 |

源码指标以 0–1 返回，论文准确率/F1 表格以百分数表示。验收顺序：

1. 验证环境 import、CUDA、数据 split/ID/长度/标签，记录数据 SHA256。
2. 小规模真实 batch 跑通 forward、backward、PSDAdam、验证；确认第二个 batch 有几何项且矩阵/梯度有限。
3. 保存并重新加载完整模型和 MMC 状态，对固定输入验证预测一致。
4. 固定验证选模规则跑 MOSI，再跑 MOSEI，记录 peak memory、耗时、配置、种子、源码版本及修复列表。
5. 分开报告“公开代码工程修复版”和“按论文三元组定义等修正版”。当前公开实现与论文并非完全等价；不能通过挑测试集表现来消除这一区别。

仍需作者或实验进一步确认：论文实际运行的代码版本、簇间三元组定义、最后一批中心的推理使用方式、论文指标对应的种子/重复次数，以及参数表是否有意排除 MMC 矩阵。
