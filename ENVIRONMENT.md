# MMRest 本地 Python 环境

项目使用根目录 `.venv`，解释器为 Python 3.8.20，不继承系统 site-packages。解释器本体存放在 `.python/`；两个目录均不提交到 Git，迁移项目时应重新创建环境。

2026-11-30 已在 RTX 3060 Ti 上通过依赖兼容性检查（38 个包）和以下 CUDA 执行检查，记录见 `environment-check.json`。PyTorch wheel 已与官方下载页提供的 SHA256 核对一致。

## 使用环境

在项目根目录的 PowerShell 中运行：

```powershell
.\.venv\Scripts\Activate.ps1
python --version
```

也可以直接指定解释器，无需激活或修改 PowerShell 执行策略：

```powershell
.\.venv\Scripts\python.exe scripts/check_environment.py
```

VS Code 中选择此项目的 `.venv\Scripts\python.exe` 作为 Python 解释器。

## 安装与重建

`scripts/setup_environment.ps1` 使用项目本地 uv 0.13.10 下载 Python 3.8.20 并创建环境，随后安装依赖并执行检查。使用系统中已有的 Python 引导安装 uv，工具保存在被忽略的 `tmp/bootstrap/` 下。

```powershell
.\scripts\setup_environment.ps1
```

安装脚本优先使用 `requirements-lock.txt`；首次建立锁文件前，分别使用 `requirements-torch.txt` 和 `requirements.txt`。锁文件针对 Windows x64 和 CPython 3.8，PyTorch wheel 使用官方下载 URL。`environment.repro.yml` 保留为 Conda 候选方案，本机实际使用的是 uv/venv，其安装成功不代表 Conda 方案已验证。

## 依赖和检查

- Python 3.8.20。
- PyTorch 2.4.1 + CUDA 12.4，torchvision 0.19.1 + CUDA 12.4。
- NumPy 1.23.5、pandas 2.0.3、SciPy 1.10.0、scikit-learn 1.3.2。
- Transformers 4.46.3、tokenizers 0.20.0、tqdm 4.67.1。

`scripts/check_environment.py` 检查 CUDA 可用性、随机初始化小型 BERT 的前向/反向、官方 LSTM 前向、官方 MMC 损失前向/反向及 PSDAdam 更新后的矩阵有限值和半正定性。它使用合成输入，不下载 BERT 权重，也不读取真实数据；输出写入 `environment-check.json`。

本机检查时有两个非阻断提示：Windows PyTorch 未编译 Flash Attention，计算使用可用后端完成；joblib 无法通过系统工具探测物理核数，回退到逻辑核数。全部断言和 CUDA 同步均成功。

## 训练准备边界

MOSI 数据和 BERT 权重现已准备好，见 `DATA.md`。`src/` 工作副本适配路径、补齐日志方法后，已完成一轮全量训练/验证/测试，见 `OFFICIAL_SMOKE.md`；验证调用和 checkpoint 状态等问题仍保留官方行为，不能据此认定论文复现正确。原始 `official/` 源码保持不变。

工具说明：[uv Python 管理文档](https://docs.astral.sh/uv/guides/install-python/)。CUDA 包版本配套：[PyTorch 官方历史版本表](https://pytorch.org/get-started/previous-versions/)。
