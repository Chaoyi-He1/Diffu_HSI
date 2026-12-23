# 交接文档：HSI 扩散重建项目（写给 Codex）

整理于 2026-12-13，由此前负责本项目的 Claude Code 会话撰写。仓库 `Chaoyi-He1/Diffu_HSI`，主分支 `master`（没有 `main`）。
写这份文档时 `master` = `2ed6e7a`，再加上本文档所在的提交。**当前没有任何训练或评测在运行，两块 GPU 空闲，工作区干净。**

本仓库是公开的。不要把服务器地址、端口、账号、密钥写进任何提交。

**2026-12-18 / 12-19 补充：** Phase 3c（带噪声降采样的回归器）、Phase 3d（花 + HSI-Drive 双数据集）和 12-19 的对照实验（联合回归器变差的原因）在 §12，其中两处修正了 §5 的结论。

**2026-12-23 补充（先看这条）：** Phase 5 做完了。以 W 为中心重新训练的扩散先验 B_W，花上比最好的回归器准 3 %（训练传感器）和 7 %（换传感器），HSI-Drive 上和最好的回归器平均打平、30 和 20 dB 时更差；两个数据集上都赢 W。
“扩散是这台传感器的最佳选择”仍然**不成立**，能写的那句话见 §14。

**2026-12-22 补充：** 之前漏了一个经典基线。补上之后，空间线性估计 W（维纳滤波，不训练网络）在两个数据集上都比**原来的**扩散和回归准；改从 W 出发的回归器 D_W 又比 W 准 8 %（花）和 20 %（HSI-Drive）。§0、§5、§9、§12 里“扩散占优”“回归足够”的说法只在两个网络之间成立，不能再当作推荐或论文主张。见 §13。

---

## 0. 两分钟版本

**项目在做什么。** 从一个性能较差的电致变色（EC）光谱传感器的读数重建高光谱图像。传感器有 30 个电压状态，响应宽且重叠，
31 个波段里只有约 11 个方向携带独立信息。用户要写论文，原始主张是"扩散模型是从这种传感器恢复原始光谱信息最合适的模型"。

**下面五条是 12-13 时的结论，只比较了网络和逐像素线性估计；12-22 起以 §13 为准（W 比两类网络都准）。**

1. 测量信息充分且条件固定时（无噪声或高信噪比、同一传感器、状态齐全），单次前向的回归器就是上界，扩散没有优势。
   这是 Phase 0–2a 一个多月工作的结论。
2. 扩散有价值的结构是"**无条件先验 + 采样时用已知测量算子引导**"（代码里叫 B 线），不是"把测量喂进网络的条件扩散"（C 线）。
3. B 线的原始实现极度过度自信。事后修订版 **B⁺**（最后一步改为高斯后验抽样）修好了校准，
   精度在所有信噪比下与回归器持平或更好，并且在换传感器、缺状态、缺像素、非高斯噪声这些"前向模型改变、不重训"的 24 个设置里
   有 21 个误差最低。
4. 扩散仍不占优的地方：训练传感器上的快照（马赛克）模式、近无噪声的空间降采样、高信噪比且状态齐全。
5. 论文主张建议收窄为：在强噪声、传感器或采集方式变化、需要不确定性这三类情形下，先验引导的扩散优于回归。

**最重要的遗留问题（详见 §6）。** 这个仓库的训练配方至今没有训练出一个在低噪声端真正好用的全 cube 扩散模型。
B 的先验网络有 1.7 % 的重建下限，B⁺ 是绕过它，不是解决它。B⁺ 是原判定之后的事后修订，所有网络只训练了一个种子。

**接手后先做的三件事。** 跑一遍测试确认环境（§8）；读 §5、§6、§9；动手做任何实验前先读 §10 的约定，尤其是预注册和"记录不可覆盖"。

---

## 1. 背景与用户已经做出的决定

用户 Chaoyi 是做高光谱重建的研究者。**用中文和用户交流；报告类产出用户要的是网页（见 §7 的页面），不是 Markdown。**

物理设定：只有实测的响应矩阵，没有真实采集的图像，所有测量都是仿真（`y = Rᵀx + 噪声`）。传感器有两种工作方式：
顺序模式（每个像素依次测全部 30 个状态）和快照模式（一次曝光，每个像素只处于一个状态，30 个状态按 5×6 小块周期排布）。
三台设备：设备 1（论文的传感器，也是唯一的训练对象）、设备 2、PH5（条件数差得多）。

**用户已定的事，不要重新讨论：**

| 决定 | 内容 |
|---|---|
| 数据加载 | 保持 `HFD_data` 不变：排序后取前 10 000 个文件，按顺序 90/10 划分。后果见 §6.1 |
| 波长轴 | 保留"旧的拉长"波长轴（加载器按 400–1000 nm 解释设备 1/2 的响应，按 400–1550 nm 解释 PH5），为了与早期阶段可比 |
| 响应矩阵 | 每列 min–max 归一化；从全部状态中等间隔取 30 个，是有意的状态降采样。Stage 0 验证过归一化不改变结论 |
| PH5 | 只报告，不进入判定条款 |
| 噪声 | Phase 0–2a 按用户要求不加噪声；Phase 3 起加白高斯噪声，信噪比以设备 1 顺序模式的全局信号功率为参考，最安静是 60 dB，没有 σ = 0 |
| 路线之争 | 用户不接受"条件网络是错的"，所以 Phase 3 让三条线同场比较，由预注册条款决定主线 |
| stride d | 早期的空间降采样 d 是用户"人为造的低分辨率"，不是传感器属性 |
| GPU | 绝不与用户的另一个项目 `dm_snn` 共用 GPU；它在跑就等 |
| 检查点 | 删除检查点或大文件前必须得到用户明确同意 |
| 合并 | 推到 `master` 只在用户明确要求时做 |

---

## 2. 环境与路径

### 本机（学校服务器）

- 仓库：`/data/chaoyi_he/HSI/Diffu`。还有两个遗留的 git worktree 在 `.claude/worktrees/` 下（`phase1-plan`、`agent-aaa7d89ecfa5194e6`），
  内容都已合并进 `master`，可以不管，也可以在用户同意后 `git worktree remove`。
- Python：conda 环境 `hsi`，解释器 `/home/grads/c/chaoyi_he/Desktop/conda/envs/hsi/bin/python`（Python 3.10.16，torch 2.8.0+cu126，
  numpy 2.2.6，scipy 1.15.3）。完整包列表在 `docs/handoff/hsi_env_pip_freeze.list`。默认 shell 可能激活的是别的环境，运行项目代码时显式用这个解释器。
- GPU：2 × RTX A4500（各 20 GB）。
- 数据：`/data/chaoyi_he/HSI/Diffu/dataset/HFD100 Mat dataset`（55 GB，主数据集，三个响应矩阵 .mat 也在里面），
  `dataset/HASCID-Dataset`（198 GB，只有早期实验用）。`dataset/` 不在 git 里。
- 结果：`/data/chaoyi_he/HSI/Diffu/results/`（约 77 GB，不在 git 里，**例外见 §7**）。
- 推送：`origin` 是 HTTPS 且没有凭据，非交互推送会失败。用 SSH 地址：
  `git push git@github.com:Chaoyi-He1/Diffu_HSI.git master:master`。

### 云端服务器

用户在 2026-11-12/13 把数据和结果 rsync 到了一台云端服务器，放在 `/mnt/hyperbolic1/chaoyihe/hsi_data/` 下：

| 内容 | 云端路径 |
|---|---|
| HFD100 与 HASCID | `hsi_data/dataset/HFD100 Mat dataset`、`hsi_data/dataset/HASCID-Dataset` |
| 本项目全部结果与检查点（当时的 77 GB） | `hsi_data/Diffu_results/results/` |

那次同步之后新增的只有 Phase 3b 的记录，它们已进 git（§7）。如果在云端工作，代码 `git clone`，然后设置：

```bash
export HFD_DATA_ROOT="/mnt/hyperbolic1/chaoyihe/hsi_data/dataset/HFD100 Mat dataset"
export RESIDUAL_WARMSTART_RESULTS="/mnt/hyperbolic1/chaoyihe/hsi_data/Diffu_results/results/residual_warmstart"
export PILOT_PY=<云端的 python 解释器>      # scripts/pilot/launch_run.sh 用
```

注意两点。第一，仓库里跟踪的 `results/residual_warmstart/sensor/` 是记录的权威副本，云端 rsync 的那份 `sensor/` 是 11-13 的旧版本，
缺 Phase 3b 的文件，需要把仓库里的拷过去覆盖，或者让 `RESIDUAL_WARMSTART_RESULTS` 指向一个把两者合并好的目录。
第二，记录和 `sensor/config.json` 里写着本机的绝对路径（检查点路径、先验路径），只是出处信息；在云端重新评测时用新路径传参。
云端的 conda 环境需要按 `docs/handoff/hsi_env_pip_freeze.list` 重建。

---

## 3. 代码地图

只有带 ★ 的是当前活跃的管线，其余是历史遗留。

| 路径 | 作用 |
|---|---|
| ★ `main_2d_residual_fsdp.py` | 当前的训练入口。`--mode` 决定模型角色：`residual` / `standard` / `standard_xhat` / `regress` / `residual_reg` / `varhead`（Phase 1–2a），`uncond` / `uncond_tt` / `cond_fam` / `regress_fam` / `varhead_fam`（Phase 3） |
| ★ `scripts/pilot/launch_run.sh` | 带防呆检查的后台启动器（GPU 是否空闲、运行名与模式是否匹配、是否已完成等） |
| ★ `model/residual_wrapper.py`、`model/u2net_hyperspectral.py`、`model/diffusion_trainer.py` | 模型包装、U-Net 主体、扩散训练与采样（eps / x0 / v 预测，DDPM / DDIM） |
| ★ `data_loader/sensor_model.py`、`sensor_forward.py`、`mmse.py`、`sensor_config.py`、`hfd_sensor_sim.py` | Phase 3 的传感器仿真：响应矩阵加载、顺序/快照前向模型、带噪声的闭式 MMSE、训练配置与其 sha、数据集 |
| ★ `data_loader/scenarios.py`、`scripts/sensor/scenarios_3b.py` | Phase 3b 的 24 个"前向模型改变"场景（响应矩阵扰动、状态子集、像素缺失、非高斯噪声） |
| ★ `model/guidance.py` | B 线的 ΠGDM / DPS 引导采样，`LinearMeasurement` 含通用路径（任意掩膜、逐元素噪声方差） |
| ★ `model/posterior_draw.py`、`scripts/sensor/fit_b_kernel.py` | B⁺：最后一步高斯后验抽样（Matheron 法则）与核的拟合 |
| ★ `scripts/sensor/sd_eval.py` | 评测入口：对一个设置算所有方法的逐 cube 指标，写一条 JSON 记录（**记录从不覆盖**） |
| ★ `scripts/sensor/sd_verdict.py` | 预注册条款 T1–T4 的判定（**判定只取一次**） |
| ★ `scripts/sensor/stage0_baselines.py`、`make_config.py`、`make_scenario_consts.py`、`toy_guidance.py` | Stage 0 基线、配置生成、场景常数、引导采样的高斯玩具验证 |
| ★ `scripts/uq_eval.py`、`scripts/uq/metrics.py`、`scripts/paired_stats.py` | 指标（RMSE、CRPS、覆盖率、AUSE、离散比等）与按源图像聚类的配对统计 |
| ★ `docs/analysis/phase3_page/` | 结果页面的数据提取与构建（英文和中文两套源文件） |
| ★ `tests/` | 626 个测试，约 4 分钟，CPU 即可 |
| `scripts/eval_warmstart.py`、`gate_1a*.py`、`scripts/uq_verdict.py`、`data_loader/hfd_residual.py`、`xr_cache.py` 等 | Phase 0–2a 的评测与门限 |
| `main_2d_fsdp.py`、`main_2d_sensor_sr_fsdp.py`、`model/u2net_sensor_sr.py` | 用户在集群上做的 FSDP 训练和传感器超分管线（其检查点不在本机） |
| `main_1d.py`、`main_2d.py`、`main_vae.py`、`main_2d_with_vae.py`、`main_2d_multi_gpu.py` | 最早的三条管线，基本不再使用。**根目录 `README.md` 和 `train_eval/README.md` 是过时的，不要信** |

模型调用签名是 `model(x_t, cond, t)`。cube 在训练尺度上是 `[-1, 1]`，64 个波段（由 31 个波段经 `expand_matrix` 线性插值得到），
物理尺度 `x01 = (x + 1) / 2`。误差一律以 `[0, 1]` 量程的百分比报告。

---

## 4. 时间线：我们做了什么

每个阶段都有规格说明（`docs/superpowers/specs/`）、计划和结果笔记（`docs/superpowers/plans/*-RESULTS.md`）。结果笔记是数字的权威来源。

### 4.0 接手之前的状态（2025 年）

三条管线：1D 逐像素扩散、VAE + 潜空间扩散、直接 2D 扩散。2D 的两个 L1 检查点都因磁盘写满而损坏；仅存的一个 L2 检查点
经 y-swap 检验发现它根本不看测量值。文档描述与代码不符。

### 4.1 前期调查与证明笔记（2026-10-02 至 10-06）

- 写了"为什么条件扩散能从 30 通道恢复高光谱"的证明笔记（`docs/why_diffusion_recovers_hsi.html`）和热启动采样调查（`docs/warm_start_sampling.html`）。
- 关键发现：加载器给出的测量值无噪声时，闭式线性 MMSE 只需 0 次网络调用就达到 0.29 % RMSE，胜过当时所有扩散输出。
- 发现数据划分问题：训练只覆盖 P001–P022 类，验证集主要是没见过的 P023–P024 类（§6.1）。

### 4.2 Phase 0：基线与基础设施（10-08 至 10-09，已合并）

任务设定是空间降采样（每隔 d 个像素才有测量，无噪声）。建立了线性逆 + 插值的基线和评测工具。
基线 RMSE：d = 1 / 2 / 4 / 8 为 0.266 / 1.056 / 2.351 / 4.580 %（200 个评分 cube）。

### 4.3 Phase 1a：残差扩散的试点（10-09 至 10-12）

围绕线性估计做残差扩散（B）对比标准扩散（A、A′）。结果：残差扩散最好的结果是只走 1 步 DDIM（2.243 %，比基线低 4.6 %），
**每多走一步采样都更差**（DDIM-10 3.09 %，DDPM-1000 3.40 %）；标准扩散没有收敛（约 7 %）。门限判为无效。

### 4.4 Phase 1a′：单步回归器（10-12 至 10-16）

既然 1 步最好，就直接训练单次前向的残差回归器。L1 2.142 %（比基线低 8.9 %），L2 2.183 %，未达到预设目标 1.9985 %。
发现回归器严重过拟合，验证损失在第 10–15 轮就到最低。

### 4.5 B-track：把回归器推到目标（10-19 至 11-03）

用监控集上损失最低的轮次做检查点选择（第 17 轮）：d = 4 达到 1.962 %（种子 42）和 1.952 %（种子 43），目标达成。
d = 8：4.232 % 对基线 4.580 %（−7.6 %）；d = 16：7.366 % 对 7.691 %（−4.2 %）。**增益每翻一倍 stride 就减半。**
空间分解显示回归器的增益里 0 % 来自光谱，全部来自空间插值：无噪声时被测像素本来就几乎完美。

用户在此决定：保留扩散作为目标，但不再和回归比 RMSE，转向扩散可能赢的地方（样本/不确定性、可跨传感器复用的先验）。

### 4.6 Phase 2a：以回归器为中心的不确定性扩散（10-22 至 10-25，已合并）

在回归器预测周围做残差扩散，目标是给出校准的不确定性，对手是异方差的方差头回归器。**失败。**
d = 8：扩散的 CRPS 1.933 对方差头 1.760；cov50 0.674。机制：低噪声端去噪器欠拟合，扩散给出的离散几乎是各处等宽的白噪声，
相当于"回归器输出 ± 一个常数宽度的高斯"。K = 64 和 DDPM-1000 的补充轮没有改变任何结论。d = 4 同样失败。
规格里有几条条款事后发现在构造上就不可能通过（例如要求单个样本的 RMSE 低于基线，而任何校准的采样器都要付出 √2 的代价）。

### 4.7 Phase 3：传感器退化下的三线比较（11-03 至 11-06，已合并）

这是论文的主体。任务改为：有噪声、换设备、快照模式。五种方法：

| 代号 | 方法 |
|---|---|
| L | 考虑噪声的闭式线性 MMSE 及其高斯后验（无需训练） |
| D | 族回归器：输入是 MMSE 估计 x̂ 和后验标准差 s，单次前向 |
| V | 方差头回归器（均值就是 L 的均值，网络只预测宽度） |
| C | 族条件残差扩散：围绕 x̂，残差按 s 白化，32 个 DDIM-10 样本；C1 是它的单次前向 |
| B | 无条件光谱–空间先验 + ΠGDM 引导，50 步，32 个样本，只在 50 个 cube 上评测（太贵） |

D、V、C 在"族"上训练：设备 1，信噪比在 20–50 dB 间抽取并加 60 dB 噪声底，一半顺序一半快照。B 的先验不看任何传感器。

四组实验：E1 设备 1 顺序模式扫信噪比（60 → 20 dB）；E2 不重训迁移到设备 2 和 PH5；E3 设备 1 快照模式；E4 设备 2 快照模式（只报告）。

预注册条款（阈值在任何结果产生前写入 `sd_verdict.py`）：T1 精度不差于回归器 5 %（五个信噪比全过才算）；
T2 在 30 和 20 dB 下 CRPS 优于 L 和 V 且 cov90 在 [0.85, 0.95]；T3 迁移到设备 2 后相对 L 的比值不变差超过 10 %；
T4 快照模式下比"去马赛克再 MMSE"好 15 %。通过条款多的扩散路线为主线，平局看 20 dB 处相对 V 的配对 CRPS。

过程中的大事：

- **B 的第一个先验（v 预测）是废的**：在中低噪声下完全不看输入，无引导样本 30 % 的元素饱和。换均匀损失加权、加时间令牌路径都无效。
  改用 x₀ 预测后正常，于是重训为 `uncond_x0_b64`。这是对规格的一次修订，已记录。
- 计划里 ΠGDM 的校正系数写错（`√ᾱ_t`），在高斯玩具问题上发散，改为 `(1−ᾱ_t)/√ᾱ_t`。
- B 的每条记录要 1.7 GPU 小时（计划估 0.63），因此砍掉了 PH5 上的 B。

**判定结果（`verdict__e123.json`）：B 通过 1 项（T3），C 通过 1 项（T2 @ 30 dB），按决胜规则主线为 B。**

- D 在 60–40 dB 是最佳点估计，并且是唯一会去马赛克的方法（快照 30 dB：2.95 % 对经典基线 5.84 %）。
- B 的误差几乎不随信噪比变化（2.3–2.9 %），在 30/20 dB 是最佳点估计，零样本迁移到设备 2（30 dB：2.53 % 对 D 3.99 %）。但极度过度自信（cov90 0.29–0.50）。
- C 在自身传感器上覆盖率接近名义值，CRPS 比 L 和 V 低 20–26 %，但均值从未胜过 D。
- PH5 上学到的东西都迁移不过去。E4：换传感器的快照模式下，条件网络全部失效，只有 B 能工作，达到经典流水线的水平。

### 4.8 页面、中文版与数据迁移（11-07 至 11-13）

结果页面做了中文版、"阅读背景"板块、结论先行的结构。用户把三个项目的数据集和结果 rsync 到了云端服务器。

### 4.9 Phase 3b：B⁺ 与四项零样本测试（11-16 至 11-20，已合并，全部"仅报告"）

**诊断。** B 的 32 个样本几乎重合的原因不在引导，而在先验网络：它的 x̂₀ 误差在任何小时间步都是 1.7 %
（t = 0 时输入噪声只有 0.5 %，网络输出比输入还差）。它相当于一个带固定模糊的自编码器。ΠGDM 最后一步返回的正是这个网络输出，
所以所有样本收敛到同一个模糊的估计。把采样网格延伸到 t = 0 反而更差。

**B⁺。** 最后一步不返回均值而是抽样：以每个引导样本为中心、以实测的误差协方差 Σ_e 为核做高斯抽样，再对测量值做精确的贝叶斯更新
（`model/posterior_draw.py`）。核只拟合一次：68 个校准 cube（与 B 的 50 个测试 cube 不共享任何源图像），设备 1 顺序模式 20 dB，
不带缩放系数，所有设置、设备、模式共用。

**B⁺ 在测试集上（50 个 cube）：**

| 设置 | B | B⁺ | D | B⁺ cov90 |
|---|---|---|---|---|
| 设备 1，60 dB | 2.38 % | 1.04 % | 1.06 % | 0.89 |
| 50 dB | 2.29 % | 1.38 % | 1.35 % | 0.90 |
| 40 dB | 2.27 % | 1.87 % | 1.82 % | 0.92 |
| 30 dB | 2.35 % | 2.23 % | 2.44 % | 0.94 |
| 20 dB | 2.88 % | 2.86 % | 3.08 % | 0.92 |
| 设备 2，30 dB | 2.53 % | 2.55 % | 3.99 % | 0.92 |
| 设备 2，20 dB | 2.91 % | 2.94 % | 6.53 % | 0.92 |
| 设备 1 快照，30 dB | 6.11 % | 6.09 % | 2.88 % | 0.78 |

用同一份判定代码给 B⁺ 重算条款：通过 3 项（T2 @ 30 dB、T2 @ 20 dB、T3）。T1 只差 40 dB 一处（比值 1.029，但 2 倍标准误上界 1.060 > 1.05）。T4 未通过。

**四项零样本测试（24 个设置，不重训任何网络，新的前向模型在测试时已知）：**

| 项目 | 设置 | 结果 |
|---|---|---|
| B.1 传感器变化 | 向设备 2 混合 25/50/75 %；波长偏移 1/2/4 个波段；每个状态的增益漂移 | B⁺ 8 个全部最佳。相对 D：增益 0.93，偏移 0.88/0.78/0.67，混合 0.92/0.92/0.71 |
| B.2 减少状态数 | 15/10/5 个状态，40 dB 和 20 dB | 20 dB：0.86/0.70/0.56 倍。40 dB：0.98/0.93/1.04 倍，基本持平 |
| B.3 其他任务 | 坏点 50/90 %；空间降采样 ×4、×8 | 零样本的 D 和 C 完全失效（12–31 %）。坏点：B⁺ 2.47/3.70 % 对最佳经典插值 3.97/4.50 %。×4 @ 30 dB B⁺ 胜；**×4、×8 @ 60 dB 经典插值胜** |
| B.4 非高斯噪声 | 散粒噪声；读数饱和 10/30 %；4 位 ADC | B⁺ 5 个全部最佳。饱和 0.91/0.68 倍，量化 0.83 倍，散粒噪声 0.93/0.85 倍 |

B⁺ 在 24 个里 21 个误差最低，cov90 全部在 0.87–0.94。十条预注册预测：五条成立，三条不成立，两条部分成立，结果笔记逐条列出。

---

## 5. 到现在的结论

> **12-22 更正：** 本节写于加入空间线性基线 W 之前。论文主张里的三类情形（强噪声、传感器或采集方式变化、不确定性），凡是给 W 评过分的设置，B⁺ 没有一个判赢 W（五种非高斯噪声没有给 W 评分；只剩 5 个状态、40 dB 时 B⁺ 误差低 13 %，未定）。两个数据集四个信噪比平均，B⁺ 的误差是 W 的 1.52 倍（花）和 1.42 倍（HSI-Drive）；
> 14 种传感器变化里 W 赢 12 种；W 的 cov90 是 0.90–0.92，CRPS 在 10 个顺序设置里 9 个更低。所以“建议的论文主张”不再成立。见 §13。

**关于回归与扩散的关系。** 回归器学的是条件均值。给定测量值，如果真值几乎唯一，条件均值就是最优解，扩散只会多付采样方差和训练难度。
在 RMSE 下，一个采样器永远赢不了它自己的均值。所以扩散只在"测量不足以确定答案、必须由先验补全"时才有价值。

**关于哪种扩散结构有用。** 条件扩散和回归器吃同样的输入、学同一个映射，实验里它的均值从未赢过回归器。
把先验和传感器解耦（无条件先验 + 采样时代入测量算子）才给出回归做不到的东西：换前向模型不用重训。

**B⁺ 相对回归器的三个优势（都有数据支持）。**

1. 精度不输：设备 1 所有信噪比下与回归器相差不超过 3 %，30/20 dB 下低 7–9 %。
2. 有可用的不确定性：顺序模式下 cov90 0.89–0.94，CRPS 在全部 8 个顺序设置里是所有方法中最低的。
3. 条件变化时不用重训：见 §4.9 的四项测试。变化越大领先越多；像素缺失时回归器直接失效。

**扩散不占优的情形（必须如实写进论文）。**

- 高信噪比、30 个状态齐全、训练所用传感器：回归器与 B⁺ 持平，而且便宜几个数量级。
- 训练传感器上的快照模式：回归器 2.9 % 对 B⁺ 6.1 %。回归器从快照训练数据里学会了跨像素插值，先验加引导学不到。
- 近无噪声的空间降采样：对逐像素估计做简单插值就比 B⁺ 好（×4：2.58 % 对 3.65 %）；专门为 ×4 训练的回归器更好（1.96 %）。
- 变化轻微时（增益漂移、25–50 % 混合、散粒噪声）回归器的迁移能力比预想的强，差距只有 7–8 %。

**建议的论文主张（已作废，见上面的更正）。** 对这种性能差的 EC 传感器，先验引导的扩散在强噪声、传感器或采集方式变化、需要不确定性三类情形下优于回归；
条件充分且固定时回归足够。不要写成"扩散处处最好"。

---

## 6. 已知问题、坑和局限

### 6.1 科学层面

1. **没有一个低噪声端合格的全 cube 扩散模型。** 这是贯穿所有阶段的同一个问题：Phase 1a 的标准扩散不收敛；Phase 2a 的残差扩散低噪声端欠拟合；
   Phase 3 的 v 预测先验不看输入；x₀ 预测先验有 1.7 % 的重建下限。B⁺ 用一个高斯核把这个下限"补"成了校准的不确定性，但没有消除它。
   B 和 B⁺ 在弱测量设置下的误差地板（2.2–2.9 %）就是它。训练配置一直是 base 64、batch 8、约 11 万步、L1。
2. **B⁺ 是事后修订。** 它在原判定之后设计，用的是不在测试集里的校准 cube，预测是先写下再跑的，但论文里必须写明这一点。原判定（主线 B，B 和 C 各通过 1 项）没有被改动。
3. **B⁺ 用了两次测量值**（引导一次，最后的贝叶斯更新一次）。校准 cube 和测试集上顺序模式都没有表现出过度自信，但这在理论上不是严格的后验。
4. **B⁺ 的不确定性是逐元素的。** 单个样本是"估计 + 噪声"，不是逼真的纹理（单样本 RMSE 约为均值的 1.4 倍）。它不刻画 cube 的联合结构。
5. **快照模式仍是短板。** 均值不变，cov90 只有 0.78–0.80。核是在顺序模式下测的，不包含去马赛克误差。
6. **T1 在 40 dB 差一点。** B⁺ 没有通过完整的 T1。
7. **单种子。** 每个网络只训练了一次（种子 42）。B 在 30 dB 的优势余量很窄。Phase 1 的回归器做过两个种子，Phase 3 没有。
8. **数据划分。** 训练只用 P001–P022 共 22 个类的 9 000 个 patch；验证集主要是没见过的类。同一源图像会切出多个 patch，
   所以统计一律按源图像聚类（`scripts/paired_stats.py`）。数据集自带的 Test 文件夹与 Train 共享源图像，不是干净的留出集。
   评测用 `tests/data/val_subset_200.json` 里的 200 个"门控" cube，B 只用其中 50 个（键 `ddpm1000_subset`）。
9. **全是仿真。** 没有真实采集数据。噪声是加上去的，波长轴是旧的拉长版本。
10. **PH5。** 条件网络在 PH5 上全部失效；B 因为成本没在 PH5 上跑过。
11. **B 很贵。** 每个 cube 每个样本约 3.75 秒（50 步带自动求导）。50 个 cube × 32 个样本 = 1.7 GPU 小时。回归器是一次前向。
12. **基线的教训。** Phase 3b 里发现"插值后把插值误差当白噪声加进方差"的基线在像素缺失任务上偏弱（插值误差是各通道共模的），
    已在看到 B 的结果之前换成更强的版本并写入裁定。Phase 3 的去马赛克基线复查过，误差表正好在最优点，T4 结论不受影响。**做任何新比较前先怀疑基线是否被削弱。**

### 6.2 工程层面

1. `results/` 被 `.gitignore` 排除，但 `results/residual_warmstart/sensor/` 是强制加入跟踪的。**新产生的记录文件要 `git add -f` 才会进仓库。**
2. `.gitignore` 里有 `*.txt` 和 `*.log`，这类文件不会被跟踪。
3. 记录从不覆盖（`sd_eval.py` 遇到同名文件直接报错）；判定只取一次（`sd_verdict.py` 遇到已有判定文件报错）。
   要重新生成判定，先把旧文件逐字节备份，再删除。`verdict__e123_orig.json` 就是这样留下的。
4. 引导采样在 GPU 上不是逐位可复现的：重跑 B，均值相差在 0.02 以内，单个样本逐 cube 会有差别，高信噪比时最明显。
5. **长时间的评测队列要在冻结的代码副本上跑**：`git archive <commit> | tar -x -C <dir>`，并在副本根目录写一个 `GIT_HEAD` 文件（内容是提交号），
   这样记录里的出处仍然正确，后续提交也不会中途改变队列的行为。Phase 3b 的两个队列都是这样跑的。
6. 启动训练用 `scripts/pilot/launch_run.sh`，它会检查 GPU 是否空闲。数据加载要设 `OMP_NUM_THREADS=1`（脚本已设），否则 CPU 过度订阅会让每轮慢一倍。
7. B 的原始样本曾保存过（22 GB），已按用户要求删除。要换方式重新评分就得重新采样。`sd_eval.py --save_draws <dir>` 可以再存。
8. 页面的中文版（`body.zh.html`、`charts.zh.js`）是英文版的翻译分支。改英文版的文字后要手动同步中文版；数据绑定是共用的，重建即可。
   `docs/phase3_sensor_results*.html` 没有 `<html>` 骨架，是给发布平台用的；本地查看用
   `PAGE_RENDER=/tmp/x.html python docs/analysis/phase3_page/build_page.py` 生成带骨架的副本。
9. 早期管线的若干已知问题（权重只恢复不恢复优化器、AMP 下梯度裁剪作用在缩放后的梯度上等）都在旧代码里，当前管线不受影响，不必修。
10. 测试里标了 `dataset` 的用例需要磁盘上有 HFD 数据集，没有时会自动跳过。

### 6.3 流程层面

1. 这个项目一直用"预注册"工作：在看到测试集结果之前，把方法、阈值、预测写进规格说明并提交。事后改动一律作为"裁定"或"修订"单独记录。
   用户看重这一点，结果页面上每条预测是否成立都写明了。
2. 校准或调参只能用不在测试集里的 cube。`scripts/sensor/fit_b_kernel.py::calibration_files()` 给出与 B 的 50 个测试 cube 不共享源图像的校准集。
3. 发现了几次自己规格里的设计缺陷（Phase 2a 里构造上不可能通过的条款；Phase 3 决胜规则把 50 个 cube 和 200 个 cube 的均值直接比较），
   都是在审查中发现并如实记录的。写条款时先问一句：一个完美校准的方法能通过它吗？

---

## 7. 数据、检查点、结果在哪里

**在 git 里（公开）：** 全部代码与测试；规格、计划、结果笔记；四个构建好的页面 HTML；
`results/residual_warmstart/sensor/` 下的全部评测记录、Stage 0 记录、清单、判定文件、传感器配置、B⁺ 的核、场景常数、执行账本（共约 13 MB）。

**只在磁盘上（本机，以及 11-13 同步到云端的副本）：**

| 路径（相对 `results/residual_warmstart/`） | 内容 |
|---|---|
| `runs/uncond_x0_b64/` | **B / B⁺ 的先验**，x₀ 预测，用第 100 轮 |
| `runs/cond_fam_b64/` | C，用第 100 轮 |
| `runs/regress_fam_b64/` | D，**选定第 85 轮** |
| `runs/varhead_fam_b64/` | V，**选定第 38 轮** |
| `runs/uncond_b64/` | 失败的 v 预测先验，仅留作记录 |
| `runs/regress_l1_sel_d{4,8,16}_b64/` 等 | Phase 1–2a 的回归器、残差扩散、方差头 |
| `linear_prior_R1.npz` | 线性高斯先验。**绝不能改动**（它的 sha 写在所有检查点和配置里）。d = 16 另有单独的 `linear_prior_R1_d16.npz` |
| `uq/`、`eval/`、`diagnostics/` | Phase 0–2a 的缓存、记录、诊断 |

检查点已按用户同意清理过，每个 run 只保留选定轮次和少数里程碑轮次。

**结果页面。** 发布在 claude.ai 的 artifact 上，由此前的会话发布，Codex 无法更新那两个链接：

- 英文版：`https://claude.ai/artifact/DgDgZBTrZRx6KyBJDpojBP`
- 中文版：`https://claude.ai/artifact/5zJgkp4kYoHxi2KUx7gg6Q`

仓库里的 `docs/phase3_sensor_results.html` 和 `.zh.html` 与线上版本一致（英文第 6 版、中文第 5 版）。
如果以后重建了页面，需要用户自己决定怎么发布，并告诉用户线上版本已经落后。

---

## 8. 常用命令

以下都在仓库根目录执行，`PY` 指 `hsi` 环境的解释器，`R` 指 `results/residual_warmstart`。

```bash
# 测试（CPU，约 4 分钟，应为 626 passed）
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY -m pytest tests -q -p no:cacheprovider

# 训练（后台启动；模式、GPU 号、其余参数）。Phase 3 四个网络当时的参数见各 run 目录的 args.json
RUN_NAME=uncond_x0_b64 scripts/pilot/launch_run.sh uncond 0 --sensor_config $R/sensor/config.json \
    --prediction_type x0 --keep_epochs 25 50 90 100

# 评测一个设置（记录写入 $R/sensor/eval/<name>.json，同名即报错）
$PY scripts/sensor/sd_eval.py --name <name> --sensor_device device1 --mode sequential --snr_db 30 --subset gate \
    --regress $R/runs/regress_fam_b64/checkpoint_epoch_85.pth --varhead $R/runs/varhead_fam_b64/checkpoint_epoch_38.pth \
    --cond $R/runs/cond_fam_b64/checkpoint_epoch_100.pth --K 32 --device cuda:0

# B 与 B⁺（只在 50 个 cube 上；约 1.7 GPU 小时）
$PY scripts/sensor/sd_eval.py --name <name> --sensor_device device1 --mode sequential --snr_db 30 --subset ddpm \
    --methods B Bp --uncond $R/runs/uncond_x0_b64/checkpoint_epoch_100.pth --b_kernel $R/sensor/b_kernel.npz \
    --K 32 --pigdm_steps 50 --device cuda:0

# Phase 3b 的场景（名字见 scripts/sensor/scenarios_3b.py）
$PY scripts/sensor/sd_eval.py --name g_<scenario>_B --scenario <scenario> --subset ddpm --methods B Bp \
    --uncond ... --b_kernel ... --K 20 --pigdm_steps 50 --device cuda:0

# 判定（已存在的判定文件不会被覆盖）
$PY scripts/sensor/sd_verdict.py --manifest $R/sensor/manifest__e123.json
$PY scripts/sensor/sd_verdict.py --manifest $R/sensor/manifest__e123_bplus.json --report_only

# 重建页面（先提取数据，再分别构建两种语言）
$PY docs/analysis/phase3_page/build_page.py --extract --verdict $R/sensor/verdict__e123.json
$PY docs/analysis/phase3_page/build_page.py --lang zh
```

---

## 9. 建议的下一步

**12-22：以 §13 的“接下来”为准，下面是 12-13 的清单。**

用户还没有决定做哪些。按我认为的价值排序：

1. **种子重复。** 至少把 B 的先验和回归器 D 各再训练 1–2 个种子，重跑 E1 的五个设置和 B.1/B.2 里差距小的几个。
   这是论文最容易被质疑的地方，也不需要新代码。每个网络约 8.5 GPU 小时。
2. **修先验本身。** 1.7 % 的重建下限是 B 线一切局限的根源。可试的方向：更大的模型或更长的训练；
   EDM 式的预条件（输入输出跳连，使低噪声端天然接近恒等）；在低噪声端加权。先验变好之后，B⁺ 的核会自然变小，高信噪比和空间降采样的短板可能一起消失。
   这是工作量最大、回报也最大的一项。
3. **快照模式的核。** 用快照模式的校准 cube 另拟合一个包含去马赛克误差的核，或者让核依赖测量模式。目标是把快照下的 cov90 拉回名义值。需要先预注册。
4. **回归器的"重训代价"参照。** 在 B.1/B.2 的几个设置上专门重训回归器，量化"重训能买到多少"，这样"不用重训"这个卖点才有分母。
5. **用后验做自适应采集。** 根据后验方差选择下一个要测的电压状态，看能否用更少的状态达到同样的误差。只有能给出后验的方法才做得到，是论文的潜在亮点。
6. **混合方案。** 回归器给均值、扩散给残差的不确定性；或在回归器输出上加引导以适配新传感器。目标是在快照模式下也不输。
7. **写论文。** 结果笔记和页面已经是成型的素材。图表可以直接从 `docs/analysis/phase3_page/page_data.json` 取数。

不建议再做的：继续调条件扩散 C（它在所有阶段都没赢过回归器的均值）；在无噪声的空间降采样上和回归比 RMSE（已证明是回归器的主场）。

---

## 10. 工作约定

- **语言。** 和用户说中文。代码、注释、提交信息、规格和结果笔记用英文。
- **预注册。** 新实验先写规格（方法、数据、指标、阈值、预测、"什么结果算对主张不利"），提交，再跑。事后改动写成裁定。
- **测试集纪律。** 调参、拟合、选择只用校准集或监控集；测试 cube 上每个设置只评一次。
- **记录与判定不可覆盖。** 见 §6.2 第 3 条。
- **先验文件不可改。** `linear_prior_R1.npz` 的 sha 是 `1ad9108f…`。
- **GPU。** 启动前 `nvidia-smi` 确认没有别的进程，尤其是 `dm_snn`。
- **删除。** 删检查点、数据或大文件前先问用户。
- **合并与推送。** 在分支上工作；推到 `master` 等用户明确说。推送用 SSH 地址（§2）。
- **测试。** 改代码就加测试，提交前跑全量测试。优先用闭式解或独立的稠密参考做断言，不要让测试只是复述实现。
- **如实报告。** 预测不成立、基线偏弱、自己的设计缺陷，都写进结果笔记。用户明确要求过这一点。
- **汇报方式。** 先给结论，再展开；训练细节不必写得太细；面向不了解项目的读者时要解释术语（用户提过这三点意见）。

---

## 11. 文档索引

| 主题 | 规格 | 结果笔记 |
|---|---|---|
| Phase 0 | `specs/2026-10-08-residual-warm-start-design.md` | `plans/2026-10-08-residual-warm-start-phase0-RESULTS.md` |
| Phase 1a | 同上 | `plans/2026-10-09-residual-warm-start-phase1a-RESULTS.md`（裁定在 `-LEDGER.md`） |
| Phase 1a′ | 同上 | `plans/2026-10-12-residual-warm-start-phase1a-prime-RESULTS.md`（裁定在 `-LEDGER.md`） |
| B-track | `plans/2026-10-19-b-track-prereg.md`（预注册与结果同在一个文件） | 同左 |
| Phase 2a | `specs/2026-10-22-regressor-centred-uq-diffusion-design.md` | `plans/2026-10-22-regressor-centred-uq-diffusion-RESULTS.md` |
| Phase 3 | `specs/2026-11-03-sensor-degradation-diffusion-design.md`（含 "As built" 块） | `plans/2026-11-03-sensor-degradation-diffusion-RESULTS.md` |
| Phase 3b | `specs/2026-11-16-b-plus-and-zero-shot-generality-design.md`（含两次裁定） | `plans/2026-11-16-b-plus-and-generality-RESULTS.md` |
| Phase 3c | `specs/2026-12-17-noisy-downsampling-trained-regressor-design.md` | `plans/2026-12-17-noisy-downsampling-trained-regressor-RESULTS.md` |
| Phase 3d | `specs/2026-12-17-two-dataset-design.md`（含两次裁定） | `plans/2026-12-17-two-dataset-RESULTS.md` |
| Phase 3e | `specs/2026-12-19-mixture-prior-regressor-design.md` | `plans/2026-12-19-mixture-prior-RESULTS.md` |
| 种子重复 | `specs/2026-12-19-seed-repeat-design.md` | `plans/2026-12-19-seed-repeat-RESULTS.md` |
| 花上 6 个种子 | `specs/2026-12-19-flower-seeds-design.md` | `plans/2026-12-19-flower-seeds-RESULTS.md` |
| Phase 4：口腔数据集（暂停，没有训练） | `specs/2026-12-21-oral-dataset-design.md` | 无 |
| 空间线性基线 W 和两个网络的修复 | `specs/2026-12-21-spatial-linear-baseline-design.md`（含五条裁定） | `plans/2026-12-22-spatial-linear-baseline-RESULTS.md` |

以上路径都在 `docs/superpowers/` 下。Phase 3 的执行账本（全部裁定）在
`results/residual_warmstart/sensor/sdd_archive/2026-11-04-sensor-degradation-diffusion/progress.md`。
页面源文件在 `docs/analysis/phase3_page/`，更早的页面在 `docs/phase1a_prime_results.html`、`docs/phase2a_results.html`。

---

## 12. 2026-12-18 / 12-20 补充：Phase 3c、Phase 3d、对照实验、Phase 3e、种子重复和花上 6 个种子

由 12-17 接手的 Claude Code 会话完成，在分支 `phase3c-downsample-regressor` 上。写这一节时该分支还没有合并到 `master`，也没有推送。
每组实验都先提交了预注册，再训练和评测：Phase 3c、Phase 3d（含对照实验）、Phase 3e、种子重复和花上 6 个种子。全部数字和核对过程见 §11 里的五份结果笔记。
**12-20 的更新：** 花上 6 个种子的实验推翻了下文 §12.2、§12.4、§12.5 里关于花的判定（见 §12.6）；关于 HSI-Drive 的说法不受影响。

### 12.1 Phase 3c：带噪声的空间降采样，回归器专门训练

起因：Phase 3b 里降采样下和 B⁺ 比较的回归器从没见过缺失像素（误差 19–24 %），那个比较不说明问题；Phase 1 的降采样回归器又是无噪声的。
这里为 B⁺ 评测过的三个设置各训练一个回归器（代码里的方法名是 DT，以 `L_interp_plain` 为起点）。

| 设置 | DT（选定轮次） | B⁺ | 插值 + 线性 | DT − B⁺ ± SE |
|---|---|---|---|---|
| ×4，60 dB | 2.252（第 52 轮） | 3.651 | 2.577 | −1.399 ± 0.067 |
| ×8，60 dB | 4.405（第 13 轮） | 5.810 | 4.770 | −1.405 ± 0.088 |
| ×4，30 dB | 2.791（第 41 轮） | 3.993 | 4.380 | −1.202 ± 0.060 |

- **三个设置都是回归更好**，换成第 100 轮结论不变。Phase 3b 里唯一对扩散有利的降采样结果（×4、30 dB 时 B⁺ 赢过插值）只是赢了一个弱基线。
- 比较是不对称的：DT 每个设置单独训练约 5.7 GPU 小时，并且事先知道降采样倍数和噪声。B⁺ 不重训，还给不确定性。
- 三个回归器都过拟合，×8 在第 13 轮后验证损失就上升；第 100 轮的 ×8 回归器不比插值好。
- 这部分回答了 §9 第 4 条（回归器的"重训代价"参照）在降采样上的情形。随机缺失像素（`dead_50`、`dead_90`）没有做。

**对 §5 的修正：** "扩散不占优的情形"里的"近无噪声的空间降采样"应读作"空间降采样，有没有噪声都一样"。

### 12.2 Phase 3d：一个模型管花和 HSI-Drive 两个数据集

第二个数据集是 HSI-Drive v1.1（276 张，25 波段，按序号插值到 31 波段轴；切成 64×64 的块，按录制段划分，36 / 9 / 12 个录制段用于训练 / 监控与校准 / 测试）。
训练了只用 HSI-Drive 的一对模型（D_V、B_V）和两个数据集一起的一对（D_M、B_M，每轮 9,000 + 9,000 个样本，不给数据集标签），花的专门模型用 Phase 3 已有的。

- **一个回归器同时管两个数据集，比专门模型差**：误差在花上高 4–25 %，在 HSI-Drive 上高 7–46 %（设备 1，60–20 dB）。预注册的 Q1 答案是否。
- **联合训练的扩散先验基本不掉**：B⁺ 在花上 −3 % 到 +9 %，在 HSI-Drive 上 +2 % 到 +4 %。
- 所以 B⁺ 开始占优的信噪比上移一档：花上从 30 dB 变成 40 dB，HSI-Drive 上从 20 dB 变成 30 dB。60 dB 时回归仍不输（HSI-Drive 上回归好 18 %）。
  这个变化全部来自回归器变差。
- **原因：合并先验和数据混合各占约一半（12-19 的对照实验，结果笔记 §9）。** 回归器的输入是单个高斯先验下的线性估计，训练目标还要除以同一先验给出的尺度图。
  只用一个数据集、但换成合并先验训练的回归器，已经比专门模型差 9 %（花）和 15 %（HSI-Drive）；联合回归器再差 6 % 和 12 %。两部分都在各自标准误的 7 倍以上。
  预注册规则判为“主要是先验”（规格里叫 centre；先验部分占 0.59 和 0.54），但区间下限只比 0.5 高 0.004 和 0.002：对照模型误差按比例低 0.05 %（花）或 0.04 %（HSI-Drive）判定就变成“两者都有”。
  传感器回归器没做过种子重复；唯一有测试记录的重复（另一个任务的 B-track 回归器）在同样 50 个测试 cube 上差 1.6 %（选定轮次）和 0.4 %（第 100 轮），
  所以哪一部分更大没有定论（12-19 晚已做种子重复，两个种子下仍分不出，见 §12.5）。HSI-Drive 的 60 dB 上对照模型反而比专门模型好 5 %，起点却更差，怀疑是尺度图改变了各信噪比的训练权重，未验证。
  **含义：**“数据变宽对扩散有利”有相当一部分来自这个回归器的设计。按预注册的后果，在试过起点更好的联合回归器（混合先验做起点）之前，
  这个结论只对这个回归器成立，不能推广；判定读成“两者都有”也一样。
- **没见过的数据集，两类模型都失效**：花的模型用到 HSI-Drive 上，D 和 B⁺ 的误差都是专门模型的 4–5.5 倍，B⁺ 的 cov90 掉到 0.29–0.46。

**对 §5 的修正：** B⁺ "条件变化时不用重训"只对前向模型（传感器、状态、像素、噪声）的变化成立，对场景分布的变化不成立。
预注册的五条预测里，关于联合回归器的两条主要预测落空（预测损失不超过 5 %、数据变宽不改变两者的相对位置）；对照实验的预测（主要是数据混合）也落空。

### 12.3 新增的东西在哪里

| 内容 | 位置 |
|---|---|
| 降采样回归器的训练 | `main_2d_residual_fsdp.py --pixel_scenario <设置> --s_table <表>`；表由 `scripts/sensor/make_pixel_s_table.py` 生成，在 `sensor/s_table__stride_*.json` |
| 评测方法 DT | `scripts/sensor/sd_eval.py --methods DT --regress_px <检查点>` |
| 第二个数据集的构建 | `scripts/sensor/make_drive_domain.py`（只运行一次）；产出 `sensor/lists_drive.json`、`lists_flower_drive.json`、`config_drive.json`、`config_flower_drive.json` 和两个线性先验 |
| 用文件清单训练和评测 | 训练、`sd_eval.py`、`fit_b_kernel.py` 都接受 `--file_lists`；先验文件必须与 `--sensor_config` 里记的 sha 一致 |
| 两份比较报告的脚本 | `scripts/sensor/compare_trained_regressor.py`、`compare_two_domains.py`（各只写一次） |
| 整个评测队列 | `scripts/sensor/queue_phase3cd.py`（从冻结导出运行，按空闲 GPU 派发） |
| 新的检查点（只在磁盘上） | `runs/regress_fam_l1_stride_{4_60,8_60,4_30}_b64/`、`runs/{regress_fam_l1,uncond_x0}_{drive,flowerdrive}_b64/` |
| 新的先验（只在磁盘上） | `linear_prior_drive.npz`、`linear_prior_flower_drive.npz`，与 `linear_prior_R1.npz` 同目录，同样不能改动 |
| 新的核 | `sensor/b_kernel_drive.npz`、`sensor/b_kernel_flower_drive.npz` |
| HSI-Drive 数据（只在磁盘上） | 数据根目录的上一级 `HSI-Drive/`：原始压缩包、`v1_1/`、切好的块 `patches31/`（约 12 GB） |
| 训练曲线上传 | `scripts/wandb_mirror.py`，从训练日志镜像到 wandb，不改训练进程；实体名不写进仓库 |
| 对照实验 | 训练 `runs/regress_fam_l1_{flower,drive}_pooledprior_b64/`（只在磁盘上）；评测队列 `scripts/sensor/queue_centre_control.py`；比较脚本 `scripts/sensor/compare_centre_control.py`，报告 `sensor/report__p3d_centre_control.json` |
| Phase 3e（混合先验） | 先验 `linear_prior_mix_flower_drive.npz`（只在磁盘上，由 `scripts/sensor/make_mixture_prior.py` 生成一次）；配置 `sensor/config_flower_drive_mix.json`；混合先验下的起点和尺度图 `data_loader/mixture_mmse.py`（数据集里的分支在 `data_loader/hfd_sensor_sim.py`）；队列 `scripts/sensor/queue_mixture_prior.py`；比较 `scripts/sensor/compare_mixture_prior.py`，报告 `sensor/report__p3e_mixture_prior.json`；监控诊断 `scripts/sensor/diag_mixture_monitoring.py`，`sensor/diag__p3e_monitoring.json`；训练 `runs/regress_fam_l1_flowerdrive_mixprior_b64/` |
| 种子重复 | 训练 `runs/*_s43_b64/` 和 `runs/regress_fam_l1_flower_rerun_b64/`（只在磁盘上）；队列 `scripts/sensor/queue_seed_repeat.py`；比较 `scripts/sensor/compare_seed_repeat.py`，报告 `sensor/report__p3s_seed_repeat.json`；参数核对 `scripts/sensor/check_run_args.py`（结果在 `args_checks/`） |
| 花上 6 个种子 | 训练 `runs/*_s4{4,5,6,7}_b64/`（16 个，只在磁盘上）；队列 `scripts/sensor/queue_flower_seeds.py`；比较 `scripts/sensor/compare_flower_seeds.py`，报告 `sensor/report__p3f_flower_seeds.json`；事后汇总 `scripts/sensor/posthoc_who_better.py`，`sensor/diag__p3f_who_better.json` |
| 给外行看的结论页 | `docs/conclusion_report.zh.html`（手写，数字来自上面两份文件和之前的结果笔记）；线上版本 `https://claude.ai/artifact/Unj9dXC6JuJGDtfZAYZFN4`。12-21 加了“一个模型管两类”一节，数字来自 `sensor/diag__p3f_joint_vs_specialist.json`（`scripts/sensor/posthoc_joint_vs_specialist.py`，事后汇总；结果笔记 §7a） |
| 结果页面 | `docs/phase3cd_results.zh.html`，由 `docs/analysis/phase3cd_page/build_page.py` 从六份报告和 `diag__p3e_monitoring.json` 生成（D_X ÷ D_M 的同种子对比直接由评测记录算出）（少数背景数字是手写的，页脚列出了来源）；线上版本 `https://claude.ai/artifact/Q7bgcqwPUtfHivVrwQEDUe`（只有中文版） |

### 12.4 Phase 3e：以混合先验为起点的联合回归器（12-19）

结果笔记 `docs/superpowers/plans/2026-12-19-mixture-prior-RESULTS.md`。联合回归器 D_X 的起点和尺度图来自两个专门先验组成的混合先验，
每个 cube 的权重由读数算出。测试时 500 个 cube-设置里有 497 个完全落在自己的数据集上，所以 D_X 实际上知道 cube 属于哪个数据集，B⁺_M 不知道。

- **仍然比专门模型差**（QX1 否）：按信噪比平均，种子 42 时花 1.197、HSI-Drive 1.099，两个种子 1.129 和 1.158。
- **数据变宽仍然对扩散有利**（QX2，主问题）：两个数据集都是"扩散得益"，种子 42 时为 −0.157 和 −0.064，两个种子 −0.098 和 −0.116。
- **更好的起点在 HSI-Drive 上有用，在花上没用**：HSI-Drive 上 D_X 比 D_M 好 14 %（种子 42 和种子 43 都是）。
  D_M 相对专门模型的损失补回了：种子 42 时 62 %（预注册的值），两个种子平均约一半（事后计算）。
  花上 D_X 不比 D_M 好：种子 42 和种子 43 分别为 1.039、1.009，两个种子平均 1.024。可它的起点误差低 11–27 %。原因没有检验，有三种可能：共享权重、快照模式下数据集判错的训练样本、L1 损失按 1/尺度加权。
- 四条预测全部落空。
- **但按种子重复的标准（事后计算），只有 HSI-Drive 上的 QX2 超出种子波动**，花上只是同方向的迹象（见 §12.5）。

### 12.5 种子重复（12-19）

结果笔记 `docs/superpowers/plans/2026-12-19-seed-repeat-RESULTS.md`。六个回归器各加一个种子 43，另在本机用 D_F 的种子 42 配方重训一次。

- **种子波动比预想大得多**：同一网络换种子，在同样的测试 cube 上差 1.4–14 %（信噪比平均），种子标准差花 0.063、HSI-Drive 0.032（对数尺度），预测是不超过 0.01。
  D_F 的种子 42（另一台机器）是同配方三次里最好的一次：本机同种子重训差 4.9 %，种子 43 再差 8.8 %。
- **3d 和 3e 的答案在两个种子上都不变**：Q1、QX1 否；Q2、QX2 两个数据集都是"扩散得益"。
- **按预注册的标准（差别在 2 个种子标准差以内不算设计效应；事后计算）**，两个数据集不一样：
  - HSI-Drive：都超出种子波动。3d 的联合回归器损失 9 σ，Q2 的 z 为 5.0–5.5；3e 的 D_X 损失 4.6 σ，QX2 的 z 只有 2.3–2.6，勉强超出。
  - 花，"数据变宽对扩散有利"：Q2、QX2 的 z 为 1.2–1.95，不论 σ 怎么取都在波动以内。
  - 花，联合回归器的损失：在边界上。四个信噪比平均是 1.6–2.5 σ（取决于 σ 的取法）；3d 的 40 dB 格子无论怎么取都超出（2.5–2.9）。
  - 所以："一个回归器管两个数据集更差"在 HSI-Drive 上成立，在花上 40 dB 成立、其余在边界上。"数据变宽对扩散有利"在 HSI-Drive 上成立，在花上只是同方向、没有确立。
- **对照实验（§12.2）"哪部分更大"仍然分不出来**，按预注册读作"两者都有，约各一半"。事后看 8 种单种子组合：花上两个种子甚至定不了两部分的正负；HSI-Drive 上两部分都明显为正，合并先验约占 0.63。
  §12.2 里 HSI-Drive 60 dB 的反常没有在种子 43 上重复。
- 扩散先验没有重复，所有涉及 B⁺ 的判定仍然只有一个种子。
- 我的一个失误：启动脚本有竞争，D_V|P 种子 43 和 D_X 种子 43 共用了 GPU 3（D_V|P 的整个训练、D_X 的前 50 轮），违背了"有人用就等"的做法。训练日志没有异常：没有跳步，没有非有限值，每轮用时正常。

### 12.6 花上 6 个种子（12-19 至 12-20）

结果笔记 `docs/superpowers/plans/2026-12-19-flower-seeds-RESULTS.md`，给外行看的结论页 `docs/conclusion_report.zh.html`。
花上用到的四个回归器（D_F、D_F|P、D_M、D_X）各加种子 44–47，每个网络共 6 个种子（用户在任何新结果出来前决定加到 6 个，裁定 2）。扩散先验没有重复。

- **花上，3d 和 3e 关于花的判定全部不成立了。**
  - 联合回归器 ÷ 花专门回归器：D_M 1.010（区间 0.896–1.139），D_X 1.016（0.904–1.141）。种子 42 时是 1.15 和 1.20，现在都没有确立。
  - "数据变宽对扩散有利"：Q2 +0.013（−0.107 到 +0.133），QX2 +0.007。种子 42 时是 −11 % 和 −14 %，现在两组都是"检测不到变化"。
  - Q1、QX1 花上的格子全部"未定"。两个数据集合起来的答案仍是"否"，靠 HSI-Drive 的格子。
  - 主组和敏感性组判定全部一致，自由度改成 k − 1 也一样。
- **D_F 的种子 46、47 训练得明显差**（误差高 13–33 %）。独立核对查了参数、代码、输入、初始权重和学习曲线，找不到系统原因，判为有效的重复：D_F 这个配方本身对种子敏感（种子标准差 0.106，其他网络 0.024–0.056）。
  只用种子 42–45（事后）时，T、Q2、QX2 的判定不变，但 D_X 会判为"确实比 D_F 差"（1.088，1.021–1.158），所以花上关于 D_X 的判定取决于这两个种子。
- **谁更准（事后汇总，算进回归器种子波动，扩散只有一次训练）：**
  - 花：30、20 dB 扩散误差低 21–33 %（只用 42–45 也低 16–25 %）；设备 2 低 42–50 %；60 dB 两者接近。
  - HSI-Drive：专门回归器 60、40 dB 明显更准，30 dB 以下和设备 2 分不出（只有 2 个种子）；扩散只在比联合回归器时、20 dB 和设备 2 上更准。
- HSI-Drive 上 D_X 比 D_M 好 14 %（0.862，0.825–0.902），6 个种子都如此。
- 6 条预测成立 2 条（第 4、6 条）。
- 四项独立核对（重算全部 1,638 个数值、记录完整性和来源、D_F 种子 46/47、解读）都通过；解读核对指出了初稿里几处说得太满，已改。

### 12.7 接下来

1. 花上已经做到每个网络 6 个种子（§12.6），数据变宽的判定是"检测不到变化"，按当前估计值再加回归器种子也定不下来。若还想在花上追，应先弄清 D_F 为什么有时训练很差（同样初始权重换成合并先验就正常），而不是再加种子。
2. 扩散先验没有重复过种子；B⁺ 那一侧的波动未知。现在"谁更准"里差别小的格子（花 60 dB、HSI-Drive 设备 2 对 D_X）最依赖这一点。
3. 检验花上 D_X 为什么没受益：用数据集标签作权重训练 D_X，和/或把两个数据集的损失权重拉平；每组至少两个种子，先预注册。
4. 把起点和尺度图分开的对照：合并先验的起点配专门先验的尺度图。原来是为了检验 HSI-Drive 60 dB 的反常，这个反常在种子 43 上已经不出现，这条的动机变弱。
5. 用户还没有决定是否加入 HSI-Drive v2（752 个 cube，在用户的云盘里，不在磁盘上）。

---

## 13. 2026-12-22 补充：漏掉的经典基线 W，原来的两个网络都输给它，从它出发的回归器赢它

结果笔记 `docs/superpowers/plans/2026-12-22-spatial-linear-baseline-RESULTS.md`，规格 `docs/superpowers/specs/2026-12-21-spatial-linear-baseline-design.md`。

**W 是什么。** 和 L 一样是线性最小均方估计，但不把像素当成互相独立：一个平均光谱，加上每个空间频率一个 31×31 的协方差（90 个频率档），从 3,000 个训练块统计得到。
不训练网络，没有要调的参数。换传感器时把新的响应矩阵代进去就行。之前的线性基线 L 是逐像素的（快照和缺像素的设置另有去马赛克、插值，但它们只用邻居补缺，不用来平均噪声），而两个网络都看得到整个 64×64 的块，这个比较对线性方法不公平。这是设计上的疏漏，12-21 的设计审查指出来的。

**结果（测试 cube，预注册，四个主陈述全部判 W）。** 数是“对方误差 ÷ W 的误差”，四个信噪比平均：

| | D ÷ W | B⁺ ÷ W |
|---|---|---|
| 花 | 1.83（1.64–2.04） | 1.52（1.45–1.59） |
| HSI-Drive | 1.24（1.11–1.40） | 1.42（1.28–1.58） |

- 单个设置：设备 1 四个信噪比和设备 2 上都是 W 更准，只有 HSI-Drive 的 20 dB 分不出（D 1.09，B⁺ 1.07）。
- 一个模型管两类：W 按读数挑先验，比 D_M、D_X、B⁺_M 都准（B⁺_M 在 HSI-Drive 20 dB 分不出）。
- 快照（花）：B⁺ 全输；D 在 60、40 dB 输（40 dB 很脆弱，下限 1.006），30、20 dB 和 W 分不出，换到设备 2 时误差是 W 的 3.68 倍。
- 传感器变化 14 种：W 赢 B⁺ 12 种、赢 D 13 种。**只剩 5 个状态**时 W 对 B⁺ 的优势消失：40 dB 上两个网络误差低 13–15 %（未定），20 dB 上 B⁺ 和 W 分不出（1.02，0.88–1.17），但 D 仍明显输（1.87 倍）。
- 像素缺失和降采样 5 种：W 都赢 B⁺。专门为降采样训练的 DT 按预注册规则在三种设置上都判赢（低 3–9 %），但**不算确立**：各只训练一次，换成第 100 轮检查点是 1.00、1.07、0.95 倍（×4 60 dB、×8 60 dB、×4 30 dB），借用 D_F 的种子方差后三个都是未定。只有 ×4、30 dB 像是真的领先。
- 花的 P022（唯一也有训练块的测试文件夹，6 个 cube）上网络在设备 1 上吃亏较少（设备 2 上 D 相反：3.10 对 2.42）：B⁺ ÷ W 是 1.14，其余 44 个是 1.58；20 dB 时 B⁺ 在这 6 个上全部赢 W。
- 不确定性：W 的 cov90 平均为 0.90–0.92（单个 cube 在 HSI-Drive 上从 0.33 到 0.99），CRPS 比 B⁺ 低（10 个设置里 9 个，1 个未定）。
- 限制：白高斯噪声、大小已知、响应矩阵已知，全是仿真。Phase 3b 的五种非高斯噪声没有给 W 评分。

**修好的两个网络（12-22 下午，测试 cube，预注册，结果笔记 §11）。** D_W：回归器改从 W 的后验均值和标准差出发，网络和训练配方不变，两个数据集各 3 个种子。B⁺f：B⁺ 的最后一步改用按空间频率分的误差协方差，先验不重训。
数是误差之比，四个信噪比平均，小于 1 表示前者更准：

| | D_W ÷ W | B⁺f ÷ W | B⁺f ÷ D_W |
|---|---|---|---|
| 花 | **0.92**（0.89–0.96） | **0.96**（0.94–0.98） | 1.04（1.00–1.07），D_W 更准 |
| HSI-Drive | **0.80**（0.73–0.88） | 1.02（0.94–1.11），未定 | 1.27（1.21–1.34），D_W 更准 |

- 所以 W 只赢原来的两个网络；从 W 出发的回归器比 W 准，噪声越大领先越多（60 dB 时 0–10 %，20 dB 时 16–27 %）。原来的弱点确实在逐像素的那一步。
- 换到设备 2（训练没见过），D_W 仍比 W 准 9 % 和 19 %；花上 B⁺f 和 D_W 打平（0.99）。
- 预测 8、9 都没有完全说中：D_W 在 HSI-Drive 上赢 20 %（预测 2–15 %），B⁺f 在花上赢了 W（预测不赢）。

**接下来。**

1. **Phase 5：以 W 的高斯场为中心的扩散先验 B_W。** 12-23 做完，见 §14。
2. **口腔数据集（Phase 4）暂停。** pilot 的门已经打开（D_W 在两个数据集的校准 cube 上都赢 W），但用户叫停在先；要继续，先修订规格，把 W 和 D_W 加进基线。
3. 如果要找网络有用的地方，只有两处有迹象，都没有确立：只剩 5 个状态、40 dB（两个网络误差低 13–15 %，未定；20 dB 上没有这个迹象），以及专门训练的回归器做空间降采样（低 3–9 %，各一次训练）。

| 内容 | 位置 |
|---|---|
| W 的计算 | `data_loader/spatial_mmse.py`；先验 `scripts/sensor/make_spatial_prior.py` → `spatial_prior_{flower,drive}.npz`（只在磁盘上，sha 在裁定 4，不要重建）；配置 `sensor/config_spatial_{flower,drive}.json` |
| 记录 | `sensor/eval/w_*.json`；用空间先验评出来的记录里，方法名 `L` 就是 W |
| 比较与队列 | `scripts/sensor/compare_spatial_baseline.py --part a`（或 `b`），`scripts/sensor/queue_spatial_baseline.py --parts a`（或 `b`） |
| 频率核（B⁺f） | `scripts/sensor/fit_frequency_kernel.py`，`model/posterior_draw.py`；核和抽样在 `frequency_kernels/`（只在磁盘上） |
| pilot | `scripts/sensor/pilot_spatial_repair.py` |
| 给外行看的结论页 | `docs/conclusion_report.zh.html`，12-22 改了两次：先加三种方法的误差表，下午又加了修好的两个网络（标题随之改变）；下面各节仍是修之前两个网络之间的比较。技术结果页 `docs/phase3cd_results.zh.html` 和 Phase 3 的页面没有加 W |

## 14. 2026-12-23 补充：Phase 5，以 W 为中心的扩散 B_W，花上最准，HSI-Drive 上和最好的回归器打平

结果笔记 `docs/superpowers/plans/2026-12-22-wiener-centred-diffusion-RESULTS.md`（先看第 4、5 节：不占优的地方和独立核查的更正），规格 `docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md`（裁定 1–16）。

**方法。** B_W：扩散先验，出发点是 W 的高斯场，网络只学它学不到的部分；换传感器只换响应矩阵，不重训。估计是 32 次抽样的平均。对手：D_W（从 W 出发的回归器）、D_WA（加了翻转的 cube，只用顺序读数）、D_WR（训练时随机换传感器，只有花）；“+cm”是给回归器同样的附加部分。
每种方法 5 个种子，每个数据集各训各的模型。测试用新的 cube：76 个从没用过的花类、100 个新的 HSI-Drive 块。

**结果（B_W 的误差 ÷ 对手的误差，95 % 区间，小于 1 表示 B_W 更准）：**

| 对手 | 花，设备 1 | 花，15 种换过的设置 | HSI-Drive，设备 1 | HSI-Drive，设备 2 |
|---|---|---|---|---|
| W | 0.84 | 0.80 | 0.73 | 0.71 |
| D_W+cm | 0.959 [0.948, 0.971] | 0.918 [0.907, 0.929] | 0.973 [0.954, 0.991] | 0.936 [0.902, 0.971] |
| D_WA+cm | 0.970 [0.958, 0.981] | 0.920 [0.908, 0.931] | 1.010 [0.990, 1.031] | 0.969 [0.934, 1.006] |
| D_WR+cm | 0.944 [0.934, 0.955] | 0.933 [0.923, 0.944] | – | – |

**不能说过头的地方：**

- 对 D_WR 的领先**不是**换传感器带来的：传感器没变时也是 0.932。只有对只见过一台传感器的回归器，换传感器才让领先变大（0.95–0.96 → 0.92）。
- HSI-Drive 上 30 dB 差 3.5 %、20 dB 差 2.2 %，8×8 和 16×16 块平均的误差高 10–12 %。原因主要在整块的平均光谱（事后分析）。
- 只剩 5 个状态时和 D_WR+cm 分不出。
- B_W 的设计轮次比回归器多得多；把 5 个回归器平均，估计花上训练传感器的领先会从 3 % 缩到约 1 %，HSI-Drive 上回归器会领先约 3 %（开发 cube 上的估计，不是测试）。
- 误差在加载器插值出来的 64 波段上算（从 Phase 0 起就是这样）；在 31 个原始波段上，B_W 对 D_WA+cm 的比值约高 1 %。
- 每个 cube 2.2 秒，回归器 0.005–0.04 秒。全是仿真，响应和噪声大小已知。

**接下来（都要用户点头）：** 一个模型同时管几个数据集，新网络还没测过（12-23 用户问到三个数据集：花、HSI-Drive、口腔）；Phase 4 的规格要先改成用 W、W_mix、B_W、D_WA。口腔训练仍然暂停。

| 内容 | 位置 |
|---|---|
| 模型 | `model/wiener_diffusion.py`（`--mode uncond_w3`），平均光谱部分 `model/cube_mean.py`，随机传感器 `data_loader/random_sensor.py` |
| 评分、冻结 | `scripts/sensor/eval_wiener_diffusion.py`（`--freeze`、`--missing`）；冻结的网络清单 `sensor/p5_networks_{F,V}.json` |
| 记录、报告 | `sensor/eval/p5_*.json`（1,078 份，全部从 e81b33b 评出）；`scripts/sensor/compare_wiener_diffusion.py` → `sensor/report__p5_wiener_diffusion.json`（只生成一次） |
| 训练队列 | `scripts/sensor/queue_wiener_diffusion.py` |
| 独立核查 | `Diffu_results/logs_p5/section4/checks/`（只在磁盘上） |
