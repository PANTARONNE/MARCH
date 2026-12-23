# MARCH

MARCH 默认在实数自旋标量哈密顿矩阵上进行掩码重建（H → H）或从结构预测全部块（StoH），也支持完整 SOC。排除 18 个在 Materials Project 中未找到或已弃用的 ID 后，按模量和介电标签覆盖率分层，得到 13,600 个训练、1,690 个验证和 1,690 个测试晶体。两个任务共享等变主干和重建头，提供可迁移的编码器。

## 矩阵表示和服务器入口

默认 `model.representation: spinScalar`。对原始自洽 SOC 矩阵 H 和 S 逐块取两个自旋对角块平均值的实部，得到 `[E,27,27]` 的 FP32 张量。这个投影移除了显式自旋相关分量和虚部，保留了 SOC 自洽计算对标量部分的影响。先投影，再计算能量参考和训练集统计。

当前服务器使用 `runs/dataPreparationStratified/manifest.json`。新划分的标量缓存和统计准备好后，可以从以下命令中选择一条启动实验。

```bash
conda activate MARCH
CONFIG=configs/pretrain_30.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh --outputDir runs/pretrain_30_scalar_stratified
CONFIG=configs/pretrain_50.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh --outputDir runs/pretrain_50_scalar_stratified
CONFIG=configs/pretrain_StoH.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh --outputDir runs/pretrain_StoH_scalar_stratified
```

### 划分与训练统计

`data.propertiesPath` 默认指向项目根目录的 `mp_properties.csv`。体积模量、剪切模量任一项有有限数值即计为有模量标签，电子介电常数、总介电常数任一项有有限数值即计为有介电标签。标签覆盖率分为四类，各类按约 8∶1∶1 分配，等价结构整组进入同一分区。清单中的 `propertyCategoryCounts` 记录各分区的四类计数。

在项目根目录运行以下命令可复用已有的标量缓存和结构分组，并按新训练集拟合统计。首次准备时省略 `--resplitFrom` 参数，脚本会处理原始源文件。

```bash
python prepareData.py --config configs/pretrain_30.yaml --resplitFrom runs/dataPreparation/manifest.json
python fitStatistics.py --config configs/pretrain_30.yaml --workers 8
python fitStatistics.py --config configs/pretrain_StoH.yaml --workers 8
```

30% 和 50% 掩码共用 `statistics_scalar_HtoH.json`，由 `data.statisticsMaskRatio: 0.30` 固定统计时的可见块参考。StoH 的 `statistics_scalar_StoH.json` 使用全块参考。以上统计只从训练分区拟合。CPU 可用多进程，选择 `--device cuda` 时使用一个进程。

### 按需重建完整 SOC

`configs/pretrain_SOC.yaml` 显式选择 `fullSOC`，从原始 .pth 重建独立的 `pretrain_SOC` 缓存、清单和统计。需要服务器有足够空间容纳整套复数矩阵。

```bash
python prepareData.py --config configs/pretrain_SOC.yaml --workers 4
python fitStatistics.py --config configs/pretrain_SOC.yaml --workers 8
CONFIG=configs/pretrain_SOC.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh
```

旧实验评估或续训时，使用该运行目录中的 `resolvedConfig.yaml`，其中记录了对应的清单和冻结统计路径。没有表示字段的历史 checkpoint 和统计按 `fullSOC` 读取，这类旧配置需要显式指定 `model.representation: fullSOC`。标量和 SOC 模型的输入与输出维度不同，跨表示须从头训练。

## 本机运行

已在 WSL Ubuntu 创建独立 conda 环境 **MARCH**，并在 RTX 4070 上完成真实数据冒烟测试。环境位置为 `/home/wang_zy/miniconda3/envs/MARCH`。

```bash
cd /mnt/d/prjs/MARCH
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate MARCH
bash scripts/runSmoke.sh
# 离线模式：
bash scripts/runSmoke.sh --wandbMode offline
```

`runSmoke.sh` 只准备配置中明确列出的 8 个源文件，划分为 6 个训练、2 个验证材料，并运行至多 8 个优化步骤；不会加载 4,000 个材料。它对准备、统计和训练使用同一配置，可通过 `CONFIG` 或 `--config` 指定配置，其余参数传给训练入口。

新机器安装：

```bash
bash scripts/setupEnvironment.sh
# 无 GPU 的登录节点可显式只安装依赖；之后在 GPU 节点运行默认检查：
MARCH_SKIP_CUDA_CHECK=1 bash scripts/setupEnvironment.sh
```

安装脚本需要已有 conda；非默认位置可设置 `CONDA_BIN=/path/to/conda`。默认检查 CUDA、scatter 反传和 cluster GPU 算子。核心依赖沿用 NextHAM：PyTorch 2.2.0/CUDA 12.1、e3nn 0.5.6、PyG 2.6.1、timm 1.0.17 及匹配的 scatter/cluster wheels。`environment.yml` 提供 conda 引导，`requirements.txt` 提供直接依赖，`requirements.lock.txt` 固定实际验证的完整依赖。

## 服务器预训练与恢复

复制项目到服务器并安装环境。复制示例配置，按服务器实际路径修改 `sourceRoot`、`cacheRoot` 等字段：

数据准备可用 `--workers 4` 同时处理 4 个文件，也可在 YAML 的 `data.prepareWorkers` 中设置进程数。命令行优先，默认值为 1。

```bash
cp configs/server.example.yaml configs/server.yaml
# 编辑 configs/server.yaml 后，三个阶段使用同一配置：
python prepareData.py --config configs/server.yaml
python fitStatistics.py --config configs/server.yaml
CONFIG=configs/server.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh
# 同配置、同卡数恢复：
CONFIG=configs/server.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh --resume runs/serverPretrain/latest.pt
# 离线服务器：
CONFIG=configs/server.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh --wandbMode offline
# 最终测试集只在显式调用时读取：
python evaluate.py --config configs/server.yaml --checkpoint runs/serverPretrain/best.pt --split test
```

准备和统计流程只执行一次，不由各训练 rank 重复执行。紧凑缓存、清单、统计文件及恢复检查点应在各节点相同路径可见。多机在各节点设置相同的 `NNODES`、`NPROC_PER_NODE`、`MASTER_ADDR`、`MASTER_PORT` 及各自的 `NODE_RANK`，运行同一脚本。训练不硬编码 GPU 数量；验证分片不填充重复样本。训练每 epoch 最多丢弃 worldSize-1 个随机尾部材料以对齐 rank，并记录实际丢弃数。

基础配置每卡一次处理一个完整晶体，服务器配置按原子数和边数动态组批。两者都通过 `gradientAccumulation` 累积材料梯度。主模型为四层、392 维隐藏表示，smoke 仍为四层，使用 98 维。训练使用 FP32，大图显存取决于全部有效块数量，不会静默截断长程块。

检查点保存模型、优化器、调度器、逐 rank 随机状态、epoch 内样本偏移、清单、冻结统计和 wandb ID。恢复要求相同 worldSize、数据清单及统计，允许修改输出目录、运行名、日志设置和 `maxOptimizerSteps`；其余训练语义须保持一致。CUDA scatter 的数值非确定性意味着不承诺逐位一致。

### 按原子数和边数动态组批

`configs/pretrain_30.yaml` 给出了当前训练集的标定起点。每卡每次前向同时满足 `training.maxAtomsPerDevice` 和 `training.maxEdgesPerDevice`。首次使用时，rank 0 从训练缓存读取大小，写入 manifest 同目录的 `*.train-sizes.json`。每个 epoch 将训练材料打乱，在 `bucketSize`（默认 256）个材料的窗口内按原子数排序并装批。DDP 将边数接近的 batch 分给同一轮的各卡，随机化轮次和卡间顺序。每个累积窗口按所有卡实际处理的材料总数平均损失。单个材料超预算时，启动检查会列出其 ID 和大小。

```bash
# CPU 预览候选 batch 的材料 ID、原子数和边数
python calibrateBatch.py --config configs/pretrain_30.yaml

# 在一张空闲卡上重复实测前向、反向、梯度累积和 Adam 更新
CUDA_VISIBLE_DEVICES=0 python calibrateBatch.py --config configs/pretrain_30.yaml --measure
```

在原划分的 13,600 个训练晶体上，标量主模型以单卡 A800 80GB、FP32、每卡最多 384 个原子和 40,000 条边、梯度累积 2 次实测。每个配置选择 8 组代表性 batch，各执行两次优化步骤，最大样本为 39,987 条边。30% 和 50% 掩码的峰值分配显存均为 37.12 GiB，StoH 为 34.68 GiB。这些结果不含 DDP 通信开销。更换显卡、数据集或使用完整 SOC 时需重新标定。

标定时可用 `--maxAtomsPerDevice`、`--maxEdgesPerDevice` 尝试其他上限。比较各档输出的 `allocatedMiB`、`reservedMiB` 和耗时，并为 DDP 通信及未抽到的 batch 留出余量。新实验可直接使用动态配置。若从同表示的固定组批实验切换，须使用 epoch 边界的 checkpoint。切换会继承模型、优化器、调度器与进度，在新目录内重新记录最佳验证损失。

```bash
CONFIG=runs/pretrain_30_scalar/resolvedConfig.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh \
  --switchToDynamic --resume runs/pretrain_30_scalar_fixed/latest.pt
# 后续以动态 checkpoint 精确续训
CONFIG=runs/pretrain_30_scalar/resolvedConfig.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh \
  --resume runs/pretrain_30_scalar/latest.pt
```

`metrics.jsonl` 的 `system/stepPeakMemoryMiB` 是单次优化步骤内各卡已分配显存峰值的最大值。`train/materialsPerSecond`、`train/edgesPerSecond` 是该步的全局吞吐。可结合 `train/materialsInStep` 比较不同预算下的有效 batch 大小。验证复用训练的原子数、边数和分桶预算，各卡独立组批，单原子晶体单独前向以保持 FP32 指标可比。所有指标按晶体等权汇总。固定组批配置仍逐晶体验证。验证日志的 `validation/elapsedSeconds` 和 `validation/peakMemoryMiB` 分别记录耗时和各卡最高分配显存，首次建索引耗时另计。

### 结构到哈密顿矩阵预训练（StoH）

`configs/pretrain_StoH.yaml` 继承 `pretrain_30.yaml`。从随机权重训练，复用同一份 manifest、晶体缓存和组批索引。训练入口、四层 NextHAM、TraceGrad、标量重建头、Adam 和学习率调度保持一致。只替换输入编码器，同种子下共享模块的初始参数相同。各模块参数量见 `runMetadata.json` 的 `moduleParameters`。

在已有训练缓存的服务器上运行以下命令。首次训练先拟合独立统计量，恢复训练时沿用同一文件。

```bash
export CONFIG=configs/pretrain_StoH.yaml
python fitStatistics.py --config "$CONFIG" --device cuda
CUDA_VISIBLE_DEVICES=0 python calibrateBatch.py --config "$CONFIG" --measure
NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh --outputDir runs/pretrain_StoH_scalar_stratified

# 中断后恢复
CONFIG=runs/pretrain_StoH_scalar_stratified/resolvedConfig.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh \
  --resume runs/pretrain_StoH_scalar_stratified/latest.pt
# 仅在最终评估时使用测试集
python evaluate.py --config "$CONFIG" --checkpoint runs/pretrain_StoH_scalar_stratified/best.pt --split test
```

- `model.inputMode: structureOnly` 只允许 `atomicNumbers`、`edgeIndex`、`edgeVec` 进入模型。预测范围是缓存中的周期块。推理时需要按同样的规则提供周期图。未指定模式的旧配置继续使用 `hAndS`。
- 对每个晶体在全部有效块上计算 `cAll = Re⟨S,H⟩ / ⟨S,S⟩`，监督目标为 `H - cAll S`。原始能量零点无法从定零后的预测单独恢复。只用训练集的定零 H 拟合分组 RMS，保存到 `runs/dataPreparationStratified/statistics_scalar_StoH.json`。不同任务的统计文件不能混用。
- StoH 训练的 `actualMaskRatio` 为 0，`supervisedRatio` 为 1。所有有效块参与现有分层损失，按全块验证损失选择 `best.pt`。验证和测试同时报告 `rawMae`、`onsiteMae`、`offsiteMae`，每类仅平均含该类块的材料。
- 继承的 `maskRatio: 0.30` 只用于配对评分。复用 H → H 的验证种子、闭包和重采样，在可见集合上分别对预测 H 和真值 H 求能量参考，只对隐藏块的有效矩阵元计算 `paired30RawMae`。实际掩码比例见 `paired30ActualMaskRatio`。该过程复用同一次前向，评分侧的 S 和真值不会进入模型。

**数值保护与历史结果**　新训练的 H → H 和 StoH 都在 NextHAM 等变归一化之前，对每个节点或边的同一类非标量 irrep 计算均方值。若均方值低于 FP32 的机器精度，就将整组置零，避免几何对称性造成的舍入残差被逐层放大。对应的 RMS 阈值约为 `3.45e-4`，见 `runMetadata.json` 的 `irrepRmsFloor`。归一化层的原始 epsilon 和可训练参数不变。模型通过 PyTorch `state_dict` 的版本元数据区分新旧行为。旧 H → H 检查点在评估、恢复及再次保存时沿用原算法，阈值为 0。严格配对时应从同一随机种子重新训练两条路线。

### Trace 和 Block 辅助损失

以下两个实验分别继承 H → H 30% 和 StoH 的配置，使用现有分层划分、缓存及各自的训练集统计，从随机权重开始训练。两份配置使用独立的输出目录。运行前可用对应配置执行 `calibrateBatch.py --measure` 复核显存预算。

```bash
CONFIG=configs/pretrain_30_traceBlock.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh
CONFIG=configs/pretrain_StoH_traceBlock.yaml NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh

# 以 H → H 为例，恢复训练并独立评估验证集
RUN=runs/pretrain_30_traceBlock_scalar_stratified
CONFIG="$RUN/resolvedConfig.yaml" NPROC_PER_NODE=4 bash scripts/runMultiGpu.sh --resume "$RUN/latest.pt"
python evaluate.py --config "$RUN/resolvedConfig.yaml" --checkpoint "$RUN/best.pt" --split validation
```

两项权重均为有限非负数，缺省为 0。将任一权重改为 0 可关闭该项，两项均为 0 时沿用基线。消融实验应另设 `outputDir`。精确续训要求权重与检查点一致，独立评估使用检查点中的模型和损失设置。

```yaml
loss:
  traceWeight: 0.1
  blockWeight: 0.1
```

令 $H_b^*$ 为定零后的真实块，$\hat H_b$ 为合并重复块并完成 Hermitian 投影的预测，$N_b$ 为有效矩阵元数，$\sigma$ 为统计文件中的 `h.global`。只在有效矩阵元上计算

$$
T_b^*=\log\left(1+\frac{\|H_b^*\|_F^2}{N_b\sigma^2}\right),\qquad
\ell_{T,b}=|\hat T_b-T_b^*|,\qquad
\ell_{B,b}=\frac{\|\hat H_b-H_b^*\|_F}{\sqrt{N_b}\,\sigma}.
$$

启用 Trace 时，第三层 Transformer 的 TraceGrad 不变量由独立线性头读出，每块预测一个 $\hat T_b$。主模型增加 257 个参数，smoke 增加 65 个。两项辅助损失都沿用重建损失的块选择和分层平均。H → H 仅监督隐藏块，StoH 监督全部有效块。

$$
L=L_{\mathrm{recon}}+w_T L_{\mathrm{trace}}+w_B L_{\mathrm{block}}.
$$

- 终端、`metrics.jsonl` 和 W&B 的 `train/`、`validation/` 下，`loss` 是总损失。启用任一辅助项时额外报告未加权的 `reconLoss`、`traceLoss` 和 `blockLoss`，关闭的辅助项记为 0。基线保留原有损失字段。
- `best.pt` 和 `bestValidationLoss` 始终按验证集原重建损失选优。辅助实验使用 `validation/reconLoss`，基线使用 `validation/loss`。
- 验证和独立评估均报告 `rawMae`、`onsiteMae` 和 `offsiteMae`。每个晶体先在受监督块的有效矩阵元上计算分类 MAE，再按含该类监督的晶体等权平均。整个分区都缺少某类监督时省略该字段。StoH 的 `paired30RawMae` 仍单独报告。

## 模块边界和可替换接口

| 模块 | 责任 |
| --- | --- |
| `march/data` | 18 字段加载、周期图、结构划分、保守闭包、可见参考、冻结统计 |
| `march/codec` | 官方空间轨道或 SOC 分解/逆变换、壳层排列、有效 irrep 元数据、官方旋转 |
| `march/models` | H/S 或纯结构输入编码、四层 NextHAM 骨架、TraceGrad、编码器接口 |
| `march/heads` | 按表示构造的等变重建头，可替换或扩展性质头 |
| `march/losses` | 重复副本合并、Hermitian 投影、分层重建及可选 Trace、Block 损失 |
| `march/optim` | 独立优化器和调度器工厂 |
| `march/training` | 单卡/DDP、累积、验证、完整状态恢复 |
| `march/logging` | rank 0 wandb 在线/离线和本地 JSONL |

`prepareSample` 返回隔离的 `modelInput` 与 `target`。使用完整配置构造 `ReconstructionModel(config)`。`forward(modelInput)` 默认只返回 `qPrediction`，启用 Trace 时额外返回 `tracePrediction`。`encode` 或显式 `returnFeatures=True` 可供后续读出。模型拒绝输入白名单之外的字段。默认重建头预测 729 个空间轨道系数（L=0…6），完整 SOC 模式预测 5,832 个实系数（四个复自旋块，J=0…7）。损失负责逆归一化和物理投影。最终节点特征合入重建上下文，确保末层节点更新也受到监督。

自有脚本和普通函数采用 lowerCamelCase；Python 特殊方法、pytest 注入参数和第三方源码保留框架原名。`thirdParty/nextHam/UPSTREAM.json` 记录来源、版本和 24 份原始源码/许可证文件的哈希；上游文件保持原样，适配代码置于 `march/`。`mp_properties.csv` 的标签覆盖率只用于划分。

## 数学与数据约定

- 原始文件为已审核的 18 字段列表，只使用结构、元素、边、H[15]、S[16] 和支持[17]；内存映射避免加载保留在文件中的大型本征向量。紧凑缓存不保存谱、H0、deltaH、费米能等 H 派生输入。
- 原始矩阵为 spin-major `[E,54,54]`，空间基组为四 s、两 p、两 d、一 f 壳层。官方分解按壳层对排列，标量为 `[E,729]`，完整 SOC 为 `[E,4,729]`。H/S 编码器将轨道支持显式编码为 81 个壳层对偶标量。StoH 仅在标签与评分侧使用轨道支持。
- 周期边满足 `edgeVec = T @ lattice + position[dst] - position[src]`。全部保存的有效块参与消息传递，没有距离专家或按 H 幅值构图。支持由轨道元数据决定；padding 不监督，真实零值监督。
- `maskGroup` 只依赖几何、元素和轨道支持，联合 Hermitian、重复和候选空间群副本；按有效块数选择最接近目标比例的闭包。对称性强的材料可能无法精确达到 30%，日志报告实际比例；无法形成可见/隐藏集合时明确排除。默认不使用时间反演。
- `lossOrbit` 仅供监督分组。迁移缓存沿用原 SOC 验证通过的分组，新生成的标量缓存使用空间轨道旋转验证 H/S 协变性。实际电子态不满足某几何对称性时仍保守联合遮蔽，不对其施加空间群投影，也不通过该协变检查决定输入或抽样。
- `cVis` 仅从可见 H/S 求得，固定块权重为 1。隐藏 H 输入严格为零，不填入 `-cVis*S`。参考分母太小时重采样；必要时仅依赖 S 选择最近的可行闭包比例，无法满足则报错，不读取隐藏 H 决定掩码。
- 归一化仅用训练集拟合 RMS。同一无序元素—径向壳层对的全部角动量通道和反向副本共享尺度，完整 SOC 模式还在自旋和实虚部间共享尺度。未见分组使用冻结的训练集全局尺度，不减去分量均值。
- 预测恢复物理尺度并官方逆变换后，先平均重复存储副本，再做 Hermitian 投影，再官方分解。损失按有效 irrep 的维度与尺度归一化，依次平均块内 irrep、等价成员、等价轨道、存在的 onsite/offsite 类型以及材料。
- TraceGrad 用作前三层特征增强。验证/冻结编码器也保留前向所需特征导数，不能用 `torch.inference_mode()` 包裹整个模型。

## 优化、日志与验收

主预设参考 NextHAM 实际训练路径：Adam，lr=5e-4，betas=(0.9,0.999)，eps=1e-8，weightDecay=0，100 epochs；timm cosine，warmup 5 epochs 从 1e-6 开始，最低 1e-5，默认不裁剪梯度。优化器模块将配置值传入实际优化器。smoke 关闭 warmup 并限制步骤数。

wandb 默认 project=MARCH、mode=online；凭据从标准环境变量或已有登录读取，项目不保存密钥。配置可设 `offline`，随后用 `wandb sync <离线目录>` 同步。只记录指标、配置和运行元数据，不上传原始 H/S。`runs/...` 保存 resolvedConfig、metrics.jsonl、wandbRun、latest/best 检查点及 summary；best 只由验证重建损失选择。

早期 H → H 的验收数据见[历史记录](reports/validation.md)。StoH 的配置继承、同种子初始化、输入隔离、能量平移、全块监督、物理对称性和配对评分由 `tests/testStoH.py` 检查。下列 GPU 检查使用完整训练集统计文件时，需先按上文拟合该文件。

```bash
python -m pytest
MARCH_SMOKE_SOURCE=/mnt/y/Materials_HAM_SOC_DATABASE/mp-1.pth python -m pytest tests/testData.py
python tests/checkModelGpu.py
python tests/checkOverfit.py
python tests/checkModelGpu.py --config configs/pretrain_StoH.yaml --report runs/stoHChecks/mainGpu.json
python tests/checkOverfit.py --config configs/pretrain_StoH.yaml --report runs/stoHChecks/overfitGpu.json
torchrun --standalone --nproc_per_node=4 tests/ddpConsistency.py \
  --inputMode structureOnly --device cuda --seed 2026 --output runs/stoHChecks/ddp-2026.json
# CPU 双进程验证，包含梯度累积和不完整的尾窗口：
OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 train.py --config configs/cpuDdpSmoke.yaml
# 已有 GPU 冒烟检查点的离线续训示例：
python train.py --config configs/smoke.yaml --resume runs/smokeOnline/latest.pt --outputDir runs/smokeResume --wandbMode offline --maxOptimizerSteps 10
```

四卡对照在更新参数之前先预热串行与 DDP 两条执行路径，使 TorchScript 在相同阶段执行。常规 FP32 训练的断点恢复可能存在舍入差异。需要逐位复核时，本次三步复现实验设置了 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`NCCL_ALGO=Ring`、`NCCL_PROTO=Simple`、`NCCL_MAX_NCHANNELS=1`，并在各进程启用 `torch.use_deterministic_algorithms(True)`，在 `torch.jit.optimized_execution(False)` 上下文内运行同一训练入口。这些诊断选项不会改变正式训练的默认设置。
