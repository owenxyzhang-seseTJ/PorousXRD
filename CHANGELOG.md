# 更新记录

## v0.4.0

- 命令行、MCP 和项目工作流统一接入 XRDML、Bruker RAW1.01/RAW4.00 与 BRML、Rigaku RAS/RASX、UXD、Philips UDF 和 GSAS FXY/FXYE。
- `inspect --list-scans` 枚举扫描。多扫描需要明确选择，运行结果记录扫描、波长、强度处理和误差来源。
- 原生求解检查已知双线、波长冲突及非 2θ 轴。更新 Codex Skill 的仪器文件选择和校准检查。

## v0.3.0

- `workflow` 将原生和 GSAS-II 索引、已知片段位姿搜索、CIF 候选精修及报告串联为一个项目入口。
- `index-pattern` 从粉末谱提取峰位，支持晶胞先验与约化度量去重。GSAS-II 路径支持三斜索引。
- 增加间隔距离约束、成分检查、按周期像计数的配位核查、接触检查和 Pawley 基线。可要求关键化学检查全部执行后再选模。
- 兼容桥从该项目的观测窗口生成 GSAS-II Rietveld 和 Le Bail 项目、曲线与 CIF，并检查波长、权重和峰宽。
- 新增合成演示、Codex Skill 和公共验证入口。0.2.0 的原生计算 API 保留。新版日志使用 BLAKE2b，旧日志保留独立。

## v0.2.0

### 新增

- 可选安装项 `accelerated`，提供 Numba CPU 编译内核；基础 NumPy 路径继续可用。内核使用 FP64 / complex128，Numba 对候选与反射并行，每个反射按原子做补偿求和，关闭 fastmath。
- `ScatteringPlan` 固定晶胞、反射、元素、占位率和 Uiso；相同散射权重分组缓存，大输入使用有界反射/原子/候选块，不建立完整候选×反射×原子相位张量。
- `FixedCellScorer` 复用反射、LP、多重性、稀疏峰型及背景 QR。提供 `profile`、`gram`、`auto` 评分路径；Gram 对低残差和消减风险回退到显式残差。
- `screen-batch` CLI 与 `screen_batch` API/MCP/agent 工具，支持最多 2,000 个 CIF，输出完整 `scores.csv`、Top-K、精确物理分组诊断和现有哈希审计记录。
- `solve --batch-engine reference/auto/numpy/numba --threads N --batch-size N`。P1 片段使用批量平移、旋转与扭转解码；非 P1 搜索保留逐候选空间群展开。
- 独立批量评分基准脚本 `benchmarks/batch_screening_benchmark.py`，区分准备、首次编译/调用、预热评分及完整坐标展开成本，并报告评分与排名一致性。具体吞吐和加速比以保存的完整基准结果为准。

### 行为与兼容性

- 原有 `solve` 默认仍为 `reference`，保留即时更新的差分进化路径。显式批量模式采用向量化、整代 deferred 更新，相同种子可能产生不同搜索轨迹。
- `screen_batch` 使用固定晶胞、固定仪器、固定点误差的 Gaussian 目标，只拟合非负尺度和无约束 Chebyshev 背景。它不做结构松弛、晶胞/峰形精修或唯一性判定；原有 `screen` 的峰位预筛和精修流程继续保留。
- 不同晶胞、空间群设置、展开原子权重或轨道重数分别准备评分计划；异构 CIF 库可能几乎没有同组复用。
- `max_evaluations` 限制优化器的唯一完整目标计算，粗筛及最终标量参考重评分分别计数。结果明确包含 `evaluations.full`、`final_reference_rescore_evaluations` 和 `total_full_evaluations`；最终候选按参考分数重新排序。
- 显式要求未安装的 Numba 后端会报错；`auto` 在 Numba 可用时选择 Numba，否则选择 NumPy。线程参数只控制 Numba worker mask，并在结束或异常时恢复原值。

### 数值与接口防护

- 已准备 objective 与 template 的晶胞、空间群或仪器不一致时拒绝复用，避免混用散射权重和峰位。
- Gram preparation 主数组、评分块及内核临时存储分别进行预算检查；这些预算不等于整个 Python 进程的 RSS 上限。
- 新工具延续工作目录边界、输入哈希、schema 参数上限与独立运行目录。完整 CSV 保留 Top-K 之外的候选，不将被截断的返回列表误当成全部已评分记录。

### 范围

本版加速路径运行在 CPU；没有实现或实测 GPU 后端，也没有 MPI/多节点调度。没有新增中子、TOF、磁结构等原生物理模型。固定候选池的评分一致性与吞吐验证，不等价于未知 MOF/COF 的盲从头解析验证。

## v0.1.0

研究软件基线支持恒波长弹性 X 射线前向模型、变量投影精修、候选索引、已知片段直接空间搜索、P1 振幅相位恢复实验、CLI/MCP/agent 接口和 GSAS-II 兼容桥。 [功能矩阵](docs/feature_matrix.md)
