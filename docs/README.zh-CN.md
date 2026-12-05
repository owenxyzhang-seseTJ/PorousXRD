# PorousXRD 中文快速使用

PorousXRD 面向 MOF、COF 和相关晶体的粉末衍射选模。它用一份项目配置比较多个 CIF 或配体位姿，按相同的谱区间和权重拟合，并记录每个候选是否满足用户给出的化学约束。

## 与 GSAS-II 的分工

| 工作 | GSAS-II | PorousXRD |
| --- | --- | --- |
| 索引和精修 | 通用衍射工具，支持三斜索引、Rietveld、Pawley 和 Le Bail，也覆盖中子和飞行时间数据。 | 恒波长 X 射线有原生的索引、轮廓拟合和 Pawley 型基线。需要三斜索引或上游精修时，可在项目中调用 GSAS-II。 |
| 搜索和筛选 | 提供基于蒙特卡洛／模拟退火的原子和刚体搜索。 | 在给定晶胞、候选空间群和片段后，用 Sobol 初始点和差分进化直接拟合全谱，记录不同随机种子的结果，也可对 CIF 候选库批量评分。 |
| 化学核查与选模 | 提供晶体学限制、约束和精修诊断。 | 检查声明的组成、键长、按周期像计数的配位和短接触。候选违反化学约束时，即使 Rwp 最低也进入复核。GSAS-II 导出的 CIF 还会用同一组化学规则再检查一遍。 |
| 执行方式 | 图形界面和 Python API 均可读写 `.gpx` 项目。 | 用一份 `project.json` 交给 CLI、MCP 或 Codex Skill，输出候选 CIF、拟合与差谱、化学检查和落选原因。 |

[GSAS-II 官方教程](https://advancedphotonsource.github.io/GSAS-II-tutorials/tutorials.html) · [PorousXRD 项目格式](project.md) · [化学核查规则](../skills/porousxrd/references/chemistry.md)

## 仪器文件输入

命令行、JSON 项目和 MCP 共用同一套读取器，安装求解器时会一并安装。

| 厂商或来源 | 支持的输入 |
| --- | --- |
| Bruker、Siemens | `.brml`、文件头为 `RAW1.01` 或 `RAW4.00` 的 Bruker `.raw`、粉末 `.uxd` |
| Malvern Panalytical、旧款 Philips | `.xrdml`、Philips `.udf` 的 RawScan |
| Rigaku | `.ras`、`.rasx` |
| Shimadzu、STOE 及其他厂商 | 实测 2θ–强度的文本导出，如 `.xy`、`.xye`、`.csv` |
| GSAS／同步辐射 | 恒波长 FXY 或 FXYE 的 `BANK` 数据 |

```sh
porousxrd --workspace work inspect sample.rasx --list-scans
porousxrd --workspace work inspect sample.rasx --scan 1
```

多扫描文件用 `--scan` 或项目里的 `scan` 选定一条。报告记录所用扫描、角度轴、波长和权重来源。原生求解使用以度为单位的 2θ 和单一 X 射线波长。已知 Kα₁/Kα₂ 双线、摇摆曲线和 TOF 数据需要相应的精修流程。 [输入细节](project.md#inputs) · [公开实测验证](validation.md)

## 安装与运行

软件源码适用 BSD-3-Clause。GSAS-II 依上游说明单独安装。 [下载发布版](https://github.com/owenxyzhang-seseTJ/PorousXRD/releases) · [交给 agent 安装](../AGENTS.md)

```sh
python -m pip install porousxrd-0.4.0-py3-none-any.whl
porousxrd --workspace demo demo
porousxrd --workspace demo workflow demo.json
```

先用合成例查看 `report_file` 指向的报告。处理实测数据时，把衍射文件、校准文件和 CIF 放在项目目录。记录当前 2θ 轴对应的波长。等效角度沿用既有等效波长，归一化强度可显式使用等权。

```sh
porousxrd --gsasii-source /path/to/GSAS-II --workspace work index-pattern sample.xye \
  --wavelength 1.54056 --backend gsasii --systems monoclinic triclinic
porousxrd --gsasii-source /path/to/GSAS-II --workspace work workflow project.json
```

索引会给出晶胞候选。局部精修可从 CIF 开始。直接空间搜索还需要候选空间群及合理的片段。`runs` 保存候选 CIF、曲线、几何判据、精修诊断、可选 GSAS-II 项目和日志。 [项目格式示例](project.md) · [测试范围和结果](validation.md)

安装发布页中的 Skill，或将仓库的 `skills/porousxrd` 复制到 Codex 技能目录。用 `$porousxrd` 调用。它会记录数据轴、所用 GSAS-II 路径、构型先验和可辨识性证据。 [Skill](../skills/porousxrd/SKILL.md)
