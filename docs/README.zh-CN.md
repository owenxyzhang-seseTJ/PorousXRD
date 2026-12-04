# PorousXRD 中文快速使用

PorousXRD 将 **GSAS-II** 的晶胞索引、Rietveld 精修和 Le Bail 强度提取接入同一项目，并提供原生的刚性片段搜索、CIF 排序和几何核查。安装包提供命令行、MCP 和 Codex Skill。软件源码适用 BSD-3-Clause，GSAS-II 依上游说明单独安装。 [下载发布版](https://github.com/owenxyzhang-seseTJ/PorousXRD/releases)

```sh
python -m pip install porousxrd-0.3.0-py3-none-any.whl
porousxrd --workspace demo demo
porousxrd --workspace demo workflow demo.json
```

先用合成例查看 `report_file` 指向的报告。处理实测数据时，把 `.xy` 或 `.xye`、校准文件和 CIF 放在项目目录。记录当前 2θ 轴对应的波长。等效角度使用既有等效波长，归一化强度可显式使用等权。

```sh
porousxrd --gsasii-source /path/to/GSAS-II --workspace work index-pattern sample.xye \
  --wavelength 1.54056 --backend gsasii --systems monoclinic triclinic
porousxrd --gsasii-source /path/to/GSAS-II --workspace work workflow project.json
```

索引会给出晶胞候选。局部精修可从 CIF 开始。直接空间搜索还需要候选空间群及合理的片段。`runs` 保存候选 CIF、曲线、几何判据、精修诊断、可选 GSAS-II 项目和日志。 [项目格式示例](project.md) · [测试范围和结果](validation.md)

安装发布页中的 Skill，或将仓库的 `skills/porousxrd` 复制到 Codex 技能目录。用 `$porousxrd` 调用。它会记录数据轴、所用 GSAS-II 路径、构型先验和可辨识性证据。 [Skill](../skills/porousxrd/SKILL.md)
