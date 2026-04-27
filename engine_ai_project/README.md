<<<<<<< HEAD
# 甲醇/柴油双燃料发动机智能优化平台

本项目用于构建发动机多输出预测、敏感性分析、强化学习优化与多目标优化的一体化科研流程，适用于论文产出与参数寻优测试。

## 1. 项目结构

```text
engine_ai_project/
├─ data/                  # 数据读取、DOE、预处理、模板数据
├─ models/                # 机器学习/深度学习/代理模型/AutoML
├─ rl/                    # 强化学习环境与训练器
├─ optimization/          # 多目标优化（NSGA-II/III、MOEA/D、MOPSO）
├─ sensitivity/           # Sobol/Morris/FAST/SHAP/PDP/ICE
├─ visualization/         # 自动绘图
├─ reports/               # 报告生成（Word/PDF）
├─ app/                   # Streamlit 数字孪生界面
├─ main.py                # 命令行主入口
├─ config.yaml            # 全局配置
└─ requirements.txt       # 依赖列表
```

## 2. 环境准备

建议 Python 版本：`3.10+`

```bash
cd engine_ai_project
pip install -r requirements.txt
```

## 3. 数据格式要求

默认读取路径由 `config.yaml` 指定：

- `data.file_path: data/engine_dataset_template.csv`

请采用“每行一个样本、每列一个变量”的宽表结构。当前测试变量如下：

### 输入变量 X（5个）
- `Compression Ratio`
- `Methanol Injection Quantity`
- `Methanol Injection Duration`
- `Diesel Injection Duration`
- `Injection Interval`

### 输出变量 Y（7个）
- `Pcyl`
- `HRR`
- `BMEP`
- `BSFC`
- `BTE`
- `NOx`
- `CO`

你可以直接参考并替换 `data/engine_dataset_template.csv`。

## 4. 一键运行命令

在项目根目录执行：

### 4.1 训练模型
```bash
python main.py --train
```

### 4.2 敏感性分析
```bash
python main.py --sensitivity
```

### 4.3 多目标优化
```bash
python main.py --optimize
```

### 4.4 强化学习优化
```bash
python main.py --rl
```

当前 RL 奖励目标：

- 越高越好：`Pcyl`、`HRR`、`BTE`
- 越低越好：`BSFC`、`NOx`、`CO`

### 4.5 自动生成报告
```bash
python main.py --report
```

### 4.6 DOE 样本设计
```bash
python main.py --doe lhs --n_samples 200
```

支持 DOE 方法：

- `full_factorial`
- `lhs`
- `bbd`
- `ccd`
- `sobol`

## 5. 推荐执行顺序

建议按以下顺序运行：

1. `python main.py --train`
2. `python main.py --sensitivity`
3. `python main.py --optimize`
4. `python main.py --rl`
5. `python main.py --report`

## 6. 输出结果说明

默认输出目录：`outputs/`

- `outputs/models/`：训练好的模型（`.joblib` / `.pth`）
- `outputs/figures/`：论文图（预测散点、残差、SHAP、Pareto、RL曲线等）
- `outputs/tables/`：模型评估表
- `outputs/sensitivity/`：Sobol/Morris/FAST/Permutation 结果
- `outputs/optimization/`：Pareto 解集、TOP10 推荐、Knee Point
- `outputs/rl/`：RL checkpoint、最终策略、最优状态
- `outputs/reports/`：Word/PDF 报告

## 7. Streamlit 实时预测界面

训练后可运行：

```bash
streamlit run app/streamlit_app.py
```

若提示找不到模型，请先执行：

```bash
python main.py --train
```

## 8. 常见问题（FAQ）

### Q1: 运行时报“找不到数据文件”
- 检查 `config.yaml` 的 `data.file_path` 是否正确。
- 确保数据文件在 `engine_ai_project/data/` 下。

### Q2: 更换了列名后无法训练
- 保证输出列在 `config.yaml -> data.target_columns` 中正确配置。
- 新增输入列可以直接加入 CSV/Excel（不在 `target_columns` 即可）。

### Q3: RL 训练速度慢
- 降低 `config.yaml -> rl.total_timesteps`
- 先用较小步数验证流程，再逐步加大。

## 9. 接入 GT-Power / CONVERGE 建议

1. 将仿真结果批量导出为 CSV/Excel。
2. 每行对应一个工况，列名与本项目字段对齐。
3. 替换 `data/engine_dataset_template.csv` 或更新 `config.yaml` 路径。
4. 重新执行训练/优化流程完成闭环。

---

如需进一步扩展（新增变量、目标函数权重、约束条件、真实仿真代理模型），建议先在 `config.yaml` 中固化配置，再迭代对应模块。
=======
# AI-Based-Dual-Fuel-Engine-Optimization-Platform
面向甲醇/柴油双燃料发动机高效低排放控制需求，构建发动机智能优化平台。以压缩比、甲醇喷油量、喷射持续时间、喷射间隔、缸内温度/压力等参数为输入，以缸压峰值（Pcyl）、放热率（HRR）、BMEP、燃烧持续期、BSFC、BTE、NOx、CO等性能与排放指标为输出，结合机器学习、强化学习与多目标优化算法，实现发动机参数预测、敏感性分析、代理模型构建及最优控制参数寻优，为发动机标定与燃烧优化提供数据驱动解决方案。
>>>>>>> c540ce0b0370fe4af9336a14307fe014e9799149
