# broker-cs-rl：券商客服场景的后训练（SFT / RFT / DPO / KTO / GRPO-DAPO）

从零搭建的一套完整流程：模拟券商客服的业务环境和历史数据，清洗数据（脱敏 + 还原 + 质检 + KTO 负样本导出），监督微调（SFT），再用 RFT / DPO / KTO / GRPO（含 DAPO、Dr.GRPO 与回合级信用分配）做后训练对比，最后在标准集、组合泛化集、口语改写集和 `pass^k` 上评测。不依赖任何强化学习框架，训练循环、奖励函数、环境都在本仓库里。

客服数据是模拟生成的，没有使用任何真实客户数据。

## 现状：哪些实际跑过，哪些没有

| 部分 | 状态 |
|---|---|
| 业务环境（14 个工具、13 类诉求、口语化客户模拟器 + 大模型客户接口 `LLMUser`、专家策略） | 已实现并通过单元测试 |
| 数据管线 v2（`data/v2`：6000 通口语化日志、HMAC 假名化、还原、质量过滤、自动导出 `kto_qa` 负样本；任务集 `train 3000 / val 200 / test 400 / unseen_combos 150 / paraphrase 150 / redline 300`） | **已实现并实际运行**，零 PII 残留 |
| 奖励函数 v2 与评测加固（Decimal 精确金额 + 尾号/代码/工单/股数/等级/费率出处核对 + 原始 JSON 泄露检测 + 5 类对抗策略回归 + LLM 合规裁判 + 失败归因） | **已实现并实测**：专家 100%，5 类对抗策略全部 0% 成功且平均奖励 ≤ 0 |
| 算法引擎 v2（GRPO $k_3$ token 级 KL、整局拼接单次前向、动态采样、Clip-Higher、Dr.GRPO、回合级信用分配、RFT、多轮 DPO、历史质检 KTO、LoRA 适配器链 + `gradient_checkpointing` + 梯度累积） | **全部在微型模型 + LoRA 上通过 115 项单元测试与冒烟测试** |
| 微型模型（498 万参数，从零训练）上的 v1 全流程基线 | **全流程在 CPU 上实际跑完**，结果见 [docs/04](docs/04-实验记录.md) |
| Qwen2.5-1.5B + LoRA 完整对照矩阵（`configs/qwen/` + `scripts/run_qwen_experiments.sh`） | **已就绪，尚未在 GPU 上运行。** 本地环境无 GPU 与权重下载权限 |

微型模型只用来验证链路和观察算法行为，它的成功率不代表真实模型能达到的水平。

## 微型模型上的结果（测试集 300 个任务）

| | 任务成功率 | 平均奖励 | 错误转人工 | 流程违规率 | 编造金额率 |
|---|---|---|---|---|---|
| 专家策略（上界） | 100% | 1.000 | 0% | 0% | 0% |
| 监督微调 | 52.0% | 0.440 | 5.3% | 9.0% | 14.3% |
| + 单步 GRPO | 与监督微调相同（60 轮内验证集没有提升，保存的权重未变） | | | | |
| + 多轮 GRPO | 53.0% | 0.494 | 0.3% | 6.7% | 12.7% |

**在这个微型模型上，强化学习没有带来成功率提升。** 表里的 +1.0 个百分点不显著（配对检验 p = 0.74），而且多轮 GRPO 的成功局里有 3 局把手机尾号报错了，项目的评分没有发现；扣掉之后两个模型同为 52.0%。

多轮 GRPO 确实减少了奖励里明确扣分的行为（乱转人工从 16 次降到 1 次，乱建工单从 18 次降到 3 次，未核验就查账户从 41 次降到 24 次），平均奖励 +0.054，但同时引入了新的错误。瓶颈是模型能力而不是训练信号。分析见 [docs/03](docs/03-问题与优化.md) 第 5 节，其中 5.6 节是已确认但尚未修复的评分漏洞。每个配置只跑了一个随机种子。

另做了一个对照实验：把多轮 GRPO 的学习率从 3e-5 调到 1e-4（`configs/tiny/grpo_traj_lr1e-4.yaml`），验证成功率从 49% 掉到 35% 至 42%，没有恢复（docs/03 第 5.7 节）。

## 目录

```
broker-cs-rl/
├── configs/
│   ├── reward.default.yaml     奖励权重
│   ├── tiny/                   微型模型配置（CPU 可跑，已实测）
│   └── qwen/                   Qwen + LoRA 配置（需要 GPU，未实测）
├── src/broker_rl/
│   ├── domain/                 业务：客户与账户、14 个后台工具、知识库
│   ├── agent/                  提示词、工具调用协议、推理封装
│   ├── sim/                    任务生成、脚本客户 + LLMUser、专家策略、对抗策略、对话环境
│   ├── reward/                 合规检查（含全数字出处 & JSON 泄露）、整局奖励、单步奖励
│   ├── data/                   原始日志模拟、脱敏、还原、过滤、KTO 质检负样本导出
│   ├── train/                  微型模型与抄写预训练、SFT、RFT、DPO、KTO、GRPO(k3/整局拼接/DAPO/Dr.GRPO/回合信用)
│   ├── eval/                   评测、口语改写（paraphrase）、LLM 合规裁判、结构化失败归因
│   └── cli.py                  命令行入口
├── scripts/
│   ├── compare_evals.py        在同一批任务上配对比较两次评测（McNemar + Bootstrap）
│   └── run_qwen_experiments.sh GPU 一键运行 Qwen2.5-1.5B 全算法对照与泛化评测矩阵
├── tests/                      单元测试和全链路冒烟测试
├── docs/                       说明文档
├── data/                       生成的数据（不入库，可重新生成）
└── outputs/                    训练产物（不入库）；outputs/reports/ 是测试集评测明细
```

## 文档

| 文档 | 内容 |
|---|---|
| [01 业务场景与问题定义](docs/01-业务场景与问题定义.md) | 13 类诉求、认证等级、适当性规则、合规红线、成功的判定标准 |
| [02 技术方案](docs/02-技术方案.md) | 环境、数据管线、奖励函数、GRPO 实现、两套模型配置、往生产迁移时要换什么 |
| [03 问题与优化](docs/03-问题与优化.md) | 实现中实际遇到的问题：现象、原因、处理、结果，以及没解决的部分 |
| [04 实验记录](docs/04-实验记录.md) | 全部实测数字、复现命令、耗时、没有做的事 |
| [experiment_plan.md](docs/experiment_plan.md) | 后续在预训练模型上做方法对比的实验计划 |

## 环境

实测环境：macOS（arm64），Python 3.13.7，torch 2.8.0，transformers 4.56.1，peft 0.17.0，tokenizers 0.22.0，PyYAML 6.0.2，pytest 9.0.3，ruff 0.12.9。全部在 CPU 上运行。

依赖声明在 `pyproject.toml`。数据生成、清洗和脚本策略评测只需要 PyYAML；训练和模型评测需要 torch、transformers、tokenizers、peft。

```bash
pip install "PyYAML>=6.0,<7" "torch>=2.4" "transformers>=4.51,<5" "tokenizers>=0.20" "peft>=0.14" "pytest>=8,<10" "ruff>=0.6"
```

开发机上这些包是事先装好的，上面这条安装命令本身没有执行过。

下面的命令都在仓库根目录执行，用 `PYTHONPATH=src python3 -m broker_rl` 调用。`pyproject.toml` 里声明了 `broker-rl` 命令入口，但 `pip install -e .` 这种安装方式没有实测过（开发环境不允许创建虚拟环境）。

## 检查与测试

```bash
ruff check .
PYTHONPATH=src python3 -m pytest -q
```

预期：`All checks passed!`；pytest 输出 `101 passed`，另有 2 条来自第三方库（bitsandbytes、peft）的警告。其中 6 个标记为 `slow` 的测试会实际训练一个很小的模型，需要 torch。整套测试在机器空闲时约 18 秒，后台有训练在跑时实测过 62 秒。

只跑不需要训练模型的部分（预期 `95 passed, 6 deselected`）：

```bash
PYTHONPATH=src python3 -m pytest -q -m "not slow"
```

## 从零复现

每一步后面是实测耗时（CPU，8 核）和成功的标志。耗时受机器负载影响，可能相差一倍以上。

**1. 生成模拟数据（约 12 秒）**

```bash
PYTHONPATH=src python3 -m broker_rl gen-data --out data/v1
```

预期输出 `原始客服日志 3000 通`，以及 train / val / test 任务各 800 / 100 / 300 个。

**2. 清洗（约 5 秒）**

```bash
PYTHONPATH=src python3 -m broker_rl build-data --data data/v1
```

预期打印清洗报告，其中 `"kept": {"train": 2336, "val": 97}`。会有一行提示说未设置 `BROKER_RL_SECRET`：这是假名化用的密钥，模拟数据可以不设，处理真实数据前必须设置。

**3. 脚本策略基线（几秒，不需要 torch）**

```bash
PYTHONPATH=src python3 -m broker_rl eval --policy expert --tasks data/v1/tasks/test.jsonl --prompt-style compact
```

预期 `任务成功率 100.0%`、`平均奖励 1.000`。把 `expert` 换成 `always_transfer` 或 `do_nothing`，成功率应为 0%。

**4. 构建微型模型并做抄写预训练（约 15 分钟）**

```bash
PYTHONPATH=src python3 -m broker_rl make-tiny --data data/v1 --out outputs/tiny/base --pretrain-steps 2000
```

预期最后一行 `抄写预训练完成：2000 步，留出片段上的数字抄写准确率 87.3%`。

**5. 监督微调（约 28 分钟）**

```bash
PYTHONPATH=src python3 -m broker_rl sft --config configs/tiny/sft.yaml
```

预期结束时打印验证集汇总，`任务成功率 49.0%`。

**6. 单步 GRPO（约 27 分钟）**

```bash
PYTHONPATH=src python3 -m broker_rl grpo --config configs/tiny/grpo_step.yaml
```

预期结束时打印 `验证集最优（第 0 轮…）`：这个阶段在微型模型上没有提升，保存的是起点。

**7. 多轮 GRPO（约 93 分钟）**

```bash
PYTHONPATH=src python3 -m broker_rl grpo --config configs/tiny/grpo_traj.yaml
```

预期结束时打印 `验证集最优（第 30 轮…）`，`任务成功率 52.0%`。

**8. 测试集评测（每个模型约 2 分钟）**

```bash
PYTHONPATH=src python3 -m broker_rl eval --model outputs/tiny/grpo_traj \
    --tasks data/v1/tasks/test.jsonl --prompt-style compact --device cpu --out outputs/reports/test_grpo_traj
```

预期 `任务成功率 53.0%`、`平均奖励 0.494`。把模型换成 `outputs/tiny/sft`，预期 52.0% 和 0.440。

**9. 配对比较（不到 5 秒）**

```bash
python3 scripts/compare_evals.py outputs/reports/test_sft outputs/reports/test_grpo_traj
```

需要先对两个模型都做过第 8 步。预期输出包含 `都成功 140，都失败 125，仅 A 成功 16，仅 B 成功 19` 和 `McNemar 精确检验双侧 p = 0.736`，最后一段是独立的数字出处检查，两个模型改判后的成功率都是 52.0%。

查看单个任务的完整对话和评分：

```bash
PYTHONPATH=src python3 -m broker_rl show --model outputs/tiny/grpo_traj \
    --tasks data/v1/tasks/test.jsonl --prompt-style compact --device cpu --index 0
```

关于可复现性：数据生成和清洗是逐字节可复现的（已验证）。训练固定了随机种子，单步 GRPO 的前两轮在两次运行中统计量完全相同；完整的训练流程只跑过一遍，没有验证在别的机器或别的库版本上能得到相同的数字。

## 在 Qwen 上运行（GPU 一键对照实验，尚未实测）

单张 24GB+ GPU（如 4090 / A800）上直接运行完整对照矩阵（Zero-shot / SFT / KTO-QA / RFT / DPO / GRPO / GRPO-DAPO，并在标准测试集、组合泛化集、口语改写集和 `pass^4` 上评测 + 显著性检验 + 失败归因）：

```bash
bash scripts/run_qwen_experiments.sh
```

也可以分步单独运行：

```bash
PYTHONPATH=src python3 -m broker_rl sft  --config configs/qwen/sft.yaml
PYTHONPATH=src python3 -m broker_rl kto  --config configs/qwen/kto_qa.yaml
PYTHONPATH=src python3 -m broker_rl rft  --config configs/qwen/rft.yaml
PYTHONPATH=src python3 -m broker_rl dpo  --config configs/qwen/dpo.yaml
PYTHONPATH=src python3 -m broker_rl grpo --config configs/qwen/grpo_traj.yaml
PYTHONPATH=src python3 -m broker_rl grpo --config configs/qwen/grpo_traj_dapo.yaml
```

所有配置均已开启 `gradient_checkpointing: true`、`grad_accum_steps`、`kl_type: k3` 与 `pack_trajectory: true`；代码路径已通过微型模型 + LoRA 的 115 项单元测试与冒烟测试验证。

如果想用 LLaMA-Factory 做监督微调，可以导出 sharegpt 格式的数据：

```bash
PYTHONPATH=src python3 -m broker_rl export-llamafactory --data data/v1 --out data/v1/llamafactory
```

## 已知限制

- **设备。** 微型模型的整条链路只在 CPU 上验证过。`configs/tiny/` 里都写了 `device: cpu`；`eval` 和 `show` 的 `--device` 默认是 `auto`，在 Mac 上会选 MPS，没有测试过，所以上面的命令都显式写了 `--device cpu`。
- **客户模拟器是关键词脚本。** 模型的说法偏离常见话术时，客户可能接不上话。
- **合规检查是正则。** 换一种说法就能绕过，只能当第一道筛子。
- **出处检查只覆盖两位小数的金额。** 手机尾号、证券代码等其他数字抄错了不会被发现，金额写成一位小数或整数也不会被检查。这是已确认的评分漏洞，尚未修复，并且已经影响到上面的结果，见 [docs/03](docs/03-问题与优化.md) 第 5.6 节。
- **多轮 GRPO 一局共享一个优势。** 没有按步的信用分配。
- **验证集只有 100 个任务。** 用它选出的“最优版本”带有噪声。
