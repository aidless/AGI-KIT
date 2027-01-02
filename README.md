# AGI 研究套件 · AGI Research Kit

[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)  [![CI](https://github.com/aidless/AGI-KIT/actions/workflows/ci.yml/badge.svg)](https://github.com/aidless/AGI-KIT/actions/workflows/ci.yml)

离线入口使用仓库中已有的运行记录。先安装测试依赖，再运行 `make test`。Windows 构建与文档预检保留为独立任务。

**STATUS: WORK-IN-PROGRESS — not A yet.** Gap list is below. This repository is not a grade-A result.

CPU tool-use research prototype for reflection, strategy memory, a continual-learning safety gate, and bounded schema mutation.
The controlled L1 result is one auditable correction (Static 19/20, L1 20/20 on the held-out split of a 30-task manifest), not general superiority.
The manuscript is an unsubmitted draft. Withdrawn, and not results: a `p<0.01` claim, a 30% static baseline, and an internal 4.5 score.

Those 19/20 and 20/20 figures are `normalized_correct` on `logs/controlled_arithmetic/run-llama3b-20260802` (`summary.json` field `correct`). Stricter readings of the same trace, and a second committed run that does not show an L1 gain, are in [FAILURE_MODES.md](FAILURE_MODES.md).

<!-- l1-evidence
run: logs/controlled_arithmetic/run-llama3b-20260802
manifest: data/controlled_arithmetic_v1.json
static_normalized_correct: 19
l1_normalized_correct: 20
held_out_tasks: 20
manifest_tasks: 30
discordant_pairs: 1
recorded_mcnemar_p: 1.0
-->

Source code is Apache-2.0. Model weights and external datasets keep their own licenses. The unified manuscript (`papers/preprint_unified_en.md`) has not been submitted. See `papers/PUBLISHING.md`.

## Offline tests

Unit tests do not download models or `data/`. From a fresh clone:

```bash
pip install -r requirements-test.txt
make test
```

`make test` runs `pytest tests/unit`. That is the offline CI job (`.github/workflows/ci.yml`). `requirements.txt` and `pip install -e .` pull Torch and other live-stack packages; they are not required for this gate. `tests/test_c0a_*.py` import Meta's `are` package and are outside `make test`.

## Live experiments

Scripts under `experiments/` call a local model (Ollama or Transformers) or a dataset download. They are not part of `make test`, and their logs are not a substitute for the unit tests. See [experiments/README.md](experiments/README.md). Model downloads are optional and large (tens of GB). `scripts/setup_env.ps1` is a Windows helper for that live stack, not the offline test path.

## Large data

`data/` is committed and about 400 MB, mostly cached GAIA2-mini scenario JSON. Unit tests read the small controlled arithmetic manifest and recorded traces. They do not require a GAIA download or establish a GAIA score. See [data/README.md](data/README.md).

## Failure modes

[FAILURE_MODES.md](FAILURE_MODES.md): the cited L1 pair is one discordant task, schema mutation can apply with no eval, and the GAIA2 entry-point scaffold does not score the benchmark.

## Gaps (why this stays work-in-progress)

- L1 evidence is one 20-task held-out split of a 30-task manifest, one discordant pair, recorded paired p=1.0. That is not a general superiority result.
- The same manifest's committed `qwen3:0.6b` run does not replicate an L1 gain.
- The tree is large: many experiment scripts, papers, and a committed `data/` cache. Canonical GAIA2 scoring is not what `experiments/eval_gaia2.py` does.
- Schema and tool mutation are bounded in code and still unsafe to treat as a closed safety case (`applied_no_eval`, in-process `exec`).
- Archived logs keep the workstation paths written at run time. They are records, not setup instructions.


### 受控 L1 配对分析复算

README 顶部"19/20 Static 对 20/20 L1"的**唯一不一致对**来自
`logs/controlled_arithmetic/run-llama3b-20260802/`。复算：

```bash
python scripts/analyze_controlled_arithmetic.py \
    logs/controlled_arithmetic/run-llama3b-20260802
# 输出：n_pairs=20, l1_wins=1, l1_losses=0, discordant_pairs=1,
#       l1_activations=1, two_sided_exact_mcnemar_p=1.0
```

即 19/20 (Static) vs 20/20 (L1)，仅 1 对不一致，且 L1 干预激活 1 次——这是
可审计的修正（可归因到 reflection-retry 激活），但 McNemar p=1.0，**不构成
L1 优于 Static 的一般性声明**（README 顶部已如此限定）。

各受控运行逐对复算（2026-11-01 实测）：

| 运行 | n_pairs | L1 wins/losses | 不一致对 | L1 激活 | 精确 McNemar p |
|---|---:|---:|---:|---:|---:|
| `heldout-qwen25-20260802T1223` | 20 | 0/0 | 0 | 0 | 1.0 |
| `run-llama3b-20260802` | 20 | 1/0 | 1 | 1 | 1.0 |
| `run-qwen0.6b-20260802` | 20 | 1/4 | 5 | 0 | 0.375 |
| `smoke-llama-20260802` | 2 | 0/0 | 0 | 0 | 1.0 |
| `smoke-llama-v3-20260802` | 2 | 0/0 | 0 | 0 | 1.0 |

## 目录结构

```
AGI-KIT/
├── src/agi_kit/          # 可安装的包：agents / tools / rag / llms / evals
│   ├── agents/           # ReAct、plan-execute 等 agent 实现
│   ├── tools/            # 工具实现
│   ├── rag/              # 检索层
│   └── loop.py, reflect.py, meta.py, strategy_miner.py  # agent 循环 + 反思 + 策略记忆
├── experiments/          # 约 36 个可运行的 study / eval 脚本（不属于包）
│   ├── hello_agent.py    # 最小可跑 Tool-Use Agent(ReAct)
│   └── eval_gaia2.py     # GAIA / GAIA2 评测脚手架
├── tests/unit/           # 单元测试（make test）
├── papers/               # 稿件、图、TMLR 投稿包
├── configs/              # 实验配置
├── data/                 # 数据集与本地模型产物（体积大，约 400 MB，已随仓库提交）
├── logs/                 # 评测输出（大体积 trace / 采样文件由 .gitignore 排除）
├── Makefile, pyproject.toml  # 打包入口：make dev / make test / make lint / make serve
└── scripts/              # 辅助与构建脚本（含 Windows 用的 setup_env.ps1 / download_agi_set.ps1）
```
