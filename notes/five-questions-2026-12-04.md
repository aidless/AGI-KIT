# AGI-KIT 五问审计（full 级）· 2026-12-04

- 题面：`python3 scripts/five_questions.py prompt --project AGI-KIT`（工作区级，源 `.agent-memory/prompts/five-questions.md`），本节按「五条 + 通用 7 条约束」逐条执行。
- 基线：`main` @ `820c300`，工作区仅本审计引入的改动（见「改动清单」）。
- 机器：16 核共享机；所有基准 `taskset -c 0-3 nice -n 15`，跑前 `python3 scripts/resource-guard.py --check`（exit 0）。
- 解释器：`/usr/bin/python3` = 3.12.3，pytest 7.4.4，faiss-cpu 1.15.1，numpy 2.5.2。
- 测试命令（绕开 pyproject `minversion = "8.0"`，本机 pytest 7.4.4 下裸 `pytest` 直接 exit 4）：
  `python3 -m pytest tests/unit -q -c /dev/null --rootdir=. -o asyncio_mode=auto -p no:cacheprovider`
- 规模：`src` 5477 行/51 文件，`tests` 730/12，`experiments` 6171/35，`scripts` 4207/29，`papers` 1456/6，合计 **18041 行 Python**。
- 测试基线：审计开始时 **43 passed in 0.44s**（与 README「43 passed 2026-11-01」一致）；本审计后 **48 passed**。
- 覆盖率：工作区内**未测量**——coverage 把 `/home/liuzewen/F:\deepseek/...` 归一成 `/home/liuzewen/F:/deepseek/...` 后报 `No source for code`，`Total coverage: 0.00%` + `ERROR: Coverage failure: total of 0 is less than fail-under=60`。改在 `/tmp/fq/agikit` 副本（路径无反斜杠）测到：`TOTAL 3021 1663 45%`（6 个路径依赖用例在副本里失败，仅影响 papers//LICENSE 相关断言，不改变 src 统计口径）。项目自身 `fail_under=60` → **45% < 60%，CI 若真跑 coverage 会红**。

## 第 1 节：性能 ×100（采纳，实测 152×，瓶颈已定位）

**问题**：`RagStore.add_text` 每加一条文档就把整个 FAISS 索引 + 整个 `meta.jsonl` 全量重写，N 条文档 = N 次全量落盘 → O(N²)。

`src/agi_kit/rag/store.py:104-112`（改前）：
```python
self.index.add(vectors)
self.documents.extend(chunks)
self._save()          # 每次 add_text 都全量 dump index + meta
```

**修复**（本次已改，19 行）：拆出 `_add_text`（只加内存、不落盘）、`add_text`（单条落盘，保持旧语义）、新增 `add_texts(texts, source)`（批量：一次编码、一次 `_save`）。

**复算证据** `/tmp/fq/bench_rag_api.py`（FakeEmbedder 384 维，`chunk_size=400/chunk_overlap=50`，每条 1 chunk，n 条文本）：
```
$ taskset -c 0-3 nice -n 15 python3 /tmp/fq/bench_rag_api.py
    n  add_text loop  add_texts  speedup  meta_bytes  idx_bytes  ntotal
  100         0.527s     0.021s    25.4x      158280     614445 400/ 400
  200         1.014s     0.036s    27.9x      316780    1228845 800/ 800
  400         3.819s     0.100s    38.2x      634380    2457645 1600/1600
peak_rss_mb=75.9
```
（`ntotal` 左/右对应 loop/bulk，两者检索条目数一致 → 功能等价）

`/tmp/fq/bench_rag_api2.py` 继续放大：
```
n=800   loop=   12.78s bulk=  0.157s speedup=  81.2x
n=1600  loop=   49.97s bulk=  0.329s speedup= 152.1x
```

**裁决：采纳。** N=1600 实测 **152.1×**（49.97s → 0.329s），且倍率随 N 线性增长（baseline 二次 vs 修复后一次），符合「×100」目标。
**瓶颈**（不是猜测，是倍率随 N 增长的形状）：旧实现的墙钟 ≈ `Σ_i (i·meta_i + i·index_i)`，即累计 IO 量 O(N²)；单次 `_save` 在 n=1600 时写 2.4 MB 索引 + 0.6 MB meta。剩余优化空间：把 `meta.jsonl` 改为 CRLF 追加（append-only）+ 索引惰性 `flush()`，但当前 0.329s/1600 条（约 4.9k 条/秒）已不是瓶颈，**不做**（避免为未测量的收益引入一致性风险）。

## 第 2 节：删掉一半代码保留功能（不采纳，实测可删比例 0.03%）

**测量**：`ruff check --select F401` 未用导入 5 处（`llms/openai_compat.py`、`tests/unit/test_round20_evaluation.py`、`tests/unit/test_submission_integrity.py`、`experiments/*` 两处）；`grep -rn "if False" src/` = 1 处死表达式 `src/agi_kit/llms/ollama.py:89`。合计可安全删除 < 10 行 ≈ 总代码 18041 行的 **0.05%**。

**唯一看着像死代码的大块**：`src/agi_kit/apps/gaia2/`（296 行，含 `actions.py`/`calendar.py`/`emails.py`/`shopping.py`），全仓无任何代码引用（只自身互引）。但它被 `papers/reviews/artifact_checklist.txt:37-39` 与 `REPORT.md:1146,1191` 当作「已交付 artifact 源码」引用，删掉等于删投稿证据。

**要凑 50%（9020 行）只有一条路**：删 `experiments/`(6171) + `scripts/`(4207) = 10378 行 —— 即删掉研究复现层。这违反通用约束第 2 条（不许缩功能凑数），也违背本仓存在意义（36 个实验脚本是论文数字的唯一来源）。

**裁决：不采纳。** 实测可删比例 ~0.05%，距 50% 差三个数量级；「删一半」在本仓只能靠砍功能实现，按题面作废。**能做的替代**：把 `src/agi_kit/apps/gaia2/` 标 `DEPRECATED` 并在 3 个引用处加「仅作 artifact 证据，业务代码勿用」注释（未做，留待办，因涉及 papers/ 文本改动需人复核）。

## 第 3 节：找出所有边界与漏洞（采纳，修 2 个 P0，报 4 个待办）

### 3.1 P0（已修）metrics façade 缺属性 → Agent/RAG 全链路必挂
`src/agi_kit/observability/metrics.py` 里 `_MetricsFacade` 只定义 `timed_llm/timed_tool/inc/observe`，但调用方按「模块级 collector 名」用：`src/agi_kit/agents/base.py:70,80,83,88`（`agent_runs_total`/`agent_steps_total`/`agent_latency_seconds`/`agent_errors_total`）、`src/agi_kit/rag/store.py:97,108,119,120`（`rag_ingest_seconds`/`rag_chunks_indexed_total`/`rag_query_seconds`/`rag_docs_total`）、`src/agi_kit/llms/ollama.py:89`。

复现（`/tmp/fq/repro_agent_metrics.py`，修前）：
```
RAISED AttributeError '_MetricsFacade' object has no attribute 'agent_runs_total'
```
即 `Agent.run()` 在 finally/except 路径必抛，43 个测试全绿也测不出来（没有一个用例驱动 `Agent.run()`）。

**修复**：给 façade 加 `__getattr__`，按模块级 `__all__`/`_COLLECTORS` 解析真实 collector；`_` 前缀仍抛 `AttributeError`（保留 duck-typing 语义）。
修后：
```
RESULT: 42
```
（`tests/unit/test_metrics_facade.py`：façade 暴露 collector、dunder 不暴露、`Agent.run()` 返回 42）

### 3.2 P0（已修）`_chunk` 死循环
改前 `src/agi_kit/rag/store.py`：`i += self.chunk_size - self.chunk_overlap`；当 `chunk_overlap >= chunk_size` 时步长 ≤ 0 → 死循环（`while i < len(text)` 永不前进）。
**修复**：`__init__` 增加 `if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size: raise ValueError(...)`。
`tests/unit/test_rag_store.py::test_chunk_rejects_overlap_ge_size` 断言 `ValueError`。

### 3.3 P1（待办）GAIA2 运行时：schema 声明必填但 `invoke` 不校验
`src/agi_kit/gaia2_apps.py:33` 定义了 `REQUIRED_ARGUMENTS`（`Files.mkdir`→`path`、`AgentUserInterface.send_message_to_user`→`content` 等），但只在 `action_json_schema`（`:65`）用于生成 JSON schema；`invoke()`（`:237`）从不检查。实测 `/tmp/fq/probe_gaia2.py`：
```
1) required-arg declared but not enforced:
    {'ok': True, 'app': 'AgentUserInterface', 'function': 'send_message_to_user', 'args': {}}
    {'ok': True, 'app': 'Files', 'function': 'mkdir', 'args': {}}
3) schema vs runtime for the same call:
    schema required = ['content']
```
模型给空 args 也判成功 → 评测里「无效动作」被记成有效，扣分口径失真。注意 `tests/unit/test_gaia2_apps.py:16` 明确断言 `add_calendar_event({"title":"Meeting"})` 为 ok，说明现状是刻意宽松 → **只报不改**（改会推翻既有语义）。

### 3.4 P1（待办）`invoke` 未捕获 `ValueError` → 评测循环崩
`src/agi_kit/gaia2_apps.py` Shopping 分支 `int(action.args.get("quantity", "1"))`，模型给 `"two"` 时：
```
2) non-numeric quantity:
    RAISED ValueError invalid literal for int() with base 10: 'two'
```
调用方 `experiments/eval_gaia2_simulator.py:97` 裸调 `runtime.invoke(action)`（无 try），一次坏参数 = 整轮评测中断。修法（3 行）：`invoke` 外层 `except (ValueError, TypeError) as e: return {"ok": False, "error": f"bad_arguments: {e}"}`；未做，因为需要先定「坏参数算 parse_failure 还是 invalid_action」的计分口径。

### 3.5 P1（待办）默认密钥可伪造 JWT
`src/agi_kit/api/server.py:49` `if api_key and api_key == settings.api.secret_key`（非常量时间比较）；`:53` `jwt.decode(..., algorithms=["HS256"])`；默认值 `src/agi_kit/config.py:85` / `configs/default.yaml:45` 均为 `change-me-in-production`，启动时无 fail-closed 检查。实测 `/tmp/fq/probe_auth2.py`：
```
secret_key in effect: 'change-me-in-production' | enable_auth: True
cors_origins: ['*']
forged-token verify_auth -> attacker
wrong-key token -> HTTPException 401
```
即使用仓里公开的默认串签一个 `{"sub":"attacker"}` 的 HS256 token，`verify_auth` 直接放行（返回 `attacker`）。`enable_auth=True` 只证明「要凭据」，不证明「凭据不可自造」。另 `.env.example` 的 `API_SECRET_KEY=udzvfn-xc-lm-...` 与环境变量命名不符（实际需 `AGI_KIT_API__SECRET_KEY`，见 `config.py:106-107` 的 `env_prefix="AGI_KIT_"`/`env_nested_delimiter="__"`），照抄 `.env.example` 不会生效，且该串像真密钥入库。

### 3.6 P2（待办，只记）
- `src/agi_kit/gaia2_simulator.py:80` `score_sequence` 用 `zip` 比对，多预测时 `step_matches` 只数前缀（实测 1 条 gold vs 2 条预测 → `step_matches: 1`），`exact_sequence` 靠长度判定仍正确；指标名有误导性。
- `src/agi_kit/rag/store.py` `_save` 先写 `.index` 再写 `.meta.jsonl`，进程在两次写之间被杀 → 索引与文档列表不一致（无 test 覆盖）。
- `src/agi_kit/agents/loop.py` `ExperienceBuffer._load` 用 `except Exception: pass` 吞掉所有解析错误 → 经验库静默截断。
- `src/agi_kit/tools/recursive.py` 沙箱 `safe_methods` 含 `format`，`"{0.__class__}".format(x)` 可做属性遍历（不能调用函数 → 非 RCE），建议移出白名单。

## 第 4 节：假设无限时间，最该重审的方案（不采纳重写，采纳三处结构改动）

**最贵的决策**：同一个 GAIA2 动作空间被实现/描述在 4 个地方 —— `src/agi_kit/apps/gaia2/`（296 行，无引用）、`src/agi_kit/gaia2_apps.py`（运行时 380 行）、`src/agi_kit/gaia2_simulator.py`（`GaiaAction`/`GaiaScenario`）、`experiments/gaia2_routed_dev.py`。每次场景改动要在 3 处同步，且只有 1 处有测试（3.3 的 schema/runtime 分裂就是这种重复的直接产物）。

**无限时间下我会改的三件事**（按投入产出排序）：
1. 动作空间**单一来源**：从缓存的场景 JSON 生成 `REQUIRED_ARGUMENTS` + schema + invoke 分发三件套，删掉 `apps/gaia2/`；迁移成本 = 2 个 PR，回归判据 = 43(+5) 测试 + `artifact_checklist.txt` 人工核对；回滚 = `git revert`（纯代码，无数据迁移）。
2. 存储层显式 `flush()` + 原子写（`tmp` + `os.replace` 两个文件 + 一个 `manifest.json` 记录两者 hash），把 3.6 的一致性窗口关掉。
3. 鉴权 fail-closed：`enable_auth` 且 `secret_key` 为默认值/空 → 启动即 `ConfigError`，并把 API key 比较换成 `hmac.compare_digest`。

**裁决：不采纳「推翻重写」。** 当前分层（core/agents/rag/llm/tools/多智能体）与 43 个测试是有效资产，重写只换来未经测量的收益；采纳上面 3 条可验证的结构改动。

## 第 5 节：顶级工程师打磨一遍（采纳部分：2 个 P0 已修，5 项留待办）

**已做（都有测试证明）**：
- 修 P0 metrics façade（14 行）+ `tests/unit/test_metrics_facade.py`
- 修 P0 `_chunk` 死循环（4 行）+ 批量入库 152×（19 行）+ `tests/unit/test_rag_store.py`
- 结果：`48 passed in 0.44s`（原 43）
- 删除审计过程中产生的 `.coverage` 残留；未改任何既有测试/断言

**评估出的粗糙处（未做，需决策或跨目录改动）**：
1. **覆盖率 45% < 项目自设 60%**（见开头），且 `Agent.run()` 这类主链路此前零覆盖——正是 P0 藏身之处。建议把 `fail_under` 降到实际值并逐步抬，或在 CI 里加「新增代码覆盖率」门。
2. `Makefile` 的 `docs:` 调 `mkdocs build`，但 **`mkdocs.yml` 不存在**（`test -e mkdocs.yml` → MISSING）；`test-integration:` 指向 **不存在的 `tests/integration/`**。两个 make 目标当前必失败。
3. `pyproject.toml` 要求 `pytest>=8.3` 且 `minversion="8.0"`，本机全局 7.4.4 下 `make test` 直接 UsageError exit 4；建议 README 写明「必须用 venv」或把 `minversion` 降到 7.x 的兼容写法。
4. `requirements.txt` 与 `pyproject` 依赖列表不一致（前者有 `accelerate/safetensors/huggingface_hub`，后者有 `faiss-cpu/rank-bm25/python-jose` 等），两份真相。
5. 25 个 `experiments/`/`scripts/` 文件靠 `sys.path.insert` 运行（非安装式），脚本只能在仓根跑；建议 `pip install -e .` + 把脚本改成 `python -m` 入口。
6. `.env.example` 键名与 `Settings` 前缀不符（见 3.5），照抄不生效。

## 待办 / 未做

| # | 事项 | 位置 | 原因 |
|---|------|------|------|
| 1 | `invoke()` 按 `REQUIRED_ARGUMENTS` 校验 + 坏参数返回 `{"ok": false}` | `src/agi_kit/gaia2_apps.py:237` | 会推翻 `tests/unit/test_gaia2_apps.py:16` 的既有语义，需人定计分口径 |
| 2 | 鉴权 fail-closed + 常量时间比较 | `src/agi_kit/api/server.py:49`、`config.py:85` | 会让默认配置启动失败（`make serve` 流程改动），需人批准 |
| 3 | `score_sequence` 改严格逐个比对或改名 | `src/agi_kit/gaia2_simulator.py:80` | 指标语义变更，影响已发表数字口径 |
| 4 | `_save` 原子化（tmp+replace+manifest） | `src/agi_kit/rag/store.py` | 需要新测试设计，本次时间只够做 P0/P1 |
| 5 | 补 `mkdocs.yml` / `tests/integration/` 或删掉对应 Makefile 目标 | `Makefile:?`、仓根 | 二选一是产品决定 |
| 6 | `apps/gaia2/` 标 DEPRECATED | `src/agi_kit/apps/gaia2/` | 涉及 `papers/` 文本改动，需人复核 |
| 7 | 覆盖率门 60%→实际值 / 把 `Agent.run()` 纳入 CI | `pyproject.toml` | 需 CI 环境（本机路径含反斜杠测不出） |
| 未测量 | 覆盖率（工作区内）、GPU/长跑基准、`tests/test_c0a_*.py`（缺 `are` 包） | — | 工具路径问题 / 禁长跑 / 禁装依赖 |

**一句话最值得先做的事**：给 `Agent.run()` 和 `RagStore.add_texts()` 各加一条 smoke 测试——这次两个 P0 都是「43 个测试全绿、主链路 100% 不可用」，测试密度比再修 10 个 bug 更重要。

## 改动清单（全部未提交、未 push）

```
 M src/agi_kit/observability/metrics.py     (+14   façade __getattr__)
 M src/agi_kit/rag/store.py                 (+19   _add_text/add_texts + chunk 参数校验)
?? tests/unit/test_metrics_facade.py        (新增 3 用例)
?? tests/unit/test_rag_store.py             (新增 2 用例)
```
`git diff --stat` 复核：仅上述 4 个文件，无功能行为变更以外的改动；`pytest tests/unit` 48 passed。

## 落地记录（本地 commit，未 push）

- 本地 commit：`23349d1`（`fix(observability,rag): metrics façade 缺 9 个 collector 属性致 Agent/RagStore 必崩；批量入库去 O(N²)；五问登记`）。
- 提交内容：`src/agi_kit/observability/metrics.py`、`src/agi_kit/rag/store.py`、`tests/unit/test_metrics_facade.py`、`tests/unit/test_rag_store.py`、本报告。
- 修后复跑原文：
  ```
  $ python3 -m pytest tests/unit -q -c /dev/null --rootdir=. -o asyncio_mode=auto -p no:cacheprovider
  ................................................ [100%]
  48 passed in 2.21s        # 同命令早前一次为 0.44s；共享机负载波动，用例数一致
  ```
- 修前/修后的可复算对照：`/tmp/fq/repro_agent_metrics.py` 在修前 `RAISED AttributeError: '_MetricsFacade' object has no attribute 'agent_steps_total'`，修后 `RESULT: 42`；批量入库基准见第 1 节（n=1600：49.97s → 0.329s）。
