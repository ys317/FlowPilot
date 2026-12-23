# FlowPilot

面向多 Agent 系统的 DAG 工作流编排与容错执行引擎。纯 Python 标准库实现，支持并行分支调度、条件分支、指数退避重试、结构化输出校验重试、超时控制、SQLite 检查点断点续跑、Token 预算熔断与 HITL 审批暂停/恢复。

## 为什么需要它

多 Agent 协作不能靠一个 `while` 循环串行调模型：研究、检索、评审等子任务往往可并行；长链路运行中模型限流、网络超时和进程重启不可避免，且写库/发消息等有副作用节点在崩溃恢复后不能简单重跑。FlowPilot 将控制流与执行状态显式持久化，用检查点恢复替代“从头重跑”。

```text
                  ┌────────► research_0 ─┐
                  │                      ▼
planner ──────────┼────────► research_1 ─► analyst_1 ─┐
                  │                      ┌────────────┤
                  ├────────► research_2 ─┤            ▼
                  │                      ▼         verifier ─► writer ─► critic
                  └────────► research_3 ─► analyst_2 ─┘
                         (并行 ThreadPool 调度，SQLite WAL 记录状态与事件)
```

## 核心能力

| 模块 | 说明 |
| --- | --- |
| `model.py` | DAG 定义、Kahn 拓扑校验与环检测、条件节点、`NodeContext`（依赖输入注入、`call_llm` Token 记账）、`HeuristicLLM` 与 `OpenAICompatibleLLM` |
| `engine.py` | 就绪节点并行调度（`ThreadPoolExecutor`）与串行对照模式、每节点独立超时线程、指数退避重试（最多 2s 退避上限）、`output_schema` 输出校验失败重试、`on_error=continue` 降级策略、`SimulatedCrash` 中断语义（不进入业务重试） |
| `store.py` | SQLite WAL + `synchronous=NORMAL`；**节点完成状态与审计事件合并到同一事务提交**，仅保留重试失败事件，将单节点落盘事务从 3–4 次降到 1 次；跨实例共享同一 DB 即可恢复运行 |
| `approval` | `kind="approval"` 节点无审批决策时返回 `RunResult(status="paused")`；`engine.resume(..., approvals={...})` 恢复时跳过已完成节点、放行或拒绝高风险节点 |

## 快速开始

```bash
python -m pytest -q                       # 31 项测试全部通过
python -m flowpilot.benchmark             # 生成 reports/benchmark_report.json
```

### 代码示例

```python
from flowpilot import Engine, Node, Workflow

wf = Workflow("research_pipeline")
wf.add(Node("plan", lambda c: {"topic": c.params["topic"]}))
wf.add(Node("search", lambda c: f"search: {c.inputs['plan']['topic']}", depends_on=("plan",), max_retries=2, retry_delay=0.2))
wf.add(Node("gate", kind="approval", depends_on=("search",)))

engine = Engine("runs.db", token_budget=50_000)
r1 = engine.run(wf, {"topic": "Agent 安全"})
if r1.status == "paused":
    # 人工审批通过后用同一 run_id 恢复；已完成节点不会重复执行
    r2 = engine.resume(wf, r1.run_id, approvals={"gate": True})
```

接入真实模型时传入 `OpenAICompatibleLLM(base_url=..., api_key=..., model=...)`，在节点函数里调用 `ctx.call_llm(prompt)` 即可自动计入 Token 预算。

## 实测评测指标

以下数据来自 `reports/benchmark_report.json` 实际运行结果（Windows，真实 SQLite WAL 落盘，工作节点用固定 sleep 模拟 IO/模型延迟）：

| 场景 | 实测结果 |
| --- | --- |
| 10 节点多分支 DAG（25 次串行 vs 25 次并行） | 串行均值 **279.39 ms**，并行均值 **169.77 ms**，加速比 **1.65x**（该图临界路径 150 ms，理论加速上限约 1.67x） |
| 单节点落盘与调度开销（120 节点空操作链） | 合并事务优化后均值 **1.61 ms/节点**（优化前 4.80 ms/节点） |
| 进程崩溃恢复（30 个用例，在节点完成后注入 `SimulatedCrash` 并更换全新 `Engine` 实例恢复） | 恢复完成率 **100%**；崩溃前已完成节点零重复执行率 **100%**，累计复用 **150 个**已完成执行结果 |
| 瞬时异常 + 结构化输出 Schema 修复重试（30 个用例，前 2 次模拟 429 限流 + 首轮非法枚举/越界数值） | 最终恢复率 **100%**，平均每轮处理 3.0 次额外尝试，最终结果全部符合 Schema |
| HITL 审批（20 组合法审批 + 20 组拒绝审批） | 合法审批恢复成功率 **100%**；暂停期与拒绝后的未授权副作用执行次数均为 **0** |
| 单元/集成测试 | **31 passed** |

## 设计边界

- **超时取消**：Python 线程无法被安全强杀，超时节点用 daemon 线程隔离并立即将节点判超时；底层业务函数仍需配合自身 HTTP 客户端 timeout，避免失控线程长期挂起。
- **幂等性边界**：FlowPilot 保证“已完成检查点节点在恢复时不重跑”；但若外部副作用发生在 checkpoint 提交前的最后一瞬间，生产接入仍建议在业务侧使用 `run_id + node_id` 作为幂等键。
- **持久化一致性取舍**：WAL + `synchronous=NORMAL` 可抵御进程崩溃丢数据，极端断电场景下可能丢失最后几个事务（对强度要求极高的场景可改 `FULL`）。
- 调度器面向单机多 Agent 编排，跨机分布式 worker 队列属于后续扩展方向。
