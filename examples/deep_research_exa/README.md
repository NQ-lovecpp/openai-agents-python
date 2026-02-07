# Deep Research Agent (Exa + Python)

这个示例演示如何用 OpenAI Agents SDK 构建一个“深度研究”智能体，具备：

- **Handoffs**：协调员智能体将任务转交给研究员或计算专家。
- **Functions**：调用 Exa 搜索与 Python 计算工具。
- **Agent loop**：终端交互式循环，支持连续追问。
- **Sessions**：使用 `SQLiteSession` 持久化会话上下文。
- **上下文管理**：限制历史长度，并支持查看原始模型输入与会话历史。

## 运行方式

1. 准备 Exa API Key：

```bash
export EXA_API_KEY="your_exa_api_key"
```

2. 运行示例：

```bash
python -m examples.deep_research_exa.main
```

## 交互命令

- `/raw`：查看最近一次模型调用的原始输入（含 instructions 和输入列表）。
- `/history`：查看完整会话历史。
- `/exit`：退出。

## 示例问题

- “帮我调研 2024 年 LLM agent 框架的主要趋势，并列出参考链接。”
- “计算 (sin(0.5) + 3**2) / 4 的值。”
- “比较 Exa 与传统搜索引擎在研究任务上的优势。”

## 说明

- `RunConfig.session_settings` 控制上下文回溯条数，默认限制为 20。
- `call_model_input_filter` 用于记录原始模型输入，便于调试与审计。
- `python_calculate` 仅支持安全的数学表达式，不执行任意代码。
