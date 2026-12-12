# auto-idea

**建设中**

auto-idea 是一个辅助科研选题和实验设计的命令行工具。它从论文和研究材料出发，生成可检验的研究提案，查找最接近的已有工作，并根据评审反馈迭代。项目使用 GEPA 优化可复用的生成提示词。

## 快速开始

```sh
uv run python auto_idea.py --help
```

- `generate` 从研究问题和资料生成提案。
- `refine` 评审并返修已有提案。加上 `--scoop-check` 可按创新主张查新。
- `optimize` 用训练集和验证集评估生成提示词。用 `--data` 指定自己的任务集。

默认模式读取 `OPENAI_API_KEY` 和 `AUTO_IDEA_MODEL`。使用 `--profile newapi` 时，设置 `NEWAPI_BASE_URL`、`NEWAPI_KEY` 和 `OPUS_KEY`。

[科研工作流](docs/research-workflow.md)
