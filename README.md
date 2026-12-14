# auto-idea

**建设中**

auto-idea 是一个辅助科研选题和实验设计的命令行工具。它从论文和研究材料出发，探索候选问题，核对最接近的已有工作，并根据独立评审反馈迭代提案。项目使用 GEPA 优化可复用的生成提示词。

## 快速开始

```sh
uv run python auto_idea.py --help
```

- `generate` 从研究问题和资料生成提案。使用 `--plan-only` 可先检查问题和检索路线，使用 `--discover-only` 可停在短想法筛选阶段。
- `refine` 评审并返修已有提案。使用 `--scoop-check` 可按创新主张查新。
- `optimize` 用训练集和验证集评估生成提示词。使用 `--data` 指定自己的任务集。

## 阅读与评审

`--seed-work` 指定种子论文，`--reference-work` 指定必须核对的补充参考。`--reading-budget`、`--screening-budget` 和 `--gap-search-budget` 控制阅读与检索的投入。`--research-map` 可加载本地阅读资料，`--mechanism-first` 可启用构思前的机制分析。

生成与返修会记录证据缺口、候选取舍和模型用量。评审通过后保存入选提案，待补证的工作稿可继续返修。

## 模型配置

默认模式读取 `OPENAI_API_KEY` 和 `AUTO_IDEA_MODEL`。可通过 `OPENAI_BASE_URL` 指定兼容服务，通过 `AUTO_IDEA_JUDGE_MODEL` 和 `AUTO_IDEA_REFLECTION_MODEL` 分别指定评审与反思模型。

`--profile gemini-codex` 使用 Gemini 生成，经本机 Codex CLI 完成评审与反思。该模式读取 `NEWAPI_BASE_URL` 和 `NEWAPI_KEY`，并需要已登录的 Codex CLI。`--profile newapi` 是兼容别名。

[科研工作流](docs/research-workflow.md)
