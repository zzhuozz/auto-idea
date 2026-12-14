"""Generate and refine research proposals, or optimize a shared generator prompt."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from openai import OpenAIError

from autoidea.discovery import short_draft, strategy_from_prompt
from autoidea.evidence import load_briefs, research_input, write_json
from autoidea.merit import scientific_status
from autoidea.models import Models
from autoidea.optimization import optimize
from autoidea.position import position_context, prepare_position
from autoidea.reading_plan import ReadingBudget
from autoidea.refinement import refine
from autoidea.research import MAX_DIMENSION_SCORE, ResearchWorkflow, as_messages
from autoidea.research_map import choose_map


ROOT = Path(__file__).resolve().parent
SEED = ROOT / "seed-prompt.md"
FRAMEWORK = ROOT / "framework" / "research-taste.md"


def read_prompt(path):
    prompt = path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"提示词为空：{path}")
    return prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="生成一个科研选题、最小实验和评审意见")
    generate.add_argument("brief", help="研究方向、已有材料、资源约束")
    generate.add_argument("--save", type=Path, help="把提案正文另存为新的 Markdown 文件")
    early = generate.add_mutually_exclusive_group()
    early.add_argument("--discover-only", action="store_true", help="只做选题、反驳和文献定位，保存短想法，不写完整提案")
    early.add_argument("--plan-only", action="store_true", help="仅调用模型规划初始问题和检索路线，保存 initial-state.md，不抓取文献")
    generate.add_argument("--discovery-rounds", type=int, choices=(1, 2, 3), default=2,
                          help="没有合格想法时最多探索几轮，默认 2，出现可行候选即停止探索")
    generate.add_argument("--mechanism-first", action=argparse.BooleanOptionalAction,
                          help="构思前提取共同假设，匿名排序前核查机制增量。默认采用研究地图的设置")
    generate.add_argument("--out", type=Path, default=Path("runs"), help="科研定位记录的父目录")
    edit = commands.add_parser("refine", help="用同题评审反馈直接迭代一份 Markdown 提案")
    edit.add_argument("idea", type=Path, help="现有提案正文，例如 idea.md")
    edit.add_argument("--brief", default="沿用初稿的研究对象、问题和资源约束。", help="本题研究目标及资源约束")
    edit.add_argument("--rounds", type=int, default=3, help="最多生成多少版修订稿，默认 3")
    edit.add_argument("--scoop-check", action="store_true", help="联网查新，每轮先判断方向是否值得继续，再返修或换题")
    edit.add_argument("--candidate", type=Path, action="append", default=[],
                      help="同一项目下的备选方向 Markdown，按传入顺序候选，可重复，自动启用查新")
    edit.add_argument("--out", type=Path, default=Path("runs"), help="返修记录的父目录")
    for sub in (generate, edit):
        sub.add_argument("--research-map", default="auto", metavar="PATH|auto|none",
                         help="使用本地跨领域阅读资料。默认按指定种子组精确匹配，none 关闭本地补充资料")
        sub.add_argument("--seed-work", action="append", default=[], help="引文图种子，可重复传 DOI、OpenAlex ID、arXiv:编号或完整题名")
        sub.add_argument("--reference-work", action="append", default=[],
                         help="指定必须核对的补充参考，计入额外阅读预算，但不作为引文扩展种子")
        sub.add_argument("--paper", action="append", type=Path, default=[], help="种子论文文本或 Markdown 笔记，可多次传入")
        sub.add_argument("--reading-budget", type=int, default=12,
                         help="每次科研定位额外核对的论文数上限，默认 12；种子另计，失败尝试计入")
        sub.add_argument("--screening-budget", type=int, default=0,
                         help="摘要初筛的显式成本上限；默认 0 表示逐批筛选全部去重候选，不预截 200 篇")
        sub.add_argument("--gap-search-budget", type=int, default=4,
                         help="每次科研定位在初次检索后按证据缺口追加检索式的上限，默认 4")
    train = commands.add_parser("optimize", help="用训练任务反思，再按验证任务选提示词")
    train.add_argument("--data", type=Path, default=ROOT / "briefs.json")
    train.add_argument("--budget", type=int, default=16, help="GEPA 的样本评估次数预算")
    train.add_argument("--out", type=Path, default=Path("runs"), help="各轮记录的父目录")
    for sub in (generate, train):
        sub.add_argument("--prompt", type=Path, default=SEED)
    for sub in (generate, edit, train):
        sub.add_argument("--profile", choices=["gemini-codex", "newapi"],
                         help="Gemini 生成，GPT-6.3 Astra 经当前 ChatGPT/Codex 登录评审与反思；newapi 为兼容别名")
    args = parser.parse_args()
    try:
        reading_budget = (ReadingBudget(args.reading_budget, args.screening_budget, args.gap_search_budget)
                          if args.command in ("generate", "refine") else None)
        framework = read_prompt(FRAMEWORK)
        if args.command in ("refine", "generate"):
            library = choose_map(args.research_map, args.seed_work)
            if library:
                print(f"已载入{library['name']}补充资料，共 {len(library['papers'])} 篇，"
                      f"覆盖 {len(library['fronts'])} 个视角。")
        if args.command == "refine":
            draft = args.idea.read_text(encoding="utf-8")
            if not draft.strip():
                raise ValueError(f"提案为空：{args.idea}")
            brief = research_input(args.brief, args.paper)
            candidates = []
            for path in args.candidate:
                alternate = path.read_text(encoding="utf-8")
                if not alternate.strip():
                    raise ValueError(f"备选提案为空：{path}")
                candidates.append((str(path), alternate))
            workflow = ResearchWorkflow(Models(args.profile), framework, strategy=strategy_from_prompt(read_prompt(SEED)),
                                        research_map=library)
            refine(args.out, args.rounds, draft, brief, workflow,
                   scoop_check=args.scoop_check, candidates=candidates, seeds=args.seed_work,
                   reading_budget=reading_budget, references=args.reference_work)
        elif args.command == "optimize":
            prompt = read_prompt(args.prompt)
            training, validation = load_briefs(args.data)
            if args.budget <= len(validation):
                raise ValueError("预算需大于验证集任务数，以便 GEPA 在评估初始提示词后启动反思")
            workflow = ResearchWorkflow(Models(args.profile), framework)
            optimize(args.out, args.budget, training, validation, prompt, workflow)
        else:
            if (args.discover_only or args.plan_only) and args.save:
                raise ValueError("--discover-only 和 --plan-only 均不支持 --save")
            prompt = read_prompt(args.prompt)
            if args.save and args.save.exists():
                raise ValueError(f"保存初稿需要一个新路径：{args.save}")
            brief = research_input(args.brief, args.paper)
            workflow = ResearchWorkflow(Models(args.profile), framework, strategy=strategy_from_prompt(prompt),
                                        research_map=library, mechanism_first=args.mechanism_first)
            args.out.mkdir(parents=True, exist_ok=True)
            run = Path(mkdtemp(prefix="generate-", dir=args.out))
            print(f"本次选题记录保存到 {run}", flush=True)
            position = prepare_position(run, workflow, brief, seeds=args.seed_work, reading_budget=reading_budget,
                                        references=args.reference_work, discovery_rounds=args.discovery_rounds,
                                        plan_only=args.plan_only)
            print(f"本次科研定位记录：{run / 'research-position.json'}", flush=True)
            report = {"status": "insufficient_evidence", "position_file": "research-position.json",
                      "max_dimension_score": MAX_DIMENSION_SCORE,
                      "writer": workflow.models.generator, "reviewer": workflow.models.reviewer}
            if (run / "initial-state.md").exists():
                report["initial_state_file"] = "initial-state.json"
                print(f"初始问题和检索路线见 {run / 'initial-state.md'}")
            if position["status"] == "planned":
                write_json(run / "result.json", {**report, "status": "planned"})
                return
            if (run / "discovery.json").exists():
                report["discovery_file"] = "discovery.json"
                print(f"候选来源、反例和取舍见 {run / 'discovery.md'}")
            if position["status"] != "located":
                if position["status"] in ("no_viable_idea", "interrupted"):
                    report["status"] = position["status"]
                write_json(run / "result.json", {**report, "gaps": position["gaps"]})
                if report["status"] == "interrupted":
                    raise ValueError(f"流程中断，见 {run / 'result.json'}")
                print("本次没有值得展开的候选。" if report["status"] == "no_viable_idea" else
                      "科研位置待补证，已记录缺口，本次未进入提案生成与评审。")
                return
            hypothesis = short_draft(position["selected_idea"], position["cards"])
            (run / "hypothesis.md").write_text(hypothesis, encoding="utf-8")
            report["hypothesis_file"] = "hypothesis.md"
            if args.discover_only:
                write_json(run / "result.json", {**report, "status": "shortlisted"})
                print(hypothesis)
                return
            print("科研位置已核对，开始生成提案。", flush=True)
            context = {"research_task": brief, "research_position": position_context(position)}
            idea = workflow.generate(as_messages(prompt, json.dumps(context, ensure_ascii=False)))
            draft_path = run / "draft.md"
            draft_path.write_text(idea + "\n", encoding="utf-8")
            write_json(run / "result.json", {**report, "status": "review_pending", "draft_file": "draft.md"})
            review = workflow.evaluate({"input": context}, idea)
            status = "reviewed"
            if scientific_status(review) == "reject":
                status = "rejected"
            elif review.evidence_issue or scientific_status(review) == "pending":
                status = "insufficient_evidence"
            elif review.scope_issue:
                status = "awaiting_revision"
            if status == "reviewed":
                draft_path = draft_path.rename(run / "idea.md")
            write_json(run / "result.json", {**report, "status": status, "draft_file": draft_path.name,
                                             "review": review._asdict()})
            if status == "reviewed":
                if args.save:
                    with args.save.open("x", encoding="utf-8") as file:
                        file.write(idea + "\n")
                print(idea)
            else:
                print(f"未正式入选（{status}），工作稿保存在 {draft_path}。")
            print(f"\n## 评审\n\n综合分 {review.score:.3f} / 1\n\n{review.feedback}")
    except (OpenAIError, ValueError, OSError) as error:
        parser.exit(1, f"auto-idea：{error}\n")


if __name__ == "__main__":
    main()
