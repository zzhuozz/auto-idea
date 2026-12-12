"""Generate and refine research proposals, or optimize a shared generator prompt."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from openai import OpenAIError

from autoidea.evidence import load_briefs, research_input
from autoidea.models import Models
from autoidea.optimization import optimize
from autoidea.position import prepare_position, write_json
from autoidea.refinement import refine
from autoidea.research import MAX_DIMENSION_SCORE, ResearchWorkflow, as_messages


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
        sub.add_argument("--seed-work", action="append", default=[], help="引文图种子，可重复传 DOI、OpenAlex ID、arXiv:编号或完整题名")
        sub.add_argument("--paper", action="append", type=Path, default=[], help="种子论文文本或 Markdown 笔记，可多次传入")
    train = commands.add_parser("optimize", help="用训练任务反思，再按验证任务选提示词")
    train.add_argument("--data", type=Path, default=ROOT / "briefs.json")
    train.add_argument("--budget", type=int, default=16, help="GEPA 的样本评估次数预算")
    train.add_argument("--out", type=Path, default=Path("runs"), help="各轮记录的父目录")
    for sub in (generate, train):
        sub.add_argument("--prompt", type=Path, default=SEED)
    for sub in (generate, edit, train):
        sub.add_argument("--profile", choices=["newapi"], help="Gemini 生成，Opus 评审与反思，分别读取各自的网关密钥")
    args = parser.parse_args()
    try:
        framework = read_prompt(FRAMEWORK)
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
            refine(args.out, args.rounds, draft, brief, ResearchWorkflow(Models(args.profile), framework),
                   scoop_check=args.scoop_check, candidates=candidates, seeds=args.seed_work)
        elif args.command == "optimize":
            prompt = read_prompt(args.prompt)
            training, validation = load_briefs(args.data)
            if args.budget <= len(validation):
                raise ValueError("预算需大于验证集任务数，以便 GEPA 在评估初始提示词后启动反思")
            workflow = ResearchWorkflow(Models(args.profile), framework)
            optimize(args.out, args.budget, training, validation, prompt, workflow)
        else:
            prompt = read_prompt(args.prompt)
            if args.save and args.save.exists():
                raise ValueError(f"保存初稿需要一个新路径：{args.save}")
            brief = research_input(args.brief, args.paper)
            workflow = ResearchWorkflow(Models(args.profile), framework)
            args.out.mkdir(parents=True, exist_ok=True)
            run = Path(mkdtemp(prefix="generate-", dir=args.out))
            position = prepare_position(run, workflow, brief, seeds=args.seed_work)
            print(f"本次科研定位记录：{run / 'research-position.json'}", flush=True)
            report = {"status": "insufficient_evidence", "position_file": "research-position.json",
                      "max_dimension_score": MAX_DIMENSION_SCORE,
                      "writer": workflow.models.generator, "reviewer": workflow.models.reviewer}
            if position["status"] != "located":
                write_json(run / "result.json", {**report, "gaps": position["gaps"]})
                print("科研位置待补证，已记录缺口，本次未进入提案生成与评审。")
                return
            print("科研位置已核对，开始生成提案。", flush=True)
            context = {"research_task": brief, "research_position": position}
            idea = workflow.generate(as_messages(prompt, json.dumps(context, ensure_ascii=False)))
            (run / "idea.md").write_text(idea + "\n", encoding="utf-8")
            if args.save:
                with args.save.open("x", encoding="utf-8") as file:
                    file.write(idea + "\n")
            print(idea, flush=True)
            write_json(run / "result.json", {**report, "status": "review_pending"})
            review = workflow.evaluate({"input": context}, idea)
            status = "reviewed"
            if review.evidence_issue:
                status = "insufficient_evidence"
            elif review.scope_issue or review.objective_scores["contribution"] == 0:
                status = "awaiting_revision"
            write_json(run / "result.json", {**report, "status": status, "review": review._asdict()})
            print(f"\n## 评审\n\n综合分 {review.score:.3f} / 1\n\n{review.feedback}")
    except (OpenAIError, ValueError, OSError) as error:
        parser.exit(1, f"auto-idea：{error}\n")


if __name__ == "__main__":
    main()
