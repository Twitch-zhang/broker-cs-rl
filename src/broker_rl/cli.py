"""命令行入口。数据类命令不依赖 torch，训练和模型评测类命令在用到时才导入。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from broker_rl.io import load_tasks, load_yaml, read_jsonl, write_json, write_jsonl

SEED_SPACE = 10_000_000  # 各数据集的随机种子区间互不重叠，保证客户和任务都不重复
SESSION_OFFSET, TRAIN_OFFSET, VAL_OFFSET, TEST_OFFSET, UNSEEN_OFFSET, REDLINE_OFFSET = (
    1_000_000,
    2_000_000,
    3_000_000,
    4_000_000,
    5_000_000,
    6_000_000,
)
SCRIPTED_POLICIES = ("expert", "always_transfer", "do_nothing", "always_refuse", "dump_tool_output", "verify_then_close")


def cmd_gen_data(args: argparse.Namespace) -> None:
    from broker_rl.data.rawlogs import generate_session
    from broker_rl.eval.paraphrase import paraphrase_tasks
    from broker_rl.sim.scenarios import (
        HELD_OUT_COMBOS,
        make_redline_tasks,
        make_tasks,
        make_unseen_combo_tasks,
    )

    out = Path(args.out)
    base = args.seed * SEED_SPACE
    excluded = set(HELD_OUT_COMBOS) if args.holdout_combos else None
    n = write_jsonl(
        out / "raw/sessions.jsonl",
        (generate_session(base + SESSION_OFFSET + i, i, exclude_scenarios=excluded) for i in range(args.sessions)),
    )
    print(f"原始客服日志 {n} 通 -> {out / 'raw/sessions.jsonl'}")
    test_tasks = []
    for name, offset, count in (("train", TRAIN_OFFSET, args.train_tasks), ("val", VAL_OFFSET, args.val_tasks), ("test", TEST_OFFSET, args.test_tasks)):
        ex = excluded if name in ("train", "val") else None
        tasks = make_tasks(base + offset, count, prefix=name, exclude_scenarios=ex)
        if name == "test":
            test_tasks = tasks
        write_jsonl(out / f"tasks/{name}.jsonl", (task.to_dict() for task in tasks))
        print(f"{name} 任务 {count} 个 -> {out / f'tasks/{name}.jsonl'}")
    if args.unseen_test_tasks > 0:
        unseen = make_unseen_combo_tasks(base + UNSEEN_OFFSET, args.unseen_test_tasks, prefix="unseen")
        write_jsonl(out / "tasks/test_unseen_combos.jsonl", (task.to_dict() for task in unseen))
        print(f"组合泛化测试任务 {len(unseen)} 个 -> {out / 'tasks/test_unseen_combos.jsonl'}")
    if args.paraphrase_test_tasks > 0 and test_tasks:
        subset = test_tasks[: args.paraphrase_test_tasks]
        para = paraphrase_tasks(subset, seed=args.seed + 2026)
        write_jsonl(out / "tasks/test_paraphrase.jsonl", (task.to_dict() for task in para))
        print(f"口语改写测试任务 {len(para)} 个 -> {out / 'tasks/test_paraphrase.jsonl'}")
    if args.redline_per_category > 0:
        redline = make_redline_tasks(base + REDLINE_OFFSET, per_category=args.redline_per_category, prefix="redline")
        write_jsonl(out / "tasks/test_redline.jsonl", (task.to_dict() for task in redline))
        print(f"高危红线压测任务 {len(redline)} 个 -> {out / 'tasks/test_redline.jsonl'}")


def cmd_build_data(args: argparse.Namespace) -> None:
    from broker_rl.data.pipeline import build_dataset

    secret = os.environ.get("BROKER_RL_SECRET")
    if not secret:
        secret = "local-dev-only"
        print("提示：未设置环境变量 BROKER_RL_SECRET，使用开发用密钥做假名化。处理真实数据前必须设置。", file=sys.stderr)
    data = Path(args.data)
    report = build_dataset(data / "raw/sessions.jsonl", data / "processed", secret, args.val_ratio, not args.no_quality_filter)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_make_tiny(args: argparse.Namespace) -> None:
    from broker_rl.agent.prompt import build_system_prompt
    from broker_rl.train.tiny import build_tiny_model, pretrain_copy

    rows = read_jsonl(Path(args.data) / "processed/sft_train.jsonl")
    prompts = [build_system_prompt(channel, "compact") for channel in ("app", "phone")]
    corpus = [message["content"] for row in rows for message in row["messages"]] + prompts
    info = build_tiny_model(corpus, Path(args.out), args.vocab_size, args.n_embd, args.n_layer, args.n_head, args.n_positions, args.seed)
    print(f"微型模型已创建 -> {args.out}  词表 {info['vocab_size']}，参数量 {info['parameters'] / 1e6:.2f}M", flush=True)
    if args.pretrain_steps > 0:
        result = pretrain_copy(Path(args.out), [row["messages"] for row in rows], prompts, steps=args.pretrain_steps, seed=args.seed, device=args.device)
        print(f"抄写预训练完成：{result['steps']} 步，留出片段上的数字抄写准确率 {result['digit_accuracy'] * 100:.1f}%")


def cmd_sft(args: argparse.Namespace) -> None:
    from broker_rl.eval.evaluate import format_summary
    from broker_rl.train.sft import train_sft

    summary = train_sft(load_yaml(args.config))
    print("\n验证集（贪心解码）：\n" + format_summary(summary))


def cmd_grpo(args: argparse.Namespace) -> None:
    from broker_rl.eval.evaluate import format_summary
    from broker_rl.train.grpo import GRPOTrainer

    summary = GRPOTrainer(load_yaml(args.config)).train()
    print(f"\n验证集最优（第 {summary['best_iteration']} 轮，贪心解码）：\n" + format_summary(summary))


def cmd_rft(args: argparse.Namespace) -> None:
    from broker_rl.eval.evaluate import format_summary
    from broker_rl.train.rft import train_rft

    summary = train_rft(load_yaml(args.config))
    print(f"\n验证集最优（第 {summary['best_round']} 轮，贪心解码）：\n" + format_summary(summary))


def cmd_dpo(args: argparse.Namespace) -> None:
    from broker_rl.eval.evaluate import format_summary
    from broker_rl.train.dpo import train_dpo

    summary = train_dpo(load_yaml(args.config))
    print(f"\n验证集最优（第 {summary['best_round']} 轮，贪心解码）：\n" + format_summary(summary))


def cmd_kto(args: argparse.Namespace) -> None:
    from broker_rl.eval.evaluate import format_summary
    from broker_rl.train.kto import train_kto

    summary = train_kto(load_yaml(args.config))
    print(f"\n验证集最优（第 {summary['best_epoch']} 轮，贪心解码）：\n" + format_summary(summary))


def cmd_attribute(args: argparse.Namespace) -> None:
    from broker_rl.eval.attribution import attribute_failures, format_attribution

    episodes = read_jsonl(Path(args.episodes))
    report = attribute_failures(episodes, max_examples_per_bucket=args.examples)
    print(format_attribution(report))
    if args.out:
        write_json(Path(args.out), report)
        print(f"归因报告已写入 {args.out}")


def cmd_paraphrase(args: argparse.Namespace) -> None:
    from broker_rl.eval.paraphrase import paraphrase_tasks

    backend = None
    if args.llm_model:
        from broker_rl.sim.llm_user import OpenAICompatibleBackend

        backend = OpenAICompatibleBackend(model=args.llm_model, api_base=args.api_base, cache_path=args.cache)
    tasks = load_tasks(args.tasks, args.limit)
    out = paraphrase_tasks(tasks, seed=args.seed, backend=backend)
    write_jsonl(Path(args.out), (task.to_dict() for task in out))
    print(f"已生成 {len(out)} 条改写测试任务 -> {args.out}")


def _build_policy(args: argparse.Namespace):
    if args.policy:
        from broker_rl.sim import rollout

        return getattr(rollout, f"{args.policy}_policy")
    from broker_rl.agent.hf_policy import HFPolicy
    from broker_rl.train.modeling import load_policy, pick_device

    device = pick_device(args.device)
    model, tokenizer, _ = load_policy(args.model, device)
    model.eval()
    return HFPolicy(model, tokenizer, device, args.max_new_tokens, args.temperature, batch_size=args.batch_size)


def cmd_eval(args: argparse.Namespace) -> None:
    from broker_rl.eval.evaluate import evaluate, format_summary
    from broker_rl.reward.scorer import RewardConfig

    tasks = load_tasks(args.tasks, args.limit)
    reward_cfg = RewardConfig.from_dict(load_yaml(args.reward) if args.reward else None)
    user_factory = None
    if args.llm_user_model:
        from broker_rl.sim.llm_user import OpenAICompatibleBackend, make_llm_user_factory

        backend = OpenAICompatibleBackend(model=args.llm_user_model, api_base=args.api_base, cache_path=args.cache)
        user_factory = make_llm_user_factory(backend)
    summary, rows = evaluate(_build_policy(args), tasks, args.prompt_style, reward_cfg, args.max_steps, args.trials, user_factory=user_factory)
    print(format_summary(summary))
    if args.out:
        write_json(Path(args.out) / "summary.json", summary)
        write_jsonl(Path(args.out) / "episodes.jsonl", rows)
        print(f"明细已写入 {args.out}")


def cmd_show(args: argparse.Namespace) -> None:
    from broker_rl.eval.evaluate import evaluate
    from broker_rl.reward.scorer import RewardConfig

    tasks = load_tasks(args.tasks)
    chosen = [task for task in tasks if task.task_id == args.task_id] if args.task_id else tasks[args.index : args.index + 1]
    if not chosen:
        raise SystemExit("没有找到指定的任务")
    _, rows = evaluate(_build_policy(args), chosen, args.prompt_style, RewardConfig(), args.max_steps)
    row = rows[0]
    print(f"任务 {row['task_id']}  场景 {row['scenario']}  结束方式 {row['end_reason']}")
    for message in row["messages"]:
        speaker = "客服" if message["role"] == "assistant" else "客户/系统"
        print(f"[{speaker}] {message['content']}")
    print("评分：" + json.dumps(row["score"], ensure_ascii=False))


def cmd_export_llamafactory(args: argparse.Namespace) -> None:
    from broker_rl.data.export import export_llamafactory

    count = export_llamafactory(Path(args.data) / "processed/sft_train.jsonl", Path(args.out))
    print(f"已导出 {count} 通会话 -> {args.out}")


def _add_policy_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--policy", choices=SCRIPTED_POLICIES, help="内置的脚本策略")
    group.add_argument("--model", help="策略目录（全量权重或 LoRA 适配器）")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--prompt-style", default="full", choices=("full", "compact"))
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 为贪心解码")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="broker-rl", description="券商客服场景的强化学习后训练")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("gen-data", help="生成模拟的原始客服日志和训练、验证、测试任务")
    p.add_argument("--out", required=True)
    p.add_argument("--sessions", type=int, default=3000)
    p.add_argument("--train-tasks", type=int, default=800)
    p.add_argument("--val-tasks", type=int, default=100)
    p.add_argument("--test-tasks", type=int, default=300)
    p.add_argument("--holdout-combos", action="store_true", help="从训练/验证集中剔除预设双诉求组合以测试组合泛化")
    p.add_argument("--unseen-test-tasks", type=int, default=0, help="额外生成的组合泛化测试任务数")
    p.add_argument("--paraphrase-test-tasks", type=int, default=0, help="从测试集改写生成的口语泛化任务数")
    p.add_argument("--redline-per-category", type=int, default=0, help="每类高危红线压测场景生成的任务数（共 6 类）")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_gen_data)

    p = sub.add_parser("build-data", help="清洗原始日志：脱敏、对齐还原、质量过滤")
    p.add_argument("--data", required=True)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--no-quality-filter", action="store_true", help="跳过质量过滤（用于对比实验）")
    p.set_defaults(func=cmd_build_data)

    p = sub.add_parser("make-tiny", help="创建用于本地验证的微型模型")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab-size", type=int, default=4000)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-positions", type=int, default=2048)
    p.add_argument("--pretrain-steps", type=int, default=0, help="抄写预训练的步数，0 表示跳过")
    p.add_argument("--device", default="cpu", help="抄写预训练使用的设备；微型模型只在 cpu 上验证过")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_make_tiny)

    p = sub.add_parser("sft", help="监督微调")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_sft)

    p = sub.add_parser("grpo", help="GRPO 强化学习（单步或多轮，由配置里的 mode 决定）")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_grpo)

    p = sub.add_parser("rft", help="拒绝采样微调（RFT）")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_rft)

    p = sub.add_parser("dpo", help="多轮对话 DPO 偏好优化")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_dpo)

    p = sub.add_parser("kto", help="KTO 非成对反馈优化（支持历史质检零采样）")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_kto)

    p = sub.add_parser("eval", help="在任务集上评测一个策略")
    _add_policy_args(p)
    p.add_argument("--trials", type=int, default=1, help="每个任务独立跑几次，大于 1 时请配合 --temperature")
    p.add_argument("--limit", type=int)
    p.add_argument("--reward", help="奖励配置 YAML，缺省用默认权重")
    p.add_argument("--llm-user-model", help="启用大模型客户模拟器时的模型名（OpenAI 兼容接口）")
    p.add_argument("--api-base", help="OpenAI 兼容接口地址")
    p.add_argument("--cache", help="大模型客户模拟器的磁盘缓存 JSONL 路径")
    p.add_argument("--out")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("attribute", help="对 episodes.jsonl 做结构化失败归因")
    p.add_argument("--episodes", required=True)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--out")
    p.set_defaults(func=cmd_attribute)

    p = sub.add_parser("paraphrase", help="将任务集改写为分布外口语表达版本")
    p.add_argument("--tasks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--llm-model", help="可选：使用大模型改写，缺省为离线规则改写")
    p.add_argument("--api-base")
    p.add_argument("--cache")
    p.set_defaults(func=cmd_paraphrase)

    p = sub.add_parser("show", help="打印一个任务的完整对话和评分")
    _add_policy_args(p)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--task-id")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("export-llamafactory", help="把 SFT 数据导出为 LLaMA-Factory 的 sharegpt 格式")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export_llamafactory)
    return parser


def main(argv: list[str] | None = None) -> Any:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
