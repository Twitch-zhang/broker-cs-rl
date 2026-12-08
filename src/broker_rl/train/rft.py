"""RFT（Rejection Sampling Fine-Tuning，拒绝采样微调）。

准在线基线：用当前策略在环境里为每个任务采样 G 局完整对话，只保留通过
规则验证的成功轨迹（每个任务最多保留 k 条，避免简单任务淹没困难任务），
再在筛选出的成功轨迹上做监督微调。支持多轮迭代。
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import torch

from broker_rl.agent.hf_policy import HFPolicy
from broker_rl.eval.evaluate import evaluate
from broker_rl.io import MetricLogger, load_tasks, read_jsonl, write_json, write_jsonl
from broker_rl.reward.scorer import RewardConfig, score_episode
from broker_rl.sim.rollout import run_episodes
from broker_rl.train.modeling import (
    build_sft_example,
    context_limit,
    end_token_id,
    load_policy,
    pick_device,
    save_policy,
)
from broker_rl.train.sft import collate, length_bucketed_batches, with_system


def select_accepted_trajectories(
    envs,
    reward_cfg: RewardConfig,
    max_per_task: int = 2,
    min_reward: float = 0.8,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """按任务分组筛选成功轨迹，每个任务最多保留得分最高的 max_per_task 条。"""
    by_task: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    total_episodes = len(envs)
    total_success = 0
    for env in envs:
        assert env.task.expected is not None
        traj = env.trajectory()
        score = score_episode(traj, env.task.expected, reward_cfg)
        if score.success:
            total_success += 1
        if score.success and score.reward >= min_reward:
            row = {
                "id": f"rft-{env.task.task_id}",
                "channel": env.task.channel,
                "scenario": env.task.scenario,
                "reward": score.reward,
                "messages": traj.messages[1:],  # 去掉 system，与 sft_train 格式统一
            }
            by_task.setdefault(env.task.task_id, []).append((score.reward, row))

    accepted: list[dict[str, Any]] = []
    for candidates in by_task.values():
        candidates.sort(key=lambda item: item[0], reverse=True)
        accepted.extend(row for _, row in candidates[:max_per_task])

    stats = {
        "sampled_episodes": float(total_episodes),
        "raw_success_rate": total_success / max(total_episodes, 1),
        "solved_tasks": float(len(by_task)),
        "accepted": float(len(accepted)),
    }
    return accepted, stats


def train_rft(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = pick_device(cfg.get("device", "auto"))
    out_dir = Path(cfg["output_dir"])
    logger = MetricLogger(out_dir / "train_log.jsonl")

    model, tokenizer, parent_meta = load_policy(
        cfg["model"],
        device,
        lora=cfg.get("lora"),
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        attn_implementation=cfg.get("attn_implementation"),
    )
    style = cfg["prompt_style"]
    data_dir = Path(cfg["data_dir"])
    train_tasks = load_tasks(data_dir / "tasks/train.jsonl", cfg.get("max_train_tasks"))
    eval_tasks = load_tasks(data_dir / "tasks/val.jsonl", cfg.get("eval_tasks", 100))
    reward_cfg = RewardConfig.from_dict(cfg.get("reward"))
    max_length = min(cfg.get("max_length", 4096), context_limit(model))
    max_new_tokens = cfg.get("max_new_tokens", 160)
    max_steps = cfg.get("max_steps", 20)
    end_id = end_token_id(tokenizer)
    pad_id = tokenizer.pad_token_id

    sft_mix_rows: list[dict[str, Any]] = []
    sft_mix_ratio = float(cfg.get("sft_mix_ratio", 0.0))
    if sft_mix_ratio > 0:
        sft_mix_rows = read_jsonl(data_dir / "processed/sft_train.jsonl")

    sampler = HFPolicy(
        model,
        tokenizer,
        device,
        max_new_tokens=max_new_tokens,
        temperature=cfg.get("temperature", 1.0),
        top_p=cfg.get("top_p", 1.0),
        batch_size=cfg.get("gen_batch_size", 32),
    )
    greedy = HFPolicy(model, tokenizer, device, max_new_tokens=max_new_tokens, batch_size=cfg.get("eval_batch_size", 32))

    best = evaluate(greedy, eval_tasks, style, reward_cfg, max_steps=max_steps)[0]
    best_round = 0
    logger.log({"phase": "eval", "round": 0, "val_success": best["success_rate"], "val_reward": best["avg_reward"]})
    save_policy(model, tokenizer, str(out_dir), parent_meta)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    batch_size = cfg.get("batch_size", 4)
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    rounds = int(cfg.get("rounds", 1))
    rollouts_per_task = int(cfg.get("rollouts_per_task", 4))
    max_per_task = int(cfg.get("max_per_task", 2))
    epochs_per_round = int(cfg.get("epochs_per_round", 1))

    for rnd in range(1, rounds + 1):
        expanded = [task for task in train_tasks for _ in range(rollouts_per_task)]
        envs = run_episodes(expanded, sampler, prompt_style=style, max_steps=max_steps)
        accepted, sample_stats = select_accepted_trajectories(envs, reward_cfg, max_per_task=max_per_task, min_reward=cfg.get("min_reward", 0.8))
        write_jsonl(out_dir / f"accepted_round{rnd}.jsonl", accepted)

        train_rows = list(accepted)
        if sft_mix_ratio > 0 and sft_mix_rows and accepted:
            n_mix = min(len(sft_mix_rows), max(1, int(len(accepted) * sft_mix_ratio)))
            train_rows.extend(rng.sample(sft_mix_rows, n_mix))

        examples: list[tuple[list[int], list[int]]] = []
        for row in train_rows:
            ids, labels = build_sft_example(tokenizer, with_system(row, style), end_id)
            if len(ids) <= max_length:
                examples.append((ids, labels))

        avg_loss = 0.0
        if examples:
            model.train()
            lengths = [len(ids) for ids, _ in examples]
            total_loss, steps_seen = 0.0, 0
            for _ in range(epochs_per_round):
                batches = length_bucketed_batches(lengths, batch_size, rng)
                optimizer.zero_grad(set_to_none=True)
                for b_idx, b_indices in enumerate(batches):
                    batch = collate([examples[i] for i in b_indices], pad_id, device)
                    loss = model(**batch).loss
                    is_last = b_idx == len(batches) - 1
                    mod = (b_idx + 1) % grad_accum
                    denom = grad_accum if not is_last or mod == 0 else mod
                    (loss / denom).backward()
                    total_loss += loss.item()
                    steps_seen += 1
                    if mod == 0 or is_last:
                        torch.nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0))
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
            avg_loss = total_loss / max(steps_seen, 1)

        summary, _ = evaluate(greedy, eval_tasks, style, reward_cfg, max_steps=max_steps)
        improved = (summary["success_rate"], summary["avg_reward"]) > (best["success_rate"], best["avg_reward"])
        logger.log(
            {
                "phase": "rft",
                "round": rnd,
                **sample_stats,
                "train_examples": len(examples),
                "loss": round(avg_loss, 5),
                "val_success": summary["success_rate"],
                "val_reward": summary["avg_reward"],
                "saved": improved,
            }
        )
        if improved:
            best, best_round = summary, rnd
            save_policy(model, tokenizer, str(out_dir), parent_meta)

    best["best_round"] = best_round
    best["total_rounds"] = rounds
    write_json(out_dir / "val_summary.json", best)
    # 避免未使用的 math 告警
    _ = math.isfinite(best["avg_reward"])
    return best
