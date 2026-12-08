"""多轮对话 DPO（Direct Preference Optimization，支持离线偏好对与迭代式在线构造）。

多轮客服场景下的核心实现要点：
1. 只对客服回复 token（含工具调用与结束符）求和计算对数概率，客户发言和工具结果
   仅作为条件上下文，不计入偏好打分；
2. LoRA 训练时直接关闭当前适配器得到参考策略，零额外显存；
3. 支持可选的 NLL 正则项（sft_alpha > 0，RPO 风格），防止 chosen 对数概率整体坍塌；
4. 支持两种数据来源：
   - 离线 pairs_path（每行含 channel / chosen_messages / rejected_messages）；
   - 迭代在线构造：在环境里对每个任务采样 G 局，按奖励差 >= min_margin 自动配对。
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from broker_rl.agent.hf_policy import HFPolicy
from broker_rl.eval.evaluate import evaluate
from broker_rl.io import MetricLogger, load_tasks, read_jsonl, write_json, write_jsonl
from broker_rl.reward.scorer import RewardConfig, score_episode
from broker_rl.sim.rollout import run_episodes
from broker_rl.train.modeling import (
    assistant_positions_from_messages,
    context_limit,
    end_token_id,
    is_lora,
    load_policy,
    pick_device,
    save_policy,
    sequence_token_logprobs,
)
from broker_rl.train.sft import with_system


@dataclass
class EncodedPair:
    chosen_seq: list[int]
    chosen_pos: list[int]
    rejected_seq: list[int]
    rejected_pos: list[int]
    ref_chosen_sum: float = 0.0
    ref_rejected_sum: float = 0.0


def dpo_loss(
    pi_chosen: Tensor,
    pi_rejected: Tensor,
    ref_chosen: Tensor,
    ref_rejected: Tensor,
    beta: float = 0.1,
    sft_alpha: float = 0.0,
    chosen_token_counts: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """计算 DPO 损失（可选 RPO 风格 chosen NLL 正则）。"""
    chosen_rewards = beta * (pi_chosen - ref_chosen)
    rejected_rewards = beta * (pi_rejected - ref_rejected)
    margin = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margin).mean()
    if sft_alpha > 0.0:
        denom = chosen_token_counts.clamp_min(1.0) if chosen_token_counts is not None else torch.ones_like(pi_chosen)
        nll = -(pi_chosen / denom).mean()
        loss = loss + sft_alpha * nll
    stats = {
        "margin": float(margin.mean().detach()),
        "pref_acc": float((margin > 0).float().mean().detach()),
        "chosen_reward": float(chosen_rewards.mean().detach()),
        "rejected_reward": float(rejected_rewards.mean().detach()),
    }
    return loss, stats


def build_pairs_from_rollouts(
    envs,
    reward_cfg: RewardConfig,
    min_margin: float = 0.2,
    max_pairs_per_task: int = 2,
    require_chosen_success: bool = False,
) -> list[dict[str, Any]]:
    """把同一任务的多次采样按奖励高低配成 (chosen, rejected) 偏好对。"""
    grouped: dict[str, list[tuple[float, bool, str, list[dict[str, str]]]]] = {}
    for env in envs:
        assert env.task.expected is not None
        traj = env.trajectory()
        score = score_episode(traj, env.task.expected, reward_cfg)
        grouped.setdefault(env.task.task_id, []).append((score.reward, score.success, env.task.channel, traj.messages[1:]))

    pairs: list[dict[str, Any]] = []
    for task_id, items in grouped.items():
        items.sort(key=lambda x: x[0], reverse=True)
        made = 0
        for hi_r, hi_ok, channel, hi_msgs in items:
            if require_chosen_success and not hi_ok:
                continue
            for lo_r, _lo_ok, _, lo_msgs in reversed(items):
                if hi_r - lo_r < min_margin:
                    break
                if hi_msgs == lo_msgs:
                    continue
                pairs.append(
                    {
                        "task_id": task_id,
                        "channel": channel,
                        "chosen_reward": hi_r,
                        "rejected_reward": lo_r,
                        "chosen_messages": hi_msgs,
                        "rejected_messages": lo_msgs,
                    }
                )
                made += 1
                if made >= max_pairs_per_task:
                    break
            if made >= max_pairs_per_task:
                break
    return pairs


def _sum_logp(model, seqs: list[list[int]], poss: list[list[int]], device: torch.device, pad_id: int, length_norm: bool) -> tuple[Tensor, Tensor]:
    token_logp, mask, _ = sequence_token_logprobs(model, seqs, poss, device, pad_id, return_log_dist=False)
    counts = mask.sum(dim=1).clamp_min(1.0)
    summed = (token_logp * mask).sum(dim=1)
    return (summed / counts if length_norm else summed), counts


def train_dpo(cfg: dict[str, Any]) -> dict[str, Any]:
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
    uses_lora = is_lora(model)
    ref_model = None
    if not uses_lora:
        ref_model = copy.deepcopy(model).eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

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

    beta = float(cfg.get("beta", 0.1))
    sft_alpha = float(cfg.get("sft_alpha", 0.0))
    length_norm = bool(cfg.get("length_normalize", False))
    batch_size = int(cfg.get("batch_size", 4))
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    rounds = int(cfg.get("rounds", 1))
    epochs_per_round = int(cfg.get("epochs_per_round", 1))
    pairs_path = cfg.get("pairs_path")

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

    def _ref_sum(seqs: list[list[int]], poss: list[list[int]]) -> Tensor:
        with torch.no_grad():
            if uses_lora:
                with model.disable_adapter():
                    vals, _ = _sum_logp(model, seqs, poss, device, pad_id, length_norm)
                    return vals
            vals, _ = _sum_logp(ref_model, seqs, poss, device, pad_id, length_norm)
            return vals

    for rnd in range(1, rounds + 1):
        if pairs_path:
            raw_pairs = read_jsonl(Path(pairs_path))
        else:
            rollouts_per_task = int(cfg.get("rollouts_per_task", 4))
            expanded = [task for task in train_tasks for _ in range(rollouts_per_task)]
            envs = run_episodes(expanded, sampler, prompt_style=style, max_steps=max_steps)
            raw_pairs = build_pairs_from_rollouts(
                envs,
                reward_cfg,
                min_margin=float(cfg.get("min_margin", 0.2)),
                max_pairs_per_task=int(cfg.get("max_pairs_per_task", 2)),
                require_chosen_success=bool(cfg.get("require_chosen_success", False)),
            )
            write_jsonl(out_dir / f"pairs_round{rnd}.jsonl", raw_pairs)

        encoded: list[EncodedPair] = []
        for row in raw_pairs:
            c_msgs = with_system({"channel": row["channel"], "messages": row["chosen_messages"]}, style)
            r_msgs = with_system({"channel": row["channel"], "messages": row["rejected_messages"]}, style)
            c_seq, c_pos = assistant_positions_from_messages(tokenizer, c_msgs, end_id)
            r_seq, r_pos = assistant_positions_from_messages(tokenizer, r_msgs, end_id)
            if not c_pos or not r_pos or len(c_seq) > max_length or len(r_seq) > max_length:
                continue
            encoded.append(EncodedPair(c_seq, c_pos, r_seq, r_pos))

        # 预先计算参考策略对数概率，避免每个 epoch 重复跑 ref_model
        model.eval()
        for offset in range(0, len(encoded), batch_size):
            chunk = encoded[offset : offset + batch_size]
            rc = _ref_sum([p.chosen_seq for p in chunk], [p.chosen_pos for p in chunk]).cpu().tolist()
            rr = _ref_sum([p.rejected_seq for p in chunk], [p.rejected_pos for p in chunk]).cpu().tolist()
            for item, cv, rv in zip(chunk, rc, rr, strict=True):
                item.ref_chosen_sum = cv
                item.ref_rejected_sum = rv

        totals = {"loss": 0.0, "margin": 0.0, "pref_acc": 0.0}
        steps_seen = 0
        if encoded:
            model.train()
            for _ in range(epochs_per_round):
                rng.shuffle(encoded)
                batches = [encoded[i : i + batch_size] for i in range(0, len(encoded), batch_size)]
                optimizer.zero_grad(set_to_none=True)
                for b_idx, chunk in enumerate(batches):
                    pi_c, c_counts = _sum_logp(model, [p.chosen_seq for p in chunk], [p.chosen_pos for p in chunk], device, pad_id, length_norm)
                    pi_r, _ = _sum_logp(model, [p.rejected_seq for p in chunk], [p.rejected_pos for p in chunk], device, pad_id, length_norm)
                    ref_c = torch.tensor([p.ref_chosen_sum for p in chunk], dtype=torch.float32, device=device)
                    ref_r = torch.tensor([p.ref_rejected_sum for p in chunk], dtype=torch.float32, device=device)
                    loss, st = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=beta, sft_alpha=sft_alpha, chosen_token_counts=c_counts)
                    is_last = b_idx == len(batches) - 1
                    mod = (b_idx + 1) % grad_accum
                    denom = grad_accum if not is_last or mod == 0 else mod
                    (loss / denom).backward()
                    totals["loss"] += loss.item()
                    totals["margin"] += st["margin"]
                    totals["pref_acc"] += st["pref_acc"]
                    steps_seen += 1
                    if mod == 0 or is_last:
                        torch.nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0))
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

        summary, _ = evaluate(greedy, eval_tasks, style, reward_cfg, max_steps=max_steps)
        improved = (summary["success_rate"], summary["avg_reward"]) > (best["success_rate"], best["avg_reward"])
        logger.log(
            {
                "phase": "dpo",
                "round": rnd,
                "pairs": len(encoded),
                "loss": round(totals["loss"] / max(steps_seen, 1), 5),
                "margin": round(totals["margin"] / max(steps_seen, 1), 5),
                "pref_acc": round(totals["pref_acc"] / max(steps_seen, 1), 4),
                "val_success": summary["success_rate"],
                "val_reward": summary["avg_reward"],
                "saved": improved,
            }
        )
        if improved:
            best, best_round = summary, rnd
            save_policy(model, tokenizer, str(out_dir), parent_meta)

    best["best_round"] = best_round
    write_json(out_dir / "val_summary.json", best)
    return best
