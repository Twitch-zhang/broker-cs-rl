"""KTO（Kahneman-Tversky Optimization，基于非成对好坏标签的离线对齐）。

业务价值：券商客服系统天然积累了大量单条质检通过 / 质检不通过的历史会话
（build-data 直接导出的 processed/kto_qa_train.jsonl），无需成对构造、也无需昂贵
的在线环境采样即可直接利用负样本压低合规违规率与错误转人工率。

精细回合监督：对质检不通过的会话，仅对 target_indices 指定的犯错回合（如违规话术
或不当转人工）施加负样本梯度，不误伤同一通会话中前面合规的核验与查询回合。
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
from broker_rl.io import MetricLogger, load_tasks, read_jsonl, write_json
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
class EncodedKTOSample:
    sequence: list[int]
    positions: list[int]
    desirable: bool
    ref_logp_sum: float = 0.0


def kto_loss(
    pi_logp: Tensor,
    ref_logp: Tensor,
    desirable: Tensor,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> tuple[Tensor, dict[str, float]]:
    """计算 KTO 损失（Ethayarajh et al., 2024）。

    - pi_logp / ref_logp: [B] 每条样本目标回合的对数概率之和
    - desirable: [B] 布尔张量，True 为正样本，False 为负样本
    """
    log_ratio = pi_logp - ref_logp
    kl_ref = log_ratio.detach().mean().clamp_min(0.0)
    des_mask = desirable.bool()
    undes_mask = ~des_mask

    per_sample = torch.zeros_like(log_ratio)
    if des_mask.any():
        per_sample[des_mask] = desirable_weight * (1.0 - F.sigmoid(beta * (log_ratio[des_mask] - kl_ref)))
    if undes_mask.any():
        per_sample[undes_mask] = undesirable_weight * (1.0 - F.sigmoid(beta * (kl_ref - log_ratio[undes_mask])))

    loss = per_sample.mean()
    stats = {
        "kl_ref": float(kl_ref),
        "des_reward": float((beta * log_ratio[des_mask]).mean().detach()) if des_mask.any() else 0.0,
        "undes_reward": float((beta * log_ratio[undes_mask]).mean().detach()) if undes_mask.any() else 0.0,
    }
    return loss, stats


def _sum_logp(model, seqs: list[list[int]], poss: list[list[int]], device: torch.device, pad_id: int, length_norm: bool) -> Tensor:
    token_logp, mask, _ = sequence_token_logprobs(model, seqs, poss, device, pad_id, return_log_dist=False)
    summed = (token_logp * mask).sum(dim=1)
    if length_norm:
        return summed / mask.sum(dim=1).clamp_min(1.0)
    return summed


def train_kto(cfg: dict[str, Any]) -> dict[str, Any]:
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
    eval_tasks = load_tasks(data_dir / "tasks/val.jsonl", cfg.get("eval_tasks", 100))
    reward_cfg = RewardConfig.from_dict(cfg.get("reward"))
    max_length = min(cfg.get("max_length", 4096), context_limit(model))
    max_new_tokens = cfg.get("max_new_tokens", 160)
    max_steps = cfg.get("max_steps", 20)
    end_id = end_token_id(tokenizer)
    pad_id = tokenizer.pad_token_id
    source = cfg.get("source", "qa")  # "qa"（历史质检零采样）或 "online"（在线采样）

    beta = float(cfg.get("beta", 0.1))
    length_norm = bool(cfg.get("length_normalize", False))
    batch_size = int(cfg.get("batch_size", 4))
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    epochs = int(cfg.get("epochs", 2))

    greedy = HFPolicy(model, tokenizer, device, max_new_tokens=max_new_tokens, batch_size=cfg.get("eval_batch_size", 32))
    best = evaluate(greedy, eval_tasks, style, reward_cfg, max_steps=max_steps)[0]
    best_epoch = 0
    logger.log({"phase": "eval", "epoch": 0, "val_success": best["success_rate"], "val_reward": best["avg_reward"]})
    save_policy(model, tokenizer, str(out_dir), parent_meta)

    raw_rows: list[dict[str, Any]]
    if source == "qa":
        raw_rows = read_jsonl(data_dir / "processed/kto_qa_train.jsonl", cfg.get("max_samples"))
    elif source == "online":
        train_tasks = load_tasks(data_dir / "tasks/train.jsonl", cfg.get("max_train_tasks"))
        rollouts_per_task = int(cfg.get("rollouts_per_task", 4))
        sampler = HFPolicy(
            model,
            tokenizer,
            device,
            max_new_tokens=max_new_tokens,
            temperature=cfg.get("temperature", 1.0),
            top_p=cfg.get("top_p", 1.0),
            batch_size=cfg.get("gen_batch_size", 32),
        )
        envs = run_episodes([t for t in train_tasks for _ in range(rollouts_per_task)], sampler, prompt_style=style, max_steps=max_steps)
        raw_rows = []
        for env in envs:
            assert env.task.expected is not None
            traj = env.trajectory()
            sc = score_episode(traj, env.task.expected, reward_cfg)
            msgs = traj.messages[1:]
            raw_rows.append(
                {
                    "channel": env.task.channel,
                    "messages": msgs,
                    "desirable": sc.success,
                    "target_indices": [i for i, m in enumerate(msgs) if m["role"] == "assistant"],
                }
            )
    else:
        raise ValueError(f"未知的 KTO source: {source}，可选 qa 或 online")

    encoded: list[EncodedKTOSample] = []
    for row in raw_rows:
        msgs = with_system({"channel": row["channel"], "messages": row["messages"]}, style)
        # with_system 在头部加了 1 条 system 消息，因此 target_indices 需要整体 +1
        raw_targets = row.get("target_indices")
        target_set = {i + 1 for i in raw_targets} if raw_targets is not None else None
        seq, pos = assistant_positions_from_messages(tokenizer, msgs, end_id, target_indices=target_set)
        if not pos or len(seq) > max_length:
            continue
        encoded.append(EncodedKTOSample(seq, pos, bool(row["desirable"])))

    n_des = sum(1 for s in encoded if s.desirable)
    n_undes = len(encoded) - n_des
    # 按 KTO 论文自动平衡正负样本权重，防止占比较小的质检负样本被淹没
    w_des = float(cfg.get("desirable_weight", 1.0))
    w_undes = float(cfg.get("undesirable_weight", max(1.0, min(4.0, n_des / max(n_undes, 1)))))

    # 预计算参考策略对数概率
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(encoded), batch_size):
            chunk = encoded[offset : offset + batch_size]
            seqs = [s.sequence for s in chunk]
            poss = [s.positions for s in chunk]
            if uses_lora:
                with model.disable_adapter():
                    vals = _sum_logp(model, seqs, poss, device, pad_id, length_norm)
            else:
                vals = _sum_logp(ref_model, seqs, poss, device, pad_id, length_norm)
            for item, val in zip(chunk, vals.cpu().tolist(), strict=True):
                item.ref_logp_sum = val

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))

    for epoch in range(1, epochs + 1):
        totals = {"loss": 0.0, "kl_ref": 0.0}
        steps_seen = 0
        if encoded:
            model.train()
            rng.shuffle(encoded)
            batches = [encoded[i : i + batch_size] for i in range(0, len(encoded), batch_size)]
            optimizer.zero_grad(set_to_none=True)
            for b_idx, chunk in enumerate(batches):
                pi_vals = _sum_logp(model, [s.sequence for s in chunk], [s.positions for s in chunk], device, pad_id, length_norm)
                ref_vals = torch.tensor([s.ref_logp_sum for s in chunk], dtype=torch.float32, device=device)
                des_flags = torch.tensor([s.desirable for s in chunk], dtype=torch.bool, device=device)
                loss, st = kto_loss(pi_vals, ref_vals, des_flags, beta=beta, desirable_weight=w_des, undesirable_weight=w_undes)
                is_last = b_idx == len(batches) - 1
                mod = (b_idx + 1) % grad_accum
                denom = grad_accum if not is_last or mod == 0 else mod
                (loss / denom).backward()
                totals["loss"] += loss.item()
                totals["kl_ref"] += st["kl_ref"]
                steps_seen += 1
                if mod == 0 or is_last:
                    torch.nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        summary, _ = evaluate(greedy, eval_tasks, style, reward_cfg, max_steps=max_steps)
        improved = (summary["success_rate"], summary["avg_reward"]) > (best["success_rate"], best["avg_reward"])
        logger.log(
            {
                "phase": f"kto_{source}",
                "epoch": epoch,
                "desirable": n_des,
                "undesirable": n_undes,
                "loss": round(totals["loss"] / max(steps_seen, 1), 5),
                "kl_ref": round(totals["kl_ref"] / max(steps_seen, 1), 5),
                "val_success": summary["success_rate"],
                "val_reward": summary["avg_reward"],
                "saved": improved,
            }
        )
        if improved:
            best, best_epoch = summary, epoch
            save_policy(model, tokenizer, str(out_dir), parent_meta)

    best["best_epoch"] = best_epoch
    write_json(out_dir / "val_summary.json", best)
    return best
