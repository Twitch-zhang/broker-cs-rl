"""监督微调：用清洗后的历史会话教模型“规范的客服是怎么办事的”。

这是强化学习的起点。没有这一步，随机探索几乎不可能碰巧走完一个需要
“核验 -> 查询 -> 办理 -> 告知”四五步都正确的流程，奖励全是零，无从学起。
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import torch

from broker_rl.agent.hf_policy import HFPolicy
from broker_rl.agent.prompt import build_system_prompt
from broker_rl.eval.evaluate import evaluate
from broker_rl.io import MetricLogger, load_tasks, read_jsonl, write_json
from broker_rl.reward.scorer import RewardConfig
from broker_rl.train.modeling import (
    build_sft_example,
    context_limit,
    end_token_id,
    load_policy,
    pick_device,
    save_policy,
)


def with_system(row: dict[str, Any], prompt_style: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": build_system_prompt(row["channel"], prompt_style)}, *row["messages"]]


def encode_rows(tokenizer, rows: list[dict[str, Any]], prompt_style: str, max_length: int) -> tuple[list[tuple[list[int], list[int]]], int]:
    end_id = end_token_id(tokenizer)
    examples = []
    skipped = 0
    for row in rows:
        ids, labels = build_sft_example(tokenizer, with_system(row, prompt_style), end_id)
        if len(ids) > max_length:
            skipped += 1  # 超长会话直接丢弃；截断会切掉结尾的办理动作，学到半截流程
            continue
        examples.append((ids, labels))
    return examples, skipped


def collate(examples: list[tuple[list[int], list[int]]], pad_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    width = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    attention = torch.zeros((len(examples), width), dtype=torch.long)
    for row, (ids, label) in enumerate(examples):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        labels[row, : len(ids)] = torch.tensor(label)
        attention[row, : len(ids)] = 1
    return {"input_ids": input_ids.to(device), "attention_mask": attention.to(device), "labels": labels.to(device)}


def length_bucketed_batches(lengths: list[int], batch_size: int, rng: random.Random) -> list[list[int]]:
    """把长度相近的样本放进同一批，减少填充；批次之间的顺序仍然随机。"""
    indices = list(range(len(lengths)))
    rng.shuffle(indices)
    batches = []
    pool_size = batch_size * 50
    for offset in range(0, len(indices), pool_size):
        pool = sorted(indices[offset : offset + pool_size], key=lambda i: lengths[i])
        batches.extend(pool[i : i + batch_size] for i in range(0, len(pool), batch_size))
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def validation_loss(model, examples, pad_id: int, device: torch.device, batch_size: int) -> float:
    model.eval()
    total, tokens = 0.0, 0
    for offset in range(0, len(examples), batch_size):
        batch = collate(examples[offset : offset + batch_size], pad_id, device)
        count = int((batch["labels"] != -100).sum())
        total += float(model(**batch).loss) * count
        tokens += count
    model.train()
    return total / max(tokens, 1)


def train_sft(cfg: dict[str, Any]) -> dict[str, Any]:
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
    max_length = min(cfg.get("max_length", 2048), context_limit(model))
    train_examples, skipped = encode_rows(tokenizer, read_jsonl(data_dir / "processed/sft_train.jsonl", cfg.get("max_train_sessions")), style, max_length)
    val_examples, _ = encode_rows(tokenizer, read_jsonl(data_dir / "processed/sft_val.jsonl"), style, max_length)
    lengths = [len(ids) for ids, _ in train_examples]
    print(f"训练会话 {len(train_examples)}（超长丢弃 {skipped}），验证会话 {len(val_examples)}，平均长度 {sum(lengths) / len(lengths):.0f} token，设备 {device}", flush=True)

    eval_tasks = load_tasks(data_dir / "tasks/val.jsonl", cfg.get("eval_tasks", 100))
    policy = HFPolicy(model, tokenizer, device, max_new_tokens=cfg.get("max_new_tokens", 160), batch_size=cfg.get("eval_batch_size", 32))
    reward_cfg = RewardConfig.from_dict(cfg.get("reward"))

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    batch_size = cfg["batch_size"]
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 1)))
    steps_per_epoch = math.ceil(math.ceil(len(train_examples) / batch_size) / grad_accum)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup = max(1, int(total_steps * cfg.get("warmup_ratio", 0.05)))

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    pad_id = tokenizer.pad_token_id
    save_best = bool(cfg.get("save_best", False))
    best_key: tuple[float, float] | None = None
    best_summary: dict[str, Any] = {}
    model.train()
    step = 0
    summary: dict[str, Any] = {}
    for epoch in range(cfg["epochs"]):
        running, seen = 0.0, 0
        batches = length_bucketed_batches(lengths, batch_size, rng)
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch_indices in enumerate(batches):
            batch = collate([train_examples[i] for i in batch_indices], pad_id, device)
            loss = model(**batch).loss
            is_last = batch_idx == len(batches) - 1
            denom = grad_accum if not is_last or (batch_idx + 1) % grad_accum == 0 else ((batch_idx + 1) % grad_accum)
            (loss / denom).backward()
            running += loss.item()
            seen += 1
            if (batch_idx + 1) % grad_accum == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % cfg.get("log_every", 50) == 0:
                    logger.log({"phase": "sft", "step": step, "epoch": epoch, "loss": running / seen, "lr": scheduler.get_last_lr()[0]})
                    running, seen = 0.0, 0
        record: dict[str, Any] = {"phase": "sft_epoch", "step": step, "epoch": epoch, "val_loss": validation_loss(model, val_examples, pad_id, device, batch_size)}
        if eval_tasks and ((epoch + 1) % cfg.get("eval_every_epochs", 1) == 0 or epoch + 1 == cfg["epochs"]):
            summary, _ = evaluate(policy, eval_tasks, style, reward_cfg, max_steps=cfg.get("max_steps", 20))
            record.update({"val_success": summary["success_rate"], "val_reward": summary["avg_reward"], "val_format_error": summary["format_error_rate"]})
            if save_best:
                key = (summary["success_rate"], summary["avg_reward"])
                if best_key is None or key > best_key:
                    best_key = key
                    best_summary = dict(summary)
                    save_policy(model, tokenizer, str(out_dir), parent_meta)
                    record["saved"] = True
            model.train()
        logger.log(record)

    if not save_best or not best_summary:
        save_policy(model, tokenizer, str(out_dir), parent_meta)
        best_summary = summary
    write_json(out_dir / "val_summary.json", best_summary)
    return best_summary
