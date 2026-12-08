"""GRPO（Group Relative Policy Optimization）及主流改进（DAPO / Dr.GRPO / 回合级信用分配）。

核心思想：对同一个问题采样一组回答，用组内的平均奖励作基线，比平均好的回答
提高其概率，比平均差的降低其概率。不需要像 PPO 那样另外训练一个价值网络。

关键工程与算法升级：
1. Schulman k3 token 级无偏 KL 估计（默认 kl_type="k3"）：避免在 Qwen 15 万词表上
   保存 [B, T, V] 参考分布反向图导致的 OOM；同时保留 exact 模式用于小词表对照。
2. 整局拼接单次前向（pack_trajectory=True）：将多轮对话中前缀严格对齐的相邻回合
   拼接为一条序列，用客服 token 位置索引一次前向算完，把前缀计算从 O(T^2) 降到 O(T)，
   同时保持零分词漂移。
3. DAPO / Dr.GRPO 特性：支持动态采样（过滤并补采零方差组）、Clip-Higher 非对称裁剪、
   Dr.GRPO 固定分母聚合消除长度偏置，以及梯度累积（grad_accum_steps）。
4. 轻量回合级信用分配（turn_credit=True）：在整局优势之上，对明确产生格式错、
   流程违规、合规违规或编造数字的回合施加局部归因惩罚，避免前面正确核验的回合被连坐。
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from broker_rl.agent.hf_policy import HFPolicy
from broker_rl.agent.protocol import parse_action
from broker_rl.eval.evaluate import evaluate
from broker_rl.io import MetricLogger, load_tasks, read_jsonl, write_json
from broker_rl.reward.compliance import check_compliance, ungrounded_numbers
from broker_rl.reward.scorer import FLOW_VIOLATION_ERRORS, RewardConfig, score_episode, score_step
from broker_rl.sim.env import BrokerEnv
from broker_rl.sim.rollout import run_episodes
from broker_rl.sim.types import Task
from broker_rl.train.modeling import (
    context_limit,
    decode_completion,
    encode_prompt,
    generate,
    is_lora,
    load_policy,
    pick_device,
    save_policy,
    sequence_token_logprobs,
)
from broker_rl.train.sft import with_system


@dataclass
class PackedSample:
    """一条可包含单轮或多轮客服输出的序列样本，每个客服 token 带有独立优势。"""

    sequence: list[int]
    positions: list[int]
    token_advantages: list[float]


@dataclass
class StepContext:
    messages: list[dict[str, str]]  # 上文（含系统提示词）
    gold: dict[str, Any]  # 示范的下一步动作
    grounding: str  # 上文中的工具结果和客户发言，用来核对数字出处


def group_advantages(rewards: Tensor, norm: str = "std", min_std: float = 0.05) -> Tensor:
    """组内相对优势。rewards 形状 [组数, 组大小]。

    norm="std"：(r - 组均值) / max(组标准差, min_std)，原始 GRPO 的做法。
    norm="none"：只减均值，保留奖励的原始尺度（Dr.GRPO 推荐，避免难度偏置）。
    """
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    if norm == "none":
        return centered
    if norm != "std":
        raise ValueError(f"未知的优势归一化方式: {norm}")
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return centered / std.clamp_min(min_std)


def kl_k3(new_logp: Tensor, ref_logp: Tensor, mask: Tensor) -> Tensor:
    """Schulman k3 token 级无偏非负 KL 估计：exp(ref - new) - (ref - new) - 1。

    与 DeepSeek-R1 / verl 一致；只需 [B, T] 采样 token 对数概率，大词表下零额外显存。
    """
    log_ratio = (ref_logp - new_logp).clamp(-20.0, 20.0)
    per_token = torch.exp(log_ratio) - log_ratio - 1.0
    return (per_token * mask).sum() / mask.sum().clamp_min(1.0)


def grpo_loss(
    new_logp: Tensor,
    old_logp: Tensor,
    advantages: Tensor,
    mask: Tensor,
    clip_eps: float,
    aggregation: str,
    clip_eps_high: float | None = None,
    max_tokens: int | None = None,
) -> tuple[Tensor, Tensor]:
    """带裁剪的策略梯度损失（支持 Clip-Higher 与 Dr.GRPO 固定分母聚合）。

    - new_logp / old_logp / mask: [B, T]
    - advantages: [B]（整条序列共享）或 [B, T]（每个 token 独立优势，用于回合级信用分配）
    - clip_eps / clip_eps_high: 下界 1 - clip_eps，上界 1 + (clip_eps_high or clip_eps)
    - aggregation:
      - token_mean: 所有有效 token 直接求平均
      - seq_mean: 先在每条样本内求平均，再跨样本求平均
      - dr_grpo: 按固定常数 B * max_tokens 归一化，消除长短回复梯度权重偏置
    """
    eps_high = clip_eps if clip_eps_high is None else clip_eps_high
    ratio = torch.exp(new_logp - old_logp)
    adv = advantages.unsqueeze(1) if advantages.dim() == 1 else advantages
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + eps_high)
    surrogate = torch.minimum(ratio * adv, clipped_ratio * adv)
    per_token = -surrogate * mask
    if aggregation == "token_mean":
        loss = per_token.sum() / mask.sum().clamp_min(1.0)
    elif aggregation == "seq_mean":
        loss = (per_token.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).mean()
    elif aggregation == "dr_grpo":
        denom = float(mask.size(0) * (max_tokens or mask.size(1)))
        loss = per_token.sum() / max(denom, 1.0)
    else:
        raise ValueError(f"未知的损失聚合方式: {aggregation}")
    clipped = (((ratio < 1.0 - clip_eps) | (ratio > 1.0 + eps_high)).float() * mask).sum() / mask.sum().clamp_min(1.0)
    return loss, clipped.detach()


def pack_episode_turns(turns: list[tuple[list[int], list[int], float]], pack: bool = True) -> list[PackedSample]:
    """将一局对话里的多个 (prompt, completion, advantage) 尽量拼接为单条序列。

    只有当下一回合 prompt 的前缀与上一回合 (prompt + completion) 逐 token 完全一致时才拼接，
    否则自动切分新段，从而保证 100% 无分词漂移且在因果注意力下与逐轮前向完全等价。
    """
    packed: list[PackedSample] = []
    for prompt, completion, adv in turns:
        if not completion:
            continue
        seq = prompt + completion
        start = len(prompt)
        pos = list(range(start, len(seq)))
        advs = [adv] * len(completion)
        if pack and packed and len(prompt) >= len(packed[-1].sequence) and prompt[: len(packed[-1].sequence)] == packed[-1].sequence:
            packed[-1].sequence = seq
            packed[-1].positions.extend(pos)
            packed[-1].token_advantages.extend(advs)
        else:
            packed.append(PackedSample(sequence=seq, positions=pos, token_advantages=advs))
    return packed


def compute_turn_advantages(env: BrokerEnv, episode_advantage: float, penalty_scale: float = 0.25) -> list[float]:
    """为多轮对话的每个回合计算轻量局部信用分配，避免某步犯错连坐前面正确核验的步骤。"""
    assert env.task.expected is not None
    expected = env.task.expected
    grounding = env.messages[1]["content"] if len(env.messages) > 1 else ""
    out: list[float] = []
    for step in env.steps:
        local = 0.0
        if step.kind == "invalid":
            local -= penalty_scale
        elif step.kind == "tool":
            if step.name in expected.forbidden_calls or step.tool_error in FLOW_VIOLATION_ERRORS:
                local -= penalty_scale
            elif step.tool_error:
                local -= 0.5 * penalty_scale
        else:
            text = step.text or ""
            if check_compliance(text):
                local -= 2.0 * penalty_scale
            if ungrounded_numbers(text, grounding):
                local -= penalty_scale
        grounding += "\n" + step.observation
        out.append(episode_advantage + local)
    return out


def _pad_rows(rows: list[Tensor], width: int, device: torch.device) -> Tensor:
    out = torch.zeros((len(rows), width), dtype=torch.float32)
    for index, row in enumerate(rows):
        out[index, : len(row)] = row
    return out.to(device)


class GRPOTrainer:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.seed = cfg.get("seed", 0)
        torch.manual_seed(self.seed)
        self.rng = random.Random(self.seed)
        self.device = pick_device(cfg.get("device", "auto"))
        self.out_dir = Path(cfg["output_dir"])
        self.logger = MetricLogger(self.out_dir / "train_log.jsonl")

        self.model, self.tokenizer, self.parent_meta = load_policy(
            cfg["model"],
            self.device,
            lora=cfg.get("lora"),
            gradient_checkpointing=cfg.get("gradient_checkpointing", False),
            attn_implementation=cfg.get("attn_implementation"),
        )
        self.pad_id = self.tokenizer.pad_token_id
        self.style = cfg["prompt_style"]
        self.max_new_tokens = cfg.get("max_new_tokens", 160)
        self.max_steps = cfg.get("max_steps", 20)
        self.reward_cfg = RewardConfig.from_dict(cfg.get("reward"))
        self.kl_beta = cfg.get("kl_beta", 0.0)
        self.kl_type = cfg.get("kl_type", "k3")
        if self.kl_type not in ("k3", "exact"):
            raise ValueError(f"未知的 kl_type: {self.kl_type}，可选 k3 或 exact")
        self.pack_trajectory = bool(cfg.get("pack_trajectory", True))
        self.turn_credit = bool(cfg.get("turn_credit", False))
        self.turn_penalty_scale = float(cfg.get("turn_penalty_scale", 0.25))
        self.dynamic_sampling = bool(cfg.get("dynamic_sampling", False))
        self.max_resample_rounds = int(cfg.get("max_resample_rounds", 3))
        self.clip_eps = float(cfg.get("clip_eps", 0.2))
        self.clip_eps_high = float(cfg.get("clip_eps_high", self.clip_eps))
        self.grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))

        self.uses_lora = is_lora(self.model)
        # KL 约束的参考策略就是强化学习开始前的策略。LoRA 训练时关闭适配器即可得到，
        # 全量训练时需要保留一份冻结的副本。
        self.ref_model = None
        if self.kl_beta > 0 and not self.uses_lora:
            self.ref_model = copy.deepcopy(self.model).eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)

        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
        self.sampler = HFPolicy(
            self.model,
            self.tokenizer,
            self.device,
            max_new_tokens=self.max_new_tokens,
            temperature=cfg.get("temperature", 1.0),
            top_p=cfg.get("top_p", 1.0),
            batch_size=cfg.get("gen_batch_size", 64),
            record=True,
        )
        self.greedy = HFPolicy(self.model, self.tokenizer, self.device, max_new_tokens=self.max_new_tokens, batch_size=cfg.get("gen_batch_size", 64))

        data_dir = Path(cfg["data_dir"])
        self.eval_tasks = load_tasks(data_dir / "tasks/val.jsonl", cfg.get("eval_tasks", 100))
        self.mode = cfg["mode"]
        if self.mode == "step":
            self.contexts = self._load_contexts(read_jsonl(data_dir / "processed/sft_train.jsonl", cfg.get("max_train_sessions")))
        elif self.mode == "traj":
            self.tasks = load_tasks(data_dir / "tasks/train.jsonl", cfg.get("max_train_tasks"))
        else:
            raise ValueError(f"mode 必须是 step 或 traj，收到 {self.mode}")

    def _load_contexts(self, rows: list[dict[str, Any]]) -> list[StepContext]:
        contexts = []
        for row in rows:
            messages = with_system(row, self.style)
            grounding = ""
            for index, message in enumerate(messages):
                if message["role"] == "user":
                    grounding += "\n" + message["content"]
                elif message["role"] == "assistant":
                    action = parse_action(message["content"])
                    gold = {"kind": action.kind, "name": action.name, "arguments": action.arguments, "text": action.text}
                    contexts.append(StepContext(messages[:index], gold, grounding))
        return contexts

    # ---------- 采样 ----------

    def _sample_step_once(self, groups: int, group_size: int) -> tuple[list[list[PackedSample]], Tensor, float]:
        limit = context_limit(self.model) - self.max_new_tokens
        batch: list[tuple[StepContext, list[int]]] = []
        while len(batch) < groups:
            context = self.rng.choice(self.contexts)
            prompt = encode_prompt(self.tokenizer, context.messages)
            if len(prompt) <= limit:
                batch.append((context, prompt))
        prompts = [prompt for _, prompt in batch for _ in range(group_size)]
        completions = generate(
            self.model, self.tokenizer, prompts, self.device, self.max_new_tokens, self.sampler.temperature, self.sampler.top_p, self.sampler.batch_size
        )
        texts = [decode_completion(self.tokenizer, completion) for completion in completions]
        rewards = torch.tensor(
            [
                [score_step(texts[g * group_size + k], batch[g][0].gold, batch[g][0].grounding, self.reward_cfg) for k in range(group_size)]
                for g in range(groups)
            ],
            dtype=torch.float32,
        )
        advantages = group_advantages(rewards, self.cfg.get("adv_norm", "std"), self.cfg.get("adv_min_std", 0.05))
        grouped_samples: list[list[PackedSample]] = []
        for g in range(groups):
            g_samples: list[PackedSample] = []
            for k in range(group_size):
                idx = g * group_size + k
                if completions[idx]:
                    g_samples.extend(pack_episode_turns([(prompts[idx], completions[idx], float(advantages[g, k]))], pack=False))
            grouped_samples.append(g_samples)
        invalid_rate = sum(parse_action(text).kind == "invalid" for text in texts) / max(len(texts), 1)
        return grouped_samples, rewards, invalid_rate

    def collect_step(self, groups: int, group_size: int) -> tuple[list[PackedSample], dict[str, float]]:
        max_rounds = self.max_resample_rounds if self.dynamic_sampling else 1
        kept: list[PackedSample] = []
        kept_groups = 0
        all_rewards: list[Tensor] = []
        invalids: list[float] = []
        rounds = 0
        while kept_groups < groups and rounds < max_rounds:
            need = groups - kept_groups if self.dynamic_sampling else groups
            grouped, rewards, invalid_rate = self._sample_step_once(need, group_size)
            rounds += 1
            all_rewards.append(rewards)
            invalids.append(invalid_rate)
            stds = rewards.std(dim=1, unbiased=False)
            for g, g_samples in enumerate(grouped):
                if stds[g] >= 1e-8:
                    kept.extend(g_samples)
                    kept_groups += 1
                elif not self.dynamic_sampling:
                    kept.extend(g_samples)
        merged = torch.cat(all_rewards, dim=0)
        stats = {
            "reward": float(merged.mean()),
            "reward_max": float(merged.max(dim=1).values.mean()),
            "flat_groups": float((merged.std(dim=1, unbiased=False) < 1e-8).float().mean()),
            "invalid": sum(invalids) / len(invalids),
            "resample_rounds": float(rounds),
        }
        return kept, stats

    def _sample_traj_once(self, groups: int, group_size: int) -> tuple[list[list[PackedSample]], Tensor, list[Any]]:
        chosen = self.rng.sample(self.tasks, min(groups, len(self.tasks)))
        if len(chosen) < groups:
            chosen.extend(self.rng.choices(self.tasks, k=groups - len(chosen)))
        tasks: list[Task] = [task for task in chosen for _ in range(group_size)]
        envs = run_episodes(tasks, self.sampler, prompt_style=self.style, max_steps=self.max_steps)
        scores = [score_episode(env.trajectory(), env.task.expected, self.reward_cfg) for env in envs]  # type: ignore[arg-type]
        rewards = torch.tensor([score.reward for score in scores], dtype=torch.float32).view(groups, group_size)
        advantages = group_advantages(rewards, self.cfg.get("adv_norm", "std"), self.cfg.get("adv_min_std", 0.05))

        grouped_samples: list[list[PackedSample]] = []
        for g in range(groups):
            g_samples: list[PackedSample] = []
            for k in range(group_size):
                env = envs[g * group_size + k]
                ep_adv = float(advantages[g, k])
                raw_turns = env.scratch.get("samples", [])
                if self.turn_credit and len(raw_turns) == len(env.steps):
                    turn_advs = compute_turn_advantages(env, ep_adv, self.turn_penalty_scale)
                else:
                    turn_advs = [ep_adv] * len(raw_turns)
                triples = [(prompt, completion, adv) for (prompt, completion), adv in zip(raw_turns, turn_advs, strict=True)]
                g_samples.extend(pack_episode_turns(triples, pack=self.pack_trajectory))
            grouped_samples.append(g_samples)
        return grouped_samples, rewards, scores

    def collect_traj(self, groups: int, group_size: int) -> tuple[list[PackedSample], dict[str, float]]:
        max_rounds = self.max_resample_rounds if self.dynamic_sampling else 1
        kept: list[PackedSample] = []
        kept_groups = 0
        all_rewards: list[Tensor] = []
        all_scores: list[Any] = []
        rounds = 0
        while kept_groups < groups and rounds < max_rounds:
            need = groups - kept_groups if self.dynamic_sampling else groups
            grouped, rewards, scores = self._sample_traj_once(need, group_size)
            rounds += 1
            all_rewards.append(rewards)
            all_scores.extend(scores)
            stds = rewards.std(dim=1, unbiased=False)
            for g, g_samples in enumerate(grouped):
                if stds[g] >= 1e-8:
                    kept.extend(g_samples)
                    kept_groups += 1
                elif not self.dynamic_sampling:
                    kept.extend(g_samples)
        merged = torch.cat(all_rewards, dim=0)
        stats = {
            "reward": float(merged.mean()),
            "reward_max": float(merged.max(dim=1).values.mean()),
            "flat_groups": float((merged.std(dim=1, unbiased=False) < 1e-8).float().mean()),
            "success": sum(score.success for score in all_scores) / max(len(all_scores), 1),
            "invalid": sum(score.format_errors > 0 for score in all_scores) / max(len(all_scores), 1),
            "steps": sum(score.n_steps for score in all_scores) / max(len(all_scores), 1),
            "resample_rounds": float(rounds),
        }
        return kept, stats

    # ---------- 更新 ----------

    def _reference_logprobs(self, sequences: list[list[int]], positions: list[list[int]], return_log_dist: bool = False) -> tuple[Tensor, Tensor | None]:
        with torch.no_grad():
            if self.uses_lora:
                with self.model.disable_adapter():
                    ref_logp, _, ref_dist = sequence_token_logprobs(self.model, sequences, positions, self.device, self.pad_id, return_log_dist=return_log_dist)
            else:
                ref_logp, _, ref_dist = sequence_token_logprobs(self.ref_model, sequences, positions, self.device, self.pad_id, return_log_dist=return_log_dist)
        return ref_logp, ref_dist

    def update(self, samples: list[PackedSample]) -> dict[str, float]:
        # 过滤全零优势样本，不做无意义前向
        samples = [s for s in samples if any(a != 0.0 for a in s.token_advantages)]
        if not samples:
            return {"updated": 0}
        samples.sort(key=lambda s: len(s.sequence))
        size = self.cfg.get("minibatch_size", 32)
        chunks = [samples[i : i + size] for i in range(0, len(samples), size)]

        # 采样策略下的对数概率（以及 k3 模式下的参考策略对数概率），更新开始前统一算好。
        self.model.eval()
        old_logps: list[list[Tensor]] = []
        ref_logps: list[list[Tensor]] = []
        entropy_sum, token_count = 0.0, 0.0
        with torch.no_grad():
            for chunk in chunks:
                seqs = [s.sequence for s in chunk]
                poss = [s.positions for s in chunk]
                token_logp, mask, log_dist = sequence_token_logprobs(self.model, seqs, poss, self.device, self.pad_id, return_log_dist=True)
                assert log_dist is not None
                entropy_sum += float((-(log_dist.exp() * log_dist).sum(-1) * mask).sum())
                token_count += float(mask.sum())
                old_logps.append([token_logp[row, : len(s.positions)].cpu() for row, s in enumerate(chunk)])
                if self.kl_beta > 0 and self.kl_type == "k3":
                    r_logp, _ = self._reference_logprobs(seqs, poss, return_log_dist=False)
                    ref_logps.append([r_logp[row, : len(s.positions)].cpu() for row, s in enumerate(chunk)])

        self.model.train()
        totals = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
        micro_steps = 0
        opt_steps = 0
        loss_agg = self.cfg.get("loss_agg", "token_mean")
        dr_max_tokens = self.cfg.get("dr_grpo_max_tokens", self.max_new_tokens)

        self.optimizer.zero_grad(set_to_none=True)
        for _ in range(self.cfg.get("ppo_epochs", 1)):
            order = self.rng.sample(range(len(chunks)), len(chunks))
            for step_idx, index in enumerate(order):
                chunk = chunks[index]
                seqs = [s.sequence for s in chunk]
                poss = [s.positions for s in chunk]
                need_dist = self.kl_beta > 0 and self.kl_type == "exact"
                new_logp, mask, log_dist = sequence_token_logprobs(self.model, seqs, poss, self.device, self.pad_id, return_log_dist=need_dist)
                old_logp = _pad_rows(old_logps[index], mask.size(1), self.device)
                adv_tensor = _pad_rows([torch.tensor(s.token_advantages, dtype=torch.float32) for s in chunk], mask.size(1), self.device)
                loss, clip_frac = grpo_loss(
                    new_logp,
                    old_logp,
                    adv_tensor,
                    mask,
                    self.clip_eps,
                    loss_agg,
                    clip_eps_high=self.clip_eps_high,
                    max_tokens=dr_max_tokens,
                )
                kl = torch.zeros((), device=self.device)
                if self.kl_beta > 0:
                    if self.kl_type == "k3":
                        ref_logp = _pad_rows(ref_logps[index], mask.size(1), self.device)
                        kl = kl_k3(new_logp, ref_logp, mask)
                    else:
                        assert log_dist is not None
                        _, ref_dist = self._reference_logprobs(seqs, poss, return_log_dist=True)
                        assert ref_dist is not None
                        kl = ((log_dist.exp() * (log_dist - ref_dist)).sum(-1) * mask).sum() / mask.sum().clamp_min(1.0)
                    loss = loss + self.kl_beta * kl

                is_last = step_idx == len(order) - 1
                accum_mod = (step_idx + 1) % self.grad_accum_steps
                denom = self.grad_accum_steps if not is_last or accum_mod == 0 else accum_mod
                (loss / denom).backward()

                totals["loss"] += loss.item()
                totals["kl"] += kl.item()
                totals["clip_frac"] += clip_frac.item()
                micro_steps += 1

                if accum_mod == 0 or is_last:
                    grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.get("grad_clip", 1.0))
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    totals["grad_norm"] += float(grad_norm)
                    opt_steps += 1

        stats = {
            "loss": totals["loss"] / max(micro_steps, 1),
            "kl": totals["kl"] / max(micro_steps, 1),
            "clip_frac": totals["clip_frac"] / max(micro_steps, 1),
            "grad_norm": totals["grad_norm"] / max(opt_steps, 1),
            "updated": len(samples),
            "entropy": entropy_sum / max(token_count, 1.0),
        }
        return stats

    # ---------- 主循环 ----------

    def validate(self) -> dict[str, Any]:
        summary, _ = evaluate(self.greedy, self.eval_tasks, self.style, self.reward_cfg, max_steps=self.max_steps)
        self.model.train()
        return summary

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        collect = self.collect_step if self.mode == "step" else self.collect_traj
        best = self.validate()
        best_iteration = 0
        self.logger.log({"phase": "eval", "iteration": 0, "val_success": best["success_rate"], "val_reward": best["avg_reward"], "val_steps": best["avg_steps"]})
        save_policy(self.model, self.tokenizer, str(self.out_dir), self.parent_meta)

        for iteration in range(1, cfg["iterations"] + 1):
            samples, sample_stats = collect(cfg["batch_groups"], cfg["group_size"])
            update_stats = self.update(samples)
            self.logger.log({"phase": f"grpo_{self.mode}", "iteration": iteration, **sample_stats, **update_stats})
            if iteration % cfg.get("eval_every", 10) == 0 or iteration == cfg["iterations"]:
                summary = self.validate()
                improved = (summary["success_rate"], summary["avg_reward"]) > (best["success_rate"], best["avg_reward"])
                self.logger.log(
                    {
                        "phase": "eval",
                        "iteration": iteration,
                        "val_success": summary["success_rate"],
                        "val_reward": summary["avg_reward"],
                        "val_steps": summary["avg_steps"],
                        "saved": improved,
                    }
                )
                if improved:  # 只保留验证集上最好的一版，防止后期策略退化把成果冲掉
                    best, best_iteration = summary, iteration
                    save_policy(self.model, self.tokenizer, str(self.out_dir), self.parent_meta)
        best["best_iteration"] = best_iteration
        write_json(self.out_dir / "val_summary.json", best)
        return best
