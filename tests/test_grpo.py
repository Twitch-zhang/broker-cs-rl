"""GRPO 的数学部分，以及用极小模型把整条训练链路真实跑一遍的冒烟测试。"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from broker_rl.cli import main  # noqa: E402
from broker_rl.io import read_jsonl, write_json  # noqa: E402
from broker_rl.train.dpo import dpo_loss, train_dpo  # noqa: E402
from broker_rl.train.grpo import (  # noqa: E402
    GRPOTrainer,
    group_advantages,
    grpo_loss,
    kl_k3,
    pack_episode_turns,
)
from broker_rl.train.kto import kto_loss, train_kto  # noqa: E402
from broker_rl.train.modeling import (  # noqa: E402
    build_sft_example,
    completion_logits,
    decode_completion,
    encode_prompt,
    end_token_id,
    generate,
    load_policy,
    read_meta,
    sequence_token_logprobs,
)
from broker_rl.train.rft import train_rft  # noqa: E402
from broker_rl.train.sft import train_sft, with_system  # noqa: E402
from broker_rl.train.tiny import encode_copy_drill, pretrain_copy  # noqa: E402


def test_group_advantages_are_zero_mean_and_scale_free():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [10.0, 0.0, 0.0, 10.0]])
    adv = group_advantages(rewards, "std", min_std=0.05)
    assert torch.allclose(adv.mean(dim=1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(adv[0], adv[1])  # 奖励整体放大 10 倍，优势不变
    assert torch.allclose(adv[0], torch.tensor([1.0, -1.0, -1.0, 1.0]))


def test_identical_rewards_give_zero_advantage():
    assert torch.equal(group_advantages(torch.full((1, 4), 0.7)), torch.zeros(1, 4))


def test_min_std_stops_tiny_differences_from_being_amplified():
    rewards = torch.tensor([[1.00, 0.98, 1.00, 1.00]])  # 只差一步的步数惩罚
    unclamped = group_advantages(rewards, "std", min_std=1e-8)
    clamped = group_advantages(rewards, "std", min_std=0.05)
    assert unclamped.abs().max() > 1.5
    assert clamped.abs().max() < 0.4
    assert torch.allclose(group_advantages(rewards, "none"), rewards - rewards.mean())


def test_loss_gradient_raises_probability_of_better_than_average_samples():
    logits = torch.zeros(2, 1, 3, requires_grad=True)
    targets = torch.tensor([[0], [1]])
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    loss, clipped = grpo_loss(logp, logp.detach(), torch.tensor([1.0, -1.0]), torch.ones(2, 1), 0.2, "token_mean")
    loss.backward()
    grad = logits.grad
    assert grad[0, 0, 0] < 0  # 梯度下降会抬高优势为正的那个 token 的 logit
    assert grad[1, 0, 1] > 0  # 并压低优势为负的那个
    assert clipped == 0


def test_clipping_removes_incentive_beyond_the_trust_region():
    old = torch.log(torch.tensor([[0.2]]))
    new = torch.log(torch.tensor([[0.5]])).requires_grad_()  # 概率已被抬高 2.5 倍，远超 1+0.2
    loss, clipped = grpo_loss(new, old, torch.tensor([1.0]), torch.ones(1, 1), 0.2, "token_mean")
    loss.backward()
    assert clipped == 1 and new.grad.abs().max() == 0  # 优势为正且已越界：不再继续推
    new2 = torch.log(torch.tensor([[0.5]])).requires_grad_()
    loss2, _ = grpo_loss(new2, old, torch.tensor([-1.0]), torch.ones(1, 1), 0.2, "token_mean")
    loss2.backward()
    assert new2.grad.abs().max() > 0  # 优势为负：越界了也要往回拉


def test_loss_aggregation_modes_weight_long_replies_differently():
    new = torch.zeros(2, 4, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    adv = torch.tensor([1.0, 1.0])
    for mode, expected in (("token_mean", [0.2, 0.2]), ("seq_mean", [0.125, 0.5]), ("dr_grpo", [0.125, 0.125])):
        new.grad = None
        grpo_loss(new, torch.zeros(2, 4), adv, mask, 0.2, mode, max_tokens=4)[0].backward()
        per_token = [-new.grad[0, 0].item(), -new.grad[1, 0].item()]
        assert per_token == pytest.approx(expected)


def test_clip_higher_and_per_token_advantages():
    old = torch.log(torch.tensor([[0.2, 0.2]]))
    # ratio = 0.25 / 0.2 = 1.25：常规 clip_eps=0.2 会裁剪，但 clip_eps_high=0.28 不裁剪
    new = torch.log(torch.tensor([[0.25, 0.25]])).requires_grad_()
    adv_2d = torch.tensor([[1.0, -0.5]])
    loss, clipped = grpo_loss(new, old, adv_2d, torch.ones(1, 2), clip_eps=0.2, aggregation="token_mean", clip_eps_high=0.28)
    loss.backward()
    assert clipped == 0.0
    assert new.grad[0, 0] < 0 and new.grad[0, 1] > 0


def test_kl_k3_is_zero_when_equal_and_non_negative_otherwise():
    p = torch.tensor([[-1.0, -2.0, -0.5]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    assert kl_k3(p, p, mask).item() == pytest.approx(0.0, abs=1e-6)
    q = torch.tensor([[-1.5, -1.2, -3.0]])
    assert kl_k3(p, q, mask).item() > 0.0


def test_dpo_and_kto_losses_push_probabilities_in_correct_direction():
    pi_c = torch.tensor([-2.0, -1.5], requires_grad=True)
    pi_r = torch.tensor([-2.0, -1.5], requires_grad=True)
    ref_c = torch.tensor([-2.0, -1.5])
    ref_r = torch.tensor([-2.0, -1.5])
    loss, stats = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1, sft_alpha=0.1, chosen_token_counts=torch.tensor([4.0, 4.0]))
    loss.backward()
    assert (pi_c.grad < 0).all() and (pi_r.grad > 0).all()
    assert math.isfinite(stats["margin"])

    pi = torch.tensor([-1.0, -1.0], requires_grad=True)
    ref = torch.tensor([-1.0, -1.0])
    k_loss, k_stats = kto_loss(pi, ref, torch.tensor([True, False]), beta=0.1)
    k_loss.backward()
    assert pi.grad[0] < 0 and pi.grad[1] > 0
    assert k_stats["kl_ref"] >= 0.0


def test_pack_episode_turns_merges_aligned_prefixes_and_splits_diverged():
    t1 = ([1, 2, 3], [4, 5], 1.0)
    t2 = ([1, 2, 3, 4, 5, 6, 7], [8, 9], 0.5)
    t3 = ([1, 2, 99], [10], -1.0)  # 前缀不一致，自动分新段
    packed = pack_episode_turns([t1, t2, t3], pack=True)
    assert len(packed) == 2
    assert packed[0].sequence == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert packed[0].positions == [3, 4, 7, 8]
    assert packed[0].token_advantages == [1.0, 1.0, 0.5, 0.5]
    assert packed[1].sequence == [1, 2, 99, 10]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """一份小数据 + 一个极小模型，供整条链路的冒烟测试共用。"""
    root = tmp_path_factory.mktemp("ws")
    data = root / "data"
    main(["gen-data", "--out", str(data), "--sessions", "240", "--train-tasks", "24", "--val-tasks", "8", "--test-tasks", "8", "--seed", "3"])
    main(["build-data", "--data", str(data)])
    base = root / "base"
    main(["make-tiny", "--data", str(data), "--out", str(base), "--vocab-size", "1500", "--n-embd", "64", "--n-layer", "2", "--n-head", "2", "--n-positions", "1536"])
    return root


def base_cfg(workspace, **overrides):
    cfg = {
        "data_dir": str(workspace / "data"),
        "prompt_style": "compact",
        "max_new_tokens": 48,
        "max_steps": 6,
        "eval_tasks": 4,
        "seed": 0,
        "device": "cpu",
    }
    cfg.update(overrides)
    return cfg


@pytest.mark.slow
def test_tokenizer_round_trip_and_supervision_mask(workspace):
    model, tokenizer, _ = load_policy(str(workspace / "base"), torch.device("cpu"))
    row = read_jsonl(workspace / "data/processed/sft_train.jsonl", 1)[0]
    messages = with_system(row, "compact")
    ids, labels = build_sft_example(tokenizer, messages, end_token_id(tokenizer))
    assert tokenizer.decode(ids) == tokenizer.apply_chat_template(messages, tokenize=False)
    supervised = tokenizer.decode([token for token, label in zip(ids, labels, strict=True) if label != -100])
    expected = "".join(m["content"] + "<|im_end|>" for m in messages if m["role"] == "assistant")
    assert supervised == expected  # 只监督客服的输出和结束符


@pytest.mark.slow
def test_copy_drill_supervision(workspace):
    _, tokenizer, _ = load_policy(str(workspace / "base"), torch.device("cpu"))
    end_id = end_token_id(tokenizer)
    drill = [
        {"role": "system", "content": "当前会话：渠道=APP，客户状态=已登录"},
        {"role": "user", "content": '<tool_response>\n{"verified": true, "cash_available": "34059.93"}\n</tool_response>'},
        {"role": "assistant", "content": "您当前可用资金为34059.93元。"},
    ]

    ids, labels = encode_copy_drill(tokenizer, drill, end_id)
    supervised = tokenizer.decode([token for token, label in zip(ids, labels, strict=True) if label != -100])
    assert supervised == "您当前可用资金为34059.93元。<|im_end|>"  # 合成题：监督整条输出

    ids, labels = encode_copy_drill(tokenizer, drill, end_id, digits_only=True)
    supervised = tokenizer.decode([token for token, label in zip(ids, labels, strict=True) if label != -100])
    assert supervised == "3405993"  # 真实片段：只监督输出里的数字，不监督“下一步做什么”


@pytest.mark.slow
def test_copy_pretraining_runs_and_saves(workspace, tmp_path):
    """抄写预训练的整条代码路径能跑通（步数极少，不检验效果）。"""
    import shutil

    model_dir = tmp_path / "pretrained"
    shutil.copytree(workspace / "base", model_dir)
    rows = read_jsonl(workspace / "data/processed/sft_train.jsonl")
    before = (model_dir / "model.safetensors").read_bytes()
    result = pretrain_copy(model_dir, [row["messages"] for row in rows], ["当前会话：渠道=APP，客户状态=已登录"], steps=6, batch_size=4, log_every=3, holdout=20)
    assert result["steps"] == 6
    assert 0.0 <= result["digit_accuracy"] <= 1.0
    assert (model_dir / "model.safetensors").read_bytes() != before  # 权重确实被更新并写回


@pytest.mark.slow
def test_recomputed_logprobs_match_generation(workspace):
    """策略梯度成立的前提：训练时重算的概率就是采样时用的概率（含左填充的情况）。"""
    device = torch.device("cpu")
    model, tokenizer, _ = load_policy(str(workspace / "base"), device)
    rows = read_jsonl(workspace / "data/processed/sft_train.jsonl", 4)
    prompts = [encode_prompt(tokenizer, with_system(row, "compact")[:cut]) for row in rows for cut in (2, 4)]
    torch.manual_seed(0)
    completions = generate(model, tokenizer, prompts, device, max_new_tokens=8, temperature=1.0, batch_size=8)
    assert all(completions) and all(isinstance(decode_completion(tokenizer, c), str) for c in completions)
    with torch.no_grad():
        batched, targets, mask = completion_logits(model, prompts, completions, device, tokenizer.pad_token_id)
        for row, (prompt, completion) in enumerate(zip(prompts, completions, strict=True)):
            single = model(input_ids=torch.tensor([prompt + completion])).logits[0, len(prompt) - 1 : len(prompt) - 1 + len(completion)]
            assert torch.allclose(batched[row, : len(completion)], single, atol=1e-4)
            assert targets[row, : len(completion)].tolist() == completion
            assert mask[row].sum() == len(completion)

    # 上面只核对了“批量重算 == 单条重算”。下面核对真正要紧的那一半：采样那一刻
    # 模型给出的分布（左填充、带缓存的逐步生成），与事后教师强制重算的分布一致。
    assert len({len(prompt) for prompt in prompts}) > 1  # 长度不一，确实发生了左填充
    width = max(len(prompt) for prompt in prompts)
    input_ids = torch.full((len(prompts), width), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        input_ids[row, width - len(prompt) :] = torch.tensor(prompt)
        attention[row, width - len(prompt) :] = 1
    end_id = end_token_id(tokenizer)
    torch.manual_seed(1)
    output = model.generate(
        input_ids=input_ids,
        attention_mask=attention,
        max_new_tokens=8,
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        eos_token_id=end_id,
        pad_token_id=tokenizer.pad_token_id,
        output_scores=True,
        return_dict_in_generate=True,
    )
    sampled = [row[: row.index(end_id) + 1] if end_id in row else row for row in output.sequences[:, width:].tolist()]
    sampling_logp = torch.stack([torch.log_softmax(scores.float(), dim=-1) for scores in output.scores], dim=1)
    with torch.no_grad():
        recomputed, _, _ = completion_logits(model, prompts, sampled, device, tokenizer.pad_token_id)
    recomputed_logp = torch.log_softmax(recomputed, dim=-1)
    checked = 0
    for row, completion in enumerate(sampled):
        for position, token in enumerate(completion):
            assert abs(float(sampling_logp[row, position, token]) - float(recomputed_logp[row, position, token])) < 1e-4
            checked += 1
    assert checked >= len(prompts)


@pytest.mark.slow
def test_packed_trajectory_logprobs_match_per_turn_recomputation(workspace):
    """整局拼接单次前向的每个客服 token 对数概率，必须与逐回合分别前向完全一致。"""
    device = torch.device("cpu")
    model, tokenizer, _ = load_policy(str(workspace / "base"), device)
    model.eval()
    row = next(r for r in read_jsonl(workspace / "data/processed/sft_train.jsonl") if sum(m["role"] == "assistant" for m in r["messages"]) >= 2)
    msgs = with_system(row, "compact")
    turns = []
    for idx, msg in enumerate(msgs):
        if msg["role"] == "assistant":
            prompt = encode_prompt(tokenizer, msgs[:idx])
            full = list(tokenizer.apply_chat_template(msgs[: idx + 1], tokenize=True, add_generation_prompt=False))
            end_id = end_token_id(tokenizer)
            while len(full) > len(prompt) and full[-1] != end_id:
                full.pop()
            comp = full[len(prompt) :]
            turns.append((prompt, comp, 1.0))
    packed = pack_episode_turns(turns, pack=True)
    assert len(packed) == 1  # 多轮对话成功合并为单条序列

    with torch.no_grad():
        packed_logp, _, _ = sequence_token_logprobs(model, [packed[0].sequence], [packed[0].positions], device, tokenizer.pad_token_id)
        per_turn_logits, targets, mask = completion_logits(model, [t[0] for t in turns], [t[1] for t in turns], device, tokenizer.pad_token_id)
        per_turn_logp = torch.log_softmax(per_turn_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        flat = torch.cat([per_turn_logp[i, : int(mask[i].sum())] for i in range(len(turns))])
    assert torch.allclose(packed_logp[0], flat, atol=1e-4)


@pytest.mark.slow
def test_full_pipeline_with_full_finetuning(workspace):
    sft_dir = workspace / "sft"
    train_sft(base_cfg(workspace, model=str(workspace / "base"), output_dir=str(sft_dir), epochs=3, batch_size=8, lr=1e-3, log_every=10))
    log = read_jsonl(sft_dir / "train_log.jsonl")
    losses = [row["loss"] for row in log if row["phase"] == "sft"]
    assert losses[-1] < losses[0] * 0.8  # 损失确实在下降

    for mode in ("step", "traj"):
        out = workspace / f"grpo_{mode}"
        cfg = base_cfg(
            workspace, mode=mode, model=str(sft_dir), output_dir=str(out), iterations=2, batch_groups=4, group_size=3,
            lr=1e-4, kl_beta=0.05, minibatch_size=8, eval_every=1,
        )  # fmt: skip
        summary = GRPOTrainer(cfg).train()
        rows = read_jsonl(out / "train_log.jsonl")
        updates = [row for row in rows if row["phase"] == f"grpo_{mode}"]
        assert len(updates) == 2 and "best_iteration" in summary
        for row in updates:
            assert math.isfinite(row["reward"]) and 0.0 <= row["flat_groups"] <= 1.0
            if row["updated"]:
                assert math.isfinite(row["loss"]) and row["kl"] >= -1e-6 and row["entropy"] > 0
        assert (out / "model.safetensors").exists()

    main(["eval", "--model", str(workspace / "grpo_traj"), "--tasks", str(workspace / "data/tasks/test.jsonl"), "--prompt-style", "compact",
          "--max-new-tokens", "48", "--max-steps", "6", "--out", str(workspace / "eval")])  # fmt: skip
    assert len(read_jsonl(workspace / "eval/episodes.jsonl")) == 8


@pytest.mark.slow
def test_lora_chain_sft_then_grpo(workspace):
    """Qwen 等大模型走的路径：SFT 训练适配器 A，强化学习在“基座+A”上训练适配器 B。"""
    pytest.importorskip("peft")
    lora = {"r": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}
    sft_dir = workspace / "lora_sft"
    train_sft(base_cfg(workspace, model=str(workspace / "base"), output_dir=str(sft_dir), epochs=1, batch_size=8, lr=1e-3, lora=lora, max_train_sessions=64))
    assert read_meta(str(sft_dir)) == {"base_model": str(workspace / "base"), "adapters": [str(sft_dir)]}
    assert not (sft_dir / "model.safetensors").exists()  # 只存适配器，不存整个模型

    rl_dir = workspace / "lora_grpo"
    cfg = base_cfg(
        workspace, mode="step", model=str(sft_dir), output_dir=str(rl_dir), iterations=2, batch_groups=4, group_size=3,
        lr=1e-3, kl_beta=0.05, minibatch_size=8, eval_every=2, lora=lora,
    )  # fmt: skip
    trainer = GRPOTrainer(cfg)
    assert trainer.uses_lora and trainer.ref_model is None  # 参考策略靠关闭适配器得到，不占额外内存
    trainer.train()
    assert read_meta(str(rl_dir))["adapters"] == [str(sft_dir), str(rl_dir)]

    # 重新加载整条适配器链，确认能正常生成
    device = torch.device("cpu")
    model, tokenizer, _ = load_policy(str(rl_dir), device)
    row = read_jsonl(workspace / "data/processed/sft_train.jsonl", 1)[0]
    completion = generate(model, tokenizer, [encode_prompt(tokenizer, with_system(row, "compact")[:2])], device, 8, 0.0)
    assert len(completion[0]) >= 1

    # 进阶 GRPO（DAPO 动态采样 + Clip-Higher + Dr.GRPO + 回合信用 + k3 KL + 梯度累积）冒烟
    dapo_dir = workspace / "lora_grpo_dapo"
    dapo_cfg = base_cfg(
        workspace, mode="traj", model=str(sft_dir), output_dir=str(dapo_dir), iterations=1, batch_groups=2, group_size=2,
        lr=1e-4, kl_beta=0.02, kl_type="k3", pack_trajectory=True, dynamic_sampling=True, max_resample_rounds=2,
        turn_credit=True, clip_eps=0.2, clip_eps_high=0.28, adv_norm="none", loss_agg="dr_grpo",
        minibatch_size=2, grad_accum_steps=2, eval_every=1, lora=lora, gradient_checkpointing=True,
    )  # fmt: skip
    GRPOTrainer(dapo_cfg).train()
    assert (dapo_dir / "val_summary.json").exists()

    # RFT / DPO / KTO(历史质检零采样) 全链路冒烟
    rft_dir = workspace / "lora_rft"
    train_rft(base_cfg(workspace, model=str(sft_dir), output_dir=str(rft_dir), rounds=1, rollouts_per_task=2, max_train_tasks=4, batch_size=2, lr=1e-4, lora=lora))
    assert (rft_dir / "val_summary.json").exists()

    dpo_dir = workspace / "lora_dpo"
    train_dpo(base_cfg(workspace, model=str(sft_dir), output_dir=str(dpo_dir), rounds=1, rollouts_per_task=2, max_train_tasks=4, min_margin=0.0, batch_size=2, lr=1e-4, sft_alpha=0.1, lora=lora))
    assert (dpo_dir / "val_summary.json").exists()

    kto_dir = workspace / "lora_kto"
    train_kto(base_cfg(workspace, model=str(sft_dir), output_dir=str(kto_dir), source="qa", max_samples=24, epochs=1, batch_size=4, grad_accum_steps=2, lr=1e-4, lora=lora))
    assert (kto_dir / "val_summary.json").exists()
    write_json(workspace / "done.json", {"ok": True})
