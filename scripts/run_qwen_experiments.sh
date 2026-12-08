#!/usr/bin/env bash
# GPU 一键跑完 Qwen2.5-1.5B-Instruct 完整对照实验矩阵：
#   Zero-shot -> SFT -> KTO(历史质检零采样) -> RFT -> DPO -> GRPO -> GRPO(DAPO/Dr.GRPO/回合信用)
# 并在标准测试集、组合泛化集、口语改写集和 pass^4 上评测 + 配对显著性检验 + 失败归因。
set -euo pipefail

export PYTHONPATH=src
DATA_DIR="${DATA_DIR:-data/v2}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
REPORT_DIR="${REPORT_DIR:-outputs/reports/qwen}"

mkdir -p "$REPORT_DIR"

echo "=== 0. 检查/生成数据集 $DATA_DIR ==="
if [ ! -f "$DATA_DIR/processed/sft_train.jsonl" ]; then
  python3 -m broker_rl gen-data --out "$DATA_DIR" \
    --sessions 6000 --train-tasks 3000 --val-tasks 200 --test-tasks 400 \
    --holdout-combos --unseen-test-tasks 150 --paraphrase-test-tasks 150 --redline-per-category 50
  python3 -m broker_rl build-data --data "$DATA_DIR"
fi

echo "=== 1. Zero-shot 基线 ==="
python3 -m broker_rl eval --model "$BASE_MODEL" --tasks "$DATA_DIR/tasks/test.jsonl" \
  --prompt-style full --max-new-tokens 256 --batch-size 16 --out "$REPORT_DIR/zeroshot_test"

echo "=== 2. SFT 冷启动 ==="
python3 -m broker_rl sft --config configs/qwen/sft.yaml

echo "=== 3. 历史质检 KTO（零在线采样） ==="
python3 -m broker_rl kto --config configs/qwen/kto_qa.yaml

echo "=== 4. RFT（同预算准在线基线） ==="
python3 -m broker_rl rft --config configs/qwen/rft.yaml

echo "=== 5. 多轮迭代 DPO ==="
python3 -m broker_rl dpo --config configs/qwen/dpo.yaml

echo "=== 6. 多轮 GRPO（标准 k3 + 整局拼接） ==="
python3 -m broker_rl grpo --config configs/qwen/grpo_traj.yaml

echo "=== 7. 多轮 GRPO-DAPO（动态采样 + Clip-Higher + Dr.GRPO + 回合信用） ==="
python3 -m broker_rl grpo --config configs/qwen/grpo_traj_dapo.yaml

echo "=== 8. 全测试集评测（标准 / 组合泛化 / 口语改写 / pass^4） ==="
for name in sft kto_qa rft dpo grpo_traj grpo_traj_dapo; do
  MODEL_PATH="outputs/qwen/$name"
  python3 -m broker_rl eval --model "$MODEL_PATH" --tasks "$DATA_DIR/tasks/test.jsonl" \
    --prompt-style full --max-new-tokens 256 --batch-size 16 --out "$REPORT_DIR/${name}_test"
  python3 -m broker_rl eval --model "$MODEL_PATH" --tasks "$DATA_DIR/tasks/test_unseen_combos.jsonl" \
    --prompt-style full --max-new-tokens 256 --batch-size 16 --out "$REPORT_DIR/${name}_unseen"
  python3 -m broker_rl eval --model "$MODEL_PATH" --tasks "$DATA_DIR/tasks/test_paraphrase.jsonl" \
    --prompt-style full --max-new-tokens 256 --batch-size 16 --out "$REPORT_DIR/${name}_paraphrase"
  python3 -m broker_rl eval --model "$MODEL_PATH" --tasks "$DATA_DIR/tasks/test_redline.jsonl" \
    --prompt-style full --max-new-tokens 256 --batch-size 16 --out "$REPORT_DIR/${name}_redline"
  python3 -m broker_rl eval --model "$MODEL_PATH" --tasks "$DATA_DIR/tasks/test.jsonl" \
    --prompt-style full --max-new-tokens 256 --batch-size 16 --trials 4 --temperature 0.7 \
    --out "$REPORT_DIR/${name}_pass4"
  python3 -m broker_rl attribute --episodes "$REPORT_DIR/${name}_test/episodes.jsonl" \
    --out "$REPORT_DIR/${name}_attribution.json"
done

echo "=== 9. 配对统计显著性检验（vs SFT & vs RFT） ==="
python3 scripts/compare_evals.py "$REPORT_DIR/sft_test" "$REPORT_DIR/grpo_traj_dapo_test"
python3 scripts/compare_evals.py "$REPORT_DIR/rft_test" "$REPORT_DIR/grpo_traj_dapo_test"
python3 scripts/compare_evals.py "$REPORT_DIR/sft_test" "$REPORT_DIR/kto_qa_test"
echo "全部实验完成！报告位于 $REPORT_DIR"
