"""Run a matched clean/fault LoRA pilot, with logs and an honest local report."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--policy-path", type=Path, default=ROOT / "models/smolvla_base")
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--decay-learning-rate", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--n-action-steps", type=int, default=10)
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--fault-probability", type=float, default=0.5)
    args = p.parse_args()
    if args.steps < 2 or args.batch_size < 1 or not 2 <= args.episodes <= 20 or args.episodes % 2:
        p.error("steps >= 2, batch size > 0 and an even episode count in 2..20 are required")
    if not 1 <= args.max_steps <= 500:
        p.error("max-steps must be 1..500")
    if args.num_workers < 0 or args.lora_r <= 0 or args.learning_rate <= 0:
        p.error("workers must be nonnegative; rank and learning rate must be positive")
    if not 0 <= args.decay_learning_rate <= args.learning_rate:
        p.error("decay learning rate must be between zero and learning rate")
    if not 1 <= args.n_action_steps <= 50:
        p.error("n-action-steps must be 1..50")
    if args.chunk_size is not None and not args.n_action_steps <= args.chunk_size <= 50:
        p.error("chunk-size must be between n-action-steps and 50")
    if args.num_inference_steps is not None and not 1 <= args.num_inference_steps <= 100:
        p.error("num-inference-steps must be 1..100")
    if not 0 < args.fault_probability <= 1:
        p.error("fault-probability must be in (0, 1]")
    output = args.output_dir.resolve()
    if output.exists():
        p.error("Output already exists; use a fresh directory to preserve previous experiments")
    output.mkdir(parents=True)
    source = output / "source"
    source.mkdir()
    for name in ("fault_training.py", "train_fault_lora.py", "eval_libero_faults.py", "run_local_pilot.py"):
        shutil.copy2(ROOT / "scripts" / name, source / name)
    state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
             "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
             "source_sha256": {name: hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                               for name in ("fault_training.py", "train_fault_lora.py", "eval_libero_faults.py", "run_local_pilot.py")},
             "stages": []}
    def save_state():
        (output / "experiment.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    def run_stage(name, command):
        for filename, expected in state["source_sha256"].items():
            if hashlib.sha256((ROOT / "scripts" / filename).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Source changed during matched experiment: {filename}")
        stage = {"name": name, "argv": command, "status": "running"}
        state["stages"].append(stage)
        save_state()
        print(f"[pilot] {name} started; log: {output / (name + '.log')}", flush=True)
        started = time.monotonic()
        with (output / (name + ".log")).open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, stdout=log, stderr=subprocess.STDOUT)
        stage.update(returncode=process.returncode, elapsed_seconds=time.monotonic() - started,
                     status="completed" if process.returncode == 0 else "failed")
        save_state()
        if process.returncode:
            raise RuntimeError(f"Stage {name} failed; see its log")
        print(f"[pilot] {name} completed in {stage['elapsed_seconds']:.0f}s", flush=True)
    save_state()
    try:
        for name, probability in (("clean", 0), ("fault", args.fault_probability)):
            command = [sys.executable, "-u", str(ROOT / "scripts/train_fault_lora.py"),
                "--output-dir", str(output / name), "--steps", str(args.steps), "--batch-size", str(args.batch_size),
                "--policy-path", str(args.policy_path), "--learning-rate", str(args.learning_rate),
                "--decay-learning-rate", str(args.decay_learning_rate), "--num-workers", str(args.num_workers),
                "--lora-r", str(args.lora_r),
                "--precision", args.precision, "--n-action-steps", str(args.n_action_steps),
                "--seed", str(args.seed), "--fault-probability", str(probability)]
            if args.chunk_size is not None:
                command.extend(["--chunk-size", str(args.chunk_size)])
            if args.num_inference_steps is not None:
                command.extend(["--num-inference-steps", str(args.num_inference_steps)])
            run_stage(name + "_train", command)
        for name in ("clean", "fault"):
            checkpoint = output / name / "checkpoints" / f"{args.steps:06d}" / "pretrained_model"
            command = [sys.executable, "-u", str(ROOT / "scripts/eval_libero_faults.py"),
                "--policy.path", str(checkpoint), "--scenario", "all", "--episodes", str(args.episodes),
                "--max-steps", str(args.max_steps), "--seed", str(args.seed),
                "--n-action-steps", str(args.n_action_steps),
                "--out", str(output / (name + "_eval.json")), "--record-dir", str(output / (name + "_videos"))]
            if args.num_inference_steps is not None:
                command.extend(["--num-inference-steps", str(args.num_inference_steps)])
            run_stage(name + "_eval", command)
        reports = {name: json.loads((output / (name + "_eval.json")).read_text(encoding="utf-8")) for name in ("clean", "fault")}
        delta = reports["fault"]["score"] - reports["clean"]["score"]
        state.update(status="completed", scores={name: result["score"] for name, result in reports.items()}, score_difference=delta)
        lines = ["# 本机故障鲁棒性 LoRA 对照实验", "",
                 f"每个模型训练 {args.steps} 步，batch={args.batch_size}，seed={args.seed}，仅使用 task_index=2 的官方轨迹。",
                 f"相同起点：`{args.policy_path}`；峰值学习率 {args.learning_rate:g}，末端 {args.decay_learning_rate:g}。",
                 f"故障模型：{1-args.fault_probability:.0%} 正常观测，其余均分主/腕相机黑屏和同一轨迹首帧冻结；动作、状态、语言不变。",
                 f"训练精度{args.precision}；执行间隔{args.n_action_steps}；预测长度和采样次数见各检查点配置。", "",
                 f"每模型评测 3 场景 × {args.episodes} 回合，每回合最多 {args.max_steps} 步。",
                 ("本地完整协议结果；这些状态用于开发比较，不能视为目标DCU的正式比赛成绩。" if args.episodes == 20 and args.max_steps == 500 else
                  "本地小样本结果不能视为正式比赛成绩，也不足以确认优化有效。"), "",
                 "| 模型 | 正常成功率 | 主相机故障成功率 | 腕部故障成功率 | 加权分数估计 |",
                 "|---|---:|---:|---:|---:|"]
        for name, label in (("clean", "普通 LoRA"), ("fault", "故障增强 LoRA")):
            r = reports[name]
            sr = r["summary"]
            lines.append(f"| {label} | {sr['clean']:.1%} | {sr['image']:.1%} | {sr['image2']:.1%} | {r['score']:.1f} |")
        lines += ["", "| 模型 | 主相机黑屏 | 主相机冻结 | 腕部黑屏 | 腕部冻结 |", "|---|---:|---:|---:|---:|"]
        for name, label in (("clean", "普通 LoRA"), ("fault", "故障增强 LoRA")):
            modes = reports[name]["by_fault_mode"]
            cells = [f"{modes[camera][mode]['successes']}/{modes[camera][mode]['episodes']}"
                     for camera in ("image", "image2") for mode in ("zero", "freeze")]
            lines.append("| " + " | ".join([label, *cells]) + " |")
        lines += ["", f"故障增强相对普通 LoRA 的分数差：{delta:+.1f}。",
                  "首轮预算较小。若成功率仍低，需先提高无故障任务能力，再调整故障训练比例和训练步数；不能仅凭训练 loss 判断机器人操作改善。",
                  "正式协议：3×20 回合、最多 500 步、seed=42；故障场景前 10 回合黑屏，后 10 回合首帧冻结。",
                  "最终海光 DCU 的运行兼容性、数值差异和性能需要在目标硬件上验证。", "",
                  "模型目录 clean/ 和 fault/；训练日志 *_train.log；逐回合结果 *_eval.json；源代码摘要和命令见 experiment.json。"]
        (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[pilot] finished; score difference {delta:+.1f}; report: {output / 'report.md'}", flush=True)
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        save_state()


if __name__ == "__main__":
    main()
