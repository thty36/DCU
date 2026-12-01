"""Serial clean-task training and complete 20-state checkpoint selection."""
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


class StopBetweenStages(Exception):
    pass


def read_clean_result(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    meta = result["metadata"]
    expected = {"episodes_per_scenario": 20, "max_steps": 500, "policy_seed": 42,
                "suite": "libero_10", "task_id": 9, "control_mode": "relative",
                "init_state_ids": list(range(20))}
    if not result["complete"] or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Not a complete matching clean20 result: {path}")
    outcomes = result["per_episode"]["clean"]
    details = result["episode_details"]["clean"]
    if len(outcomes) != 20 or any(type(v) is not bool for v in outcomes):
        raise ValueError("Expected 20 boolean outcomes")
    if [v["init_state_id"] for v in details] != list(range(20)):
        raise ValueError("Expected all 20 distinct official initial states in order")
    if [v["success"] for v in details] != outcomes:
        raise ValueError("Outcomes disagree with per-episode details")
    # Replanning and integration counts are policy settings, not restrictions
    # on the competition's initial states, time limit or success predicate.
    horizon = meta["chunk_size"]
    interval = meta["n_action_steps"]
    integration = meta.get("num_inference_steps", 10)
    if (type(horizon) is not int or type(interval) is not int or type(integration) is not int
            or not 1 <= interval <= horizon <= 50 or not 1 <= integration <= 100):
        raise ValueError("Invalid prediction horizon, execution interval or integration count")
    checkpoint = Path(meta["policy_path"]).resolve(strict=True)
    adapter_sha256 = hashlib.sha256((checkpoint / "adapter_model.safetensors").read_bytes()).hexdigest()
    if meta.get("adapter_sha256") is not None and meta["adapter_sha256"] != adapter_sha256:
        raise ValueError("Adapter changed since evaluation")
    from adapter_selection_result import validate_adapter_selection
    adapter_selection = validate_adapter_selection(meta)
    return {"report": str(path.resolve()), "checkpoint": str(checkpoint),
            "successes": sum(outcomes), "episodes": 20,
            "num_inference_steps": meta.get("num_inference_steps", 10),
            "n_action_steps": meta["n_action_steps"], "chunk_size": meta["chunk_size"],
            "action_sampling": meta.get("action_sampling"), "camera_health": meta.get("camera_health"),
            "grasp_recovery": meta.get("grasp_recovery"), "gripper_hysteresis": meta.get("gripper_hysteresis"),
            "adapter_sha256": adapter_sha256, "adapter_selection": adapter_selection,
            "grasp_phase_feedback": meta.get("grasp_phase_feedback")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True,
                        help="JSON list of {report, total_training_updates} for completed clean20 runs")
    parser.add_argument("--target-successes", type=int, default=20)
    parser.add_argument("--round-steps", type=int, default=4000)
    parser.add_argument("--checkpoint-interval", type=int, default=2000)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--decay-learning-rate", type=float, default=5e-5)
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--n-action-steps", type=int, default=10)
    parser.add_argument("--num-inference-steps", type=int, default=None,
                        help="defaults to the selected parent's evaluated integration count")
    parser.add_argument("--stop-file", type=Path, default=None,
                        help="finish the active GPU stage, then stop before starting another")
    parser.add_argument("--training-parent-report", type=Path, default=None,
                        help="start continuation from this baseline entry while preserving the best scored model")
    args = parser.parse_args()
    if not 1 <= args.target_successes <= 20 or args.max_rounds < 1 or args.batch_size <= 0 or args.num_workers < 0:
        parser.error("target must be 1..20; max-rounds and batch-size must be positive")
    if args.checkpoint_interval <= 0 or args.round_steps % args.checkpoint_interval:
        parser.error("round-steps must be a positive multiple of checkpoint-interval")
    if args.round_steps <= 0 or not 0 < args.decay_learning_rate <= args.learning_rate:
        parser.error("steps and learning rates must be positive; decay must not exceed peak")
    if not 1 <= args.n_action_steps <= args.chunk_size <= 50:
        parser.error("execution interval must be positive and no greater than chunk-size <= 50")
    if args.num_inference_steps is not None and not 1 <= args.num_inference_steps <= 100:
        parser.error("num-inference-steps must be 1..100")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("Use a fresh output directory; previous experiments are preserved")
    baselines = []
    for item in json.loads(args.baselines.read_text(encoding="utf-8")):
        record = read_clean_result(Path(item["report"]))
        record["total_training_updates"] = item["total_training_updates"]
        record["kind"] = "baseline"
        baselines.append(record)
    if not baselines:
        parser.error("At least one complete baseline is required")
    initial_parent = max(baselines, key=lambda v: (v["successes"], -v["num_inference_steps"],
                                                  -v["total_training_updates"]))
    if args.training_parent_report is not None:
        matches = [v for v in baselines if Path(v["report"]) == args.training_parent_report.resolve()]
        if not matches:
            parser.error("training-parent-report must be present in the baseline list")
        initial_parent = matches[0]
    output.mkdir(parents=True)
    source = output / "source"
    source.mkdir()
    files = ("improve_clean_baseline.py", "train_fault_lora.py", "fault_training.py",
             "eval_libero_faults.py", "camera_health_policy.py", "action_sampling_policy.py", "grasp_recovery.py", "gripper_hysteresis.py", "export_local_adapter.py")
    for name in files:
        shutil.copy2(ROOT / "scripts" / name, source / name)
    state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
             "target_successes": args.target_successes, "episodes": 20,
             "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
             "source_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in files},
             "candidates": baselines, "stages": [],
             "selection_note": "Rank by successes, then fewer integration steps, then fewer training updates. Repeated selection on states 0..19; not a held-out estimate.",
             "optimizer_note": "Each continuation loads adapter weights and resets optimizer/scheduler.",
             "lineage_note": "Continue the latest fully trained endpoint each round; preserve the highest scored model independently.",
             "training_cursor": dict(initial_parent),
             "training_note": "Only task_index=2, original labels, both cameras normal; GPU stages run serially."}

    def best():
        return max(state["candidates"], key=lambda v: (v["successes"], -v["num_inference_steps"],
                                                      -v["total_training_updates"]))

    def save():
        state["selected"] = best()
        temporary = output / "experiment.json.tmp"
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(output / "experiment.json")
        lines = ["# 正常视觉成功率优化", "", f"目标：同一赛题初始状态 0..19，至少 {args.target_successes}/20 成功。",
                 "每回合最多 500 步，seed=42，双相机正常；各模型的执行间隔和采样步数见下表。", "",
                 "| 检查点累计更新步数 | 预测长度 | 执行间隔 | 采样步数 | 成功数 | 正常视觉成功率 | 结果文件 |", "|---:|---:|---:|---:|---:|---:|---|"]
        for candidate in state["candidates"]:
            lines.append(f"| {candidate['total_training_updates']} | {candidate['chunk_size']} | {candidate['n_action_steps']} | {candidate['num_inference_steps']} | {candidate['successes']}/20 | "
                         f"{candidate['successes']/20:.0%} | {candidate['report']} |")
        lines += ["", f"当前状态：{state['status']}。当前最佳：{best()['successes']}/20。",
                  "这些状态用于反复选择检查点，结果不能代替独立泛化测试，也不是三场景比赛总分。",
                  "只使用官方 task_index=2 原始轨迹；未注入相机故障，未修改动作、状态或语言标签。",
                  "各轮加载父检查点权重，重新初始化优化器和学习率调度；完整命令、来源及哈希见 experiment.json。",
                  "本机训练结果，DCU 环境兼容性和成功率尚待目标硬件验证。"]
        (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(name, command):
        if args.stop_file is not None and args.stop_file.exists():
            raise StopBetweenStages(f"Stop file found: {args.stop_file.resolve()}")
        for filename, expected in state["source_sha256"].items():
            if hashlib.sha256((ROOT / "scripts" / filename).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Source changed during experiment: {filename}")
        stage = {"name": name, "argv": command, "status": "running"}
        state["stages"].append(stage)
        save()
        print(f"[clean] {name} started; log: {output / (name + '.log')}", flush=True)
        started = time.monotonic()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        with (output / (name + ".log")).open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        stage.update(status="completed" if process.returncode == 0 else "failed",
                     returncode=process.returncode, elapsed_seconds=time.monotonic() - started)
        save()
        if process.returncode:
            raise RuntimeError(f"{name} failed; see its log")
        print(f"[clean] {name} completed in {stage['elapsed_seconds']:.0f}s", flush=True)

    save()
    try:
        for index in range(1, args.max_rounds + 1):
            if best()["successes"] >= args.target_successes:
                break
            parent = dict(state["training_cursor"])
            integration_steps = args.num_inference_steps or parent["num_inference_steps"]
            directory = output / f"round_{index:02d}"
            run(f"round_{index:02d}_train", [sys.executable, "-u", str(ROOT / "scripts/train_fault_lora.py"),
                "--output-dir", str(directory), "--policy-path", parent["checkpoint"],
                "--steps", str(args.round_steps), "--save-freq", str(args.checkpoint_interval),
                "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers), "--lora-r", "64",
                "--chunk-size", str(args.chunk_size),
                "--num-inference-steps", str(integration_steps),
                "--precision", args.precision,
                "--fault-probability", "0", "--seed", "42", "--n-action-steps", str(args.n_action_steps),
                "--learning-rate", str(args.learning_rate), "--decay-learning-rate", str(args.decay_learning_rate)])
            for step in range(args.checkpoint_interval, args.round_steps + 1, args.checkpoint_interval):
                checkpoint = directory / "checkpoints" / f"{step:06d}" / "pretrained_model"
                name = f"round_{index:02d}_step{step}_clean20"
                report = output / (name + ".json")
                run(name, [sys.executable, "-u", str(ROOT / "scripts/eval_libero_faults.py"),
                    "--policy.path", str(checkpoint), "--scenario", "clean", "--episodes", "20",
                    "--max-steps", "500", "--seed", "42", "--out", str(report),
                    "--n-action-steps", str(args.n_action_steps),
                    "--num-inference-steps", str(integration_steps),
                    "--record-dir", str(output / (name + "_videos"))])
                candidate = read_clean_result(report)
                candidate.update(total_training_updates=parent["total_training_updates"] + step,
                                 parent_checkpoint=parent["checkpoint"], kind="continuation")
                state["candidates"].append(candidate)
                if step == args.round_steps:
                    state["training_cursor"] = dict(candidate)
                save()
                print(f"[clean] candidate {candidate['successes']}/20; best {best()['successes']}/20", flush=True)
                if best()["successes"] >= args.target_successes:
                    break
        state["status"] = "target_reached" if best()["successes"] >= args.target_successes else "needs_more_work"
    except StopBetweenStages as exc:
        state.update(status="stopped_for_reconfiguration", stop_reason=str(exc))
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        save()
    print(f"[clean] {state['status']}: {best()['successes']}/20; {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
