"""Copy a trained adapter without machine-specific base-model paths."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-inference-steps", type=int, default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    args = parser.parse_args()
    if args.num_inference_steps is not None and not 1 <= args.num_inference_steps <= 100:
        parser.error("num-inference-steps must be 1..100")
    if args.n_action_steps is not None and not 1 <= args.n_action_steps <= 50:
        parser.error("n-action-steps must be 1..50")
    checkpoint, output = args.checkpoint.resolve(strict=True), args.output_dir.resolve()
    if output.exists():
        parser.error("Choose a fresh output directory; previous models are preserved")
    adapter = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    original_base = Path(adapter["base_model_name_or_path"]).resolve(strict=True)
    base = (ROOT / "models/smolvla_base").resolve(strict=True)
    if original_base != base:
        parser.error(f"Expected this project's smolvla_base, got {original_base}")
    files = [path for path in checkpoint.iterdir()
             if path.is_file() and path.name not in ("train_config.json", "README.md")]
    required = {"adapter_config.json", "adapter_model.safetensors", "config.json",
                "policy_preprocessor.json", "policy_postprocessor.json"}
    if not required.issubset({path.name for path in files}):
        parser.error("Checkpoint lacks runtime model/processor files")
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config["pretrained_path"] = None
    overrides = {}
    if args.num_inference_steps is not None:
        overrides["num_steps"] = args.num_inference_steps
    if args.n_action_steps is not None:
        overrides["n_action_steps"] = args.n_action_steps
    config.update(overrides)
    if config["n_action_steps"] > config["chunk_size"]:
        parser.error("n-action-steps exceeds this checkpoint's chunk-size")
    output.mkdir(parents=True)
    for path in files:
        shutil.copy2(path, output / path.name)
    adapter["base_model_name_or_path"] = "models/smolvla_base"
    (output / "adapter_config.json").write_text(json.dumps(adapter, indent=2), encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    manifest = {
        "source_checkpoint": str(checkpoint), "base_path_relative_to_project_root": "models/smolvla_base",
        "base_model_sha256": {p.name: digest(p) for p in base.glob("*.safetensors")},
        "adapter_sha256": digest(output / "adapter_model.safetensors"),
        "source_adapter_sha256": digest(checkpoint / "adapter_model.safetensors"),
        "copied_runtime_file_sha256": {p.name: digest(output / p.name) for p in files},
        "target_hardware_tested": False,
        "inference_overrides": overrides,
        "note": "Run from project root; transfer base model, tokenizer/VLM HF cache and compatible code/runtime too.",
    }
    assert manifest["adapter_sha256"] == manifest["source_adapter_sha256"]
    (output / "migration_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# 本机训练适配器迁移副本\n\n"
        "权重和归一化参数保持原样，配置移除了本机绝对路径。若指定采样或动作执行步数，也已写入配置，"
        "见 migration_manifest.json 的 inference_overrides。请从项目根目录执行加载命令。\n\n"
        "该目录不是独立模型：目标机器还需要 `models/smolvla_base`、所用 tokenizer/VLM 的 Hugging Face 缓存、"
        "数据集元信息及相容的 LeRobot/PEFT/transformers 运行环境。可以随项目目录一起迁移。\n\n"
        "本机使用 LeRobot 0.6.1，现有 DCU 镜像使用 0.4.4。目标环境的加载兼容性、预测数值和成功率尚需实际验证。"
        "本机 CUDA 版 PyTorch 二进制不能直接作为 DCU 运行环境。\n\n"
        "来源及校验值见 `migration_manifest.json`，原始检查点未修改。\n", encoding="utf-8")
    print(f"Exported adapter: {output}")


if __name__ == "__main__":
    main()
