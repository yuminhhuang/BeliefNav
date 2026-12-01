import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def path(name, default):
    return Path(os.environ.get(name, str(ROOT / default))).expanduser().resolve()


def visual_config():
    return dict(
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        adapter_id="guanxuyu/visual-jev-4b-answer-sft",
        adapter_revision="7a3f1bb0d8f7bfbbd8514d968ab7de3518849c8d",
        repository=str(path("VISUAL_JEV_REPOSITORY", "models/Visual-Jev")),
        model_dir=str(path("VISUAL_JEV_MODEL", "models/Qwen3-VL-4B-Instruct")),
        adapter_dir=str(path("VISUAL_JEV_ADAPTER", "models/visual-jev-4b-answer-sft")),
        python=os.environ.get("VISUAL_JEV_PYTHON", str(ROOT / ".venv-visual/bin/python")),
        dependencies=os.environ.get("VISUAL_JEV_DEPENDENCIES", ""),
        device="cuda:0",
        cpu_threads=2,
        min_free_gpu_gib=11,
        max_pixels=200704,
        execution_path="prefix_share_batch",
    )


def qwen_config():
    return dict(
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
        model_dir=str(path("QWEN_MODEL", "models/Qwen2.5-VL-3B-Instruct")),
        python=os.environ.get("QWEN_PYTHON", str(ROOT / ".venv-qwen/bin/python")),
        dependencies=os.environ.get("QWEN_DEPENDENCIES", ""),
        device="cuda:0",
        cpu_threads=2,
        min_free_gpu_gib=10,
        max_pixels=401408,
        max_new_tokens=384,
        max_description_chars=12000,
    )


def dataset_path():
    return path(
        "R2R_DATASET",
        "data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz",
    )


def validate_model_files(family, cfg):
    import json

    checkpoints = [(cfg["model_dir"], cfg["model_id"], cfg["revision"])]
    if family == "visual":
        checkpoints.append((cfg["adapter_dir"], cfg["adapter_id"], cfg["adapter_revision"]))
    for directory, model, revision in checkpoints:
        root = Path(directory)
        manifest = root / "download_manifest.json"
        if not manifest.is_file():
            raise RuntimeError("Run scripts/download_models.py to prepare " + model)
        record = json.loads(manifest.read_text())
        if record.get("repo") != model or record.get("revision") != revision:
            raise RuntimeError("Checkpoint does not match the fixed public revision: " + model)
        for item in record["files"]:
            file = root / item["path"]
            if not file.is_file() or file.stat().st_size != item["size"]:
                raise RuntimeError("Incomplete checkpoint: " + model)
