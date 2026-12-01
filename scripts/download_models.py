import subprocess
import json
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    (
        "Qwen/Qwen3-VL-4B-Instruct",
        "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "Qwen3-VL-4B-Instruct",
    ),
    (
        "guanxuyu/visual-jev-4b-answer-sft",
        "7a3f1bb0d8f7bfbbd8514d968ab7de3518849c8d",
        "visual-jev-4b-answer-sft",
    ),
    (
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "Qwen2.5-VL-3B-Instruct",
    ),
]


def main():
    (ROOT / "models").mkdir(exist_ok=True)
    repo = ROOT / "models/Visual-Jev"
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/guanxuyu-sv/Visual-Jev.git", str(repo)], check=True
        )
    subprocess.run(
        ["git", "-C", str(repo), "checkout", "a392eaedfa41adae348f9767b55c0f54b3a13b57"], check=True
    )
    for model, revision, directory in MODELS:
        destination = ROOT / "models" / directory
        snapshot_download(repo_id=model, revision=revision, local_dir=destination)
        files = [
            dict(path=str(file.relative_to(destination)), size=file.stat().st_size)
            for file in sorted(destination.rglob("*"))
            if file.is_file()
            and ".cache" not in file.relative_to(destination).parts
            and file.name != "download_manifest.json"
        ]
        (destination / "download_manifest.json").write_text(
            json.dumps(dict(repo=model, revision=revision, files=files), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
