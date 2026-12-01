import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "data/ddppo-models/gibson-2plus-resnet50.pth",
    "data/wp_pred/check_cwp_bestdist_hfov90",
    "data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth",
    "pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt",
    "data/clip/ViT-B-32.pt",
]


def main():
    for name in FILES:
        if not (ROOT / name).is_file():
            raise SystemExit("Missing public asset: " + name)
    dataset = Path(
        os.environ.get(
            "R2R_DATASET",
            ROOT / "data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz",
        )
    )
    with gzip.open(dataset, "rt") as f:
        episodes = json.load(f)["episodes"]
    scenes = Path(os.environ.get("MP3D_SCENES", ROOT / "data/scene_datasets"))
    missing = []
    for name in sorted({e["scene_id"] for e in episodes}):
        relative = name.split("data/scene_datasets/")[-1]
        if not (scenes / relative).is_file():
            missing.append(relative)
    if missing:
        raise SystemExit("Missing Matterport3D scenes: " + ", ".join(missing))
    print(str(len(episodes)) + " episodes; all required public navigation assets found.")


if __name__ == "__main__":
    main()
