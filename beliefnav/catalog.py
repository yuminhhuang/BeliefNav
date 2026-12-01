import gzip
import json
from pathlib import Path
from .settings import dataset_path


class Catalog:
    def __init__(self, path=None):
        self.path = Path(path or dataset_path()).resolve()
        with gzip.open(self.path, "rt") as stream:
            data = json.load(stream)
        self.episodes = {str(ep["episode_id"]): ep for ep in data["episodes"]}
        if len(self.episodes) != len(data["episodes"]):
            raise ValueError("Duplicate episode IDs")

    def list(self, query=""):
        query = query.casefold().strip()
        rows = []
        for key, ep in self.episodes.items():
            instruction = ep["instruction"]["instruction_text"]
            scene = Path(ep["scene_id"]).stem
            if not query or query in (key + " " + scene + " " + instruction).casefold():
                rows.append(dict(episode_id=key, scene=scene, instruction=instruction))
        return sorted(
            rows,
            key=lambda r: (
                int(r["episode_id"]) if r["episode_id"].isdigit() else float("inf"),
                r["episode_id"],
            ),
        )

    def get(self, key):
        return self.episodes[str(key)]
