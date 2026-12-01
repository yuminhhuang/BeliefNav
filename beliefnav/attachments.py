import copy
import numpy as np
from .common import ReviewPaused

PROTOCOL = "merged-ghost-observation-attachments-v1"


def is_snapshot(snapshot):
    return (snapshot.get("ghost_attachments") or {}).get("protocol") == PROTOCOL


def make_graph(base, *args):
    class AttachedGraph(base):
        def __init__(self, *values):
            super().__init__(*values)
            self.has_ghost_attachments = True
            self.ghost_attachment_records = {}
            self.attachment_index = {}
            self._attachment_assignment = None

        def _localize(self, position, positions):
            result = super()._localize(position, positions)
            tracking = self._attachment_assignment
            if tracking is not None:
                if positions is self.node_pos:
                    tracking["index"] += 1
                elif positions is self.ghost_mean_pos:
                    tracking["ghosts"][tracking["index"]] = (
                        result if result is not None else f"g{self.ghost_cnt}"
                    )
            return result

        def update_graph(
            self, prev_vp, step_id, cur_vp, cur_pos, cur_embeds, cand_vp, cand_pos, cand_embeds
        ):
            tracking = {"index": -1, "ghosts": {}}
            self._attachment_assignment = tracking
            try:
                super().update_graph(
                    prev_vp, step_id, cur_vp, cur_pos, cur_embeds, cand_vp, cand_pos, cand_embeds
                )
            finally:
                self._attachment_assignment = None
            for i, ghost in tracking["ghosts"].items():
                key = (step_id - 1, i)
                if key in self.attachment_index:
                    raise ValueError("A waypoint observation was attached twice")
                record = {
                    "ghost_id": ghost,
                    "source_step": step_id - 1,
                    "source_vp": cur_vp,
                    "waypoint_index": i,
                    "position_at_observation": np.asarray(cand_pos[i]).tolist(),
                }
                self.ghost_attachment_records.setdefault(ghost, []).append(record)
                self.attachment_index[key] = ghost

        def attach_cameras(self, h, rotation, angles, camera_indices):
            for i, (angle, camera) in enumerate(zip(angles, camera_indices)):
                ghost = self.attachment_index.get((h, i))
                if ghost is None:
                    continue
                record = next(
                    (
                        r
                        for r in self.ghost_attachment_records[ghost]
                        if (r["source_step"], r["waypoint_index"]) == (h, i)
                    )
                )
                record.update(
                    camera_id=str(int(camera) + 1),
                    yaw_index=int(camera),
                    waypoint_angle_radians=float(angle),
                    source_rotation=np.asarray(rotation).tolist(),
                )

        def attachments(self, ghost):
            return copy.deepcopy(self.ghost_attachment_records.get(ghost, []))

    return AttachedGraph(*args)


def views_at(snapshot, h, ghost_ids):
    if not is_snapshot(snapshot):
        raise ReviewPaused(
            "The current graph lacks observation attachments for natively merged ghosts; create a new branch."
        )
    nodes = {n["vp"]: n for n in snapshot["nodes"] if n["kind"] == "frontier"}
    views = {}
    for ghost in ghost_ids:
        records = [
            r
            for r in nodes.get(ghost, {}).get("observation_attachments", [])
            if r["source_step"] == h
        ]
        if not records:
            raise ReviewPaused(
                f"{ghost} at H{h} lacks an actual observation attachment; its camera cannot be inferred from the mean position."
            )
        for r in records:
            yaw = r.get("yaw_index")
            if type(yaw) is not int or not 0 <= yaw < 12 or r.get("camera_id") != str(yaw + 1):
                raise ReviewPaused(f"{ghost} at H{h} lacks a verified original camera ID.")
            entry = views.setdefault(
                yaw,
                {
                    "camera_id": str(yaw + 1),
                    "yaw_index": yaw,
                    "source_step": h,
                    "ghost_ids": [],
                    "attachments": [],
                },
            )
            if ghost not in entry["ghost_ids"]:
                entry["ghost_ids"].append(ghost)
            entry["attachments"].append(copy.deepcopy(r))
    return [views[yaw] for yaw in sorted(views)]
