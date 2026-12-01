import argparse
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beliefnav.catalog import Catalog
from beliefnav.prompts import split_instruction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--episode", default="7")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    cache = ROOT / "validation/artifacts" / ("old-nav" if args.legacy else "new-nav")
    cache.mkdir(parents=True, exist_ok=True)
    catalog = Catalog()
    ep = catalog.get(args.episode)
    task = ep["instruction"]["instruction_text"]
    with gzip.open(args.reference / args.episode / "state.json.gz", "rt") as stream:
        frozen = json.load(stream)
    branch = dict(
        id="probe",
        episode_id=args.episode,
        trace=dict(instruction=task, high_level_trace=[]),
        intervention=dict(
            instruction=task,
            direction_suffix=dict(
                provider="visual_jev_stage", subinstructions=split_instruction(task)
            ),
        ),
        next_pose=dict(position=ep["start_position"], rotation=ep["start_rotation"]),
        ghost_observation_protocol="merged-ghost-observation-attachments-v1",
    )
    if args.legacy:
        source = (args.legacy / "ETP-R1").resolve()
        sys.path.insert(0, str(source))
        sys.path.insert(0, str(source / "failure_viewer"))
        os.chdir(source)
        from intervention_runtime import InterventionRuntime

        runtime = InterventionRuntime(cache)
    else:
        from beliefnav.runtime import Runtime
        from beliefnav.agent import Agent
        from beliefnav.models import Models

        runtime = Runtime(cache, Agent(), Models(cache))
    import numpy as np

    records = []
    try:
        runtime.restore(branch, lambda text: None)
        for h in range(args.steps):
            with runtime.torch.inference_mode():
                packet = runtime.direction_frames(branch)
                (current, wp, observations) = runtime._perceive(h)
                pose = runtime._pose()
                (embeddings, masks, token_info) = runtime._language(task, task)
                inputs = runtime.trainer._nav_gmap_variable(
                    [current], [np.array(pose["position"])], [np.array(pose["rotation"])], 1
                )
                inputs.pop("no_vp_left")
                out = runtime.trainer.policy.net(
                    mode="navigation", txt_embeds=embeddings, txt_masks=masks, **inputs
                )
                probabilities = runtime.torch.softmax(out["global_logits"], 1)[0].cpu().numpy()
                runtime.gmap.node_stop_scores[current] = float(probabilities[0])
                selected = frozen["trace"]["high_level_trace"][h]["selected_vp"]
                position = runtime.gmap.ghost_aug_pos[selected].copy()
                (_, front) = runtime.gmap.front_to_ghost_dist(selected)
                back_path = [
                    (vp, runtime.gmap.node_pos[vp])
                    for vp in runtime.gmap.shortest_path[current][front][1:]
                ]
                action = dict(
                    act=4,
                    cur_vp=current,
                    front_vp=front,
                    front_pos=runtime.gmap.node_pos[front],
                    ghost_vp=selected,
                    ghost_pos=position,
                    back_path=back_path,
                    tryout=False,
                )
                record = dict(
                    high_level_step=h,
                    position_before=pose["position"],
                    rotation_xyzw_before=pose["rotation"],
                    current_vp=current,
                    vp_ids=inputs["gmap_vp_ids"][0],
                    probabilities=probabilities.tolist(),
                    waypoint_candidates=[
                        dict(angle_radians=float(a), distance_meters=float(d))
                        for (a, d) in zip(wp["cand_angles"][0], wp["cand_distances"][0])
                    ],
                    camera_hashes=[f["sha256"] for f in packet["views"]],
                    panorama_hashes=[f["sha256"] for f in packet["stage_frames"]],
                    selected_vp=selected,
                    selected_position=position.tolist(),
                    low_level_actions=[],
                    low_level_segment_positions=[pose["position"]],
                    low_level_segment_rotations=[pose["rotation"]],
                    tokenization=token_info,
                )
                runtime.gmap.delete_ghost(selected)
                runtime.previous = front
            wrap = runtime.env.wrap_act

            def record_action(act, vis_info):
                result = wrap(act, vis_info)
                p = runtime._pose()
                record["low_level_actions"].append(int(act))
                record["low_level_segment_positions"].append(p["position"])
                record["low_level_segment_rotations"].append(p["rotation"])
                return result

            runtime.env.wrap_act = record_action
            runtime.env.step(action=action, vis_info=None)
            runtime.env.wrap_act = wrap
            after = runtime._pose()
            record.update(position_after=after["position"], rotation_xyzw_after=after["rotation"])
            branch["trace"]["high_level_trace"].append(record)
            branch["next_pose"] = after
            records.append(record)
            print("Navigation probe", args.episode, h, flush=True)
    finally:
        runtime.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    main()
