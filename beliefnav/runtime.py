import copy, hashlib, io, json, math, os, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
from . import settings, selection as candidate_selection, attachments
from .common import ReviewPaused, history_indices
from .topology import capture_topology, finish_topology


class Runtime:
    def __init__(self, cache_dir, agent, models, gpu_device=0, dataset_path=None):
        import sys

        sys.path.insert(0, str(settings.ROOT / "third_party/etp_r1"))
        os.chdir(settings.ROOT)
        os.environ["ETPR1_CLIP_CHECKPOINT"] = str(settings.ROOT / "data/clip/ViT-B-32.pt")
        import torch
        from vlnce_baselines.config.default import get_config
        from .inference import InferencePolicy

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for navigation")
        self.torch = torch
        torch.set_num_threads(1)
        torch.cuda.set_device(gpu_device)
        torch.backends.cudnn.benchmark = False
        self.cache_dir = Path(cache_dir).resolve()
        cfg = get_config("configs/inference.yaml")
        cfg.defrost()
        cfg.local_rank = 0
        cfg.SIMULATOR_GPU_IDS = [gpu_device]
        cfg.TORCH_GPU_IDS = [gpu_device]
        cfg.TORCH_GPU_ID = gpu_device
        cfg.GPU_NUMBERS = 1
        cfg.NUM_ENVIRONMENTS = 1
        cfg.VIDEO_OPTION = []
        cfg.TASK_CONFIG.TASK.MEASUREMENTS = []
        cfg.TASK_CONFIG.DATASET.DATA_PATH = str(dataset_path or settings.dataset_path())
        cfg.TASK_CONFIG.DATASET.SCENES_DIR = str(
            settings.path("MP3D_SCENES", "data/scene_datasets")
        )
        cfg.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        cfg.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = gpu_device
        cfg.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING = True
        cfg.freeze()
        self.trainer = InferencePolicy(cfg)
        self.trainer._set_config()
        self.config = self.trainer.config
        self.trainer.envs = SimpleNamespace(num_envs=1)
        self.env = None
        self.episode_id = None
        self.active_key = None
        self.language_cache = {}
        self.model_loaded = False
        self.dataset = None
        (self.agent, self.models) = (agent, models)
        self.bank = None

    def restore(self, branch, progress):
        key = (branch["id"], len(branch["trace"]["high_level_trace"]))
        if self.active_key == key:
            return
        from vlnce_baselines.models.graph_utils import GraphMap

        progress("Load checkpoint and scene")
        self._open_episode(branch["episode_id"])
        self.gmap = attachments.make_graph(GraphMap, self.config.IL.loc_noise)
        self.trainer.gmaps = [self.gmap]
        self.previous = None
        with self.torch.inference_mode():
            for h, record in enumerate(branch["trace"]["high_level_trace"]):
                self._set_pose(record["position_before"], record["rotation_xyzw_before"])
                (current, _, _) = self._perceive(h, record)
                self.gmap.node_stop_scores[current] = record["stop_probability"]
                selected = record["selected_vp"]
                if (
                    selected not in self.gmap.ghost_aug_pos
                    or np.linalg.norm(
                        self.gmap.ghost_aug_pos[selected] - record["selected_position"]
                    )
                    > 0.01
                ):
                    raise RuntimeError("Restored graph differs from recorded execution")
                (_, self.previous) = self.gmap.front_to_ghost_dist(selected)
                self.gmap.delete_ghost(selected)
        if branch.get("next_pose"):
            self._set_pose(branch["next_pose"]["position"], branch["next_pose"]["rotation"])
        else:
            branch["next_pose"] = self._pose()
        self.active_key = key

    def invalidate(self):
        self.active_key = None

    def _open_episode(self, episode_id):
        import habitat
        from vlnce_baselines.common.environments import VLNCEDaggerEnv
        from habitat_baselines.common.obs_transformers import (
            get_active_obs_transforms,
            apply_obs_transforms_obs_space,
        )

        if self.env is not None and self.episode_id == episode_id:
            self.env.reset()
            return
        if self.env is not None:
            self.env.close()
            self.env = None
        if self.dataset is None:
            self.dataset = habitat.make_dataset(
                self.config.TASK_CONFIG.DATASET.TYPE, config=self.config.TASK_CONFIG.DATASET
            )
        matches = [ep for ep in self.dataset.episodes if str(ep.episode_id) == episode_id]
        if len(matches) != 1:
            raise ValueError(f"dataset episode {episode_id} not found uniquely")
        subset = copy.copy(self.dataset)
        subset.episodes = matches
        self.env = VLNCEDaggerEnv(self.config, dataset=subset)
        self.env.reset()
        self.episode_id = episode_id
        if not self.model_loaded:
            transforms = get_active_obs_transforms(self.config)
            self.trainer.obs_transforms = transforms
            space = apply_obs_transforms_obs_space(self.env.observation_space, transforms)
            self.trainer._initialize_policy(self.config, space, self.env.action_space)
            self.trainer.policy.eval()
            self.trainer.waypoint_predictor.eval()
            for parameter in self.trainer.policy.parameters():
                parameter.requires_grad_(False)
            self.model_loaded = True

    def _pose(self):
        (pos, rot) = self.env.get_pos_ori()
        return {
            "position": np.asarray(pos).tolist(),
            "rotation": np.asarray(rot).tolist(),
            "distance": float(self.env.current_dist_to_goal()),
        }

    def _set_pose(self, position, rotation):
        self.env._env.sim.set_agent_state(
            np.asarray(position, dtype=np.float32), rotation, reset_sensors=True
        )

    def _observations(self):
        (pos, rot) = self.env.get_pos_ori()
        return self.env.get_observation_at(pos, rot)

    def _perceive(self, step_index, recorded=None):
        from habitat_baselines.utils.common import batch_obs
        from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch
        from vlnce_baselines.models.utils import angle_feature_torch

        observations = self._observations()
        visual = {k: v for (k, v) in observations.items() if k != "instruction"}
        batch = apply_obs_transforms_batch(
            batch_obs([visual], self.trainer.device), self.trainer.obs_transforms
        )
        wp = self.trainer.policy.net(
            mode="waypoint", waypoint_predictor=self.trainer.waypoint_predictor, observations=batch
        )
        if recorded is not None:
            candidates = recorded["waypoint_candidates"]
            angles = [c["angle_radians"] for c in candidates]
            distances = [c["distance_meters"] for c in candidates]
            indexes = (
                np.rint((2 * math.pi - np.asarray(angles)) / (2 * math.pi) * 120).astype(int) % 120
            )
            img_indexes = (12 - (indexes + 5) // 10) % 12
            clockwise = self.torch.tensor(indexes, dtype=self.torch.float32) / 120 * 2 * math.pi
            wp.update(
                cand_angles=[angles],
                cand_distances=[distances],
                cand_img_idxes=[img_indexes],
                cand_rgb=[wp["pano_rgb"][0, img_indexes]],
                cand_depth=[wp["pano_depth"][0, img_indexes]],
                cand_angle_fts=[angle_feature_torch(clockwise)],
            )
        inputs = self.trainer._vp_feature_variable(wp)
        (pano, masks) = self.trainer.policy.net(mode="panorama", **inputs)
        average = (pano * masks.unsqueeze(2)).sum(1) / masks.sum(1, keepdim=True)
        (pos, rot) = self.env.get_pos_ori()
        (current, candidates, positions) = self.gmap.identify_node(
            pos, rot, wp["cand_angles"][0], wp["cand_distances"][0]
        )
        self._last_graph_observation = (
            pos.copy(),
            average[0],
            candidates,
            positions,
            pano[0][inputs["nav_types"][0] == 1],
        )
        self.gmap.update_graph(
            self.previous, step_index + 1, current, *self._last_graph_observation
        )
        if self.gmap.has_ghost_attachments:
            self.gmap.attach_cameras(step_index, rot, wp["cand_angles"][0], wp["cand_img_idxes"][0])
        return (current, wp, observations)

    def _language(self, instruction, original):
        key = (self.episode_id, instruction, instruction == original)
        if key in self.language_cache:
            return self.language_cache[key]
        tokens = list(self.env._env.current_episode.instruction.instruction_tokens)
        length = len(tokens)
        tokens = tokens[: self.config.IL.max_text_len]
        unpadded = len(tokens)
        tokens += [1] * (self.config.IL.max_text_len - unpadded)
        ids = self.torch.tensor([tokens], device=self.trainer.device)
        task = self.torch.tensor(
            [[1] * unpadded + [0] * (len(tokens) - unpadded)], device=self.trainer.device
        )
        mask = ids != 1
        embeddings = self.trainer.policy.net(
            mode="language", txt_ids=ids, txt_task_encoding=task, txt_masks=mask
        )
        result = (
            embeddings,
            mask,
            {
                "token_count": length,
                "used_tokens": unpadded,
                "truncated": length > len(tokens),
                "token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            },
        )
        if len(self.language_cache) >= 32:
            self.language_cache.pop(next(iter(self.language_cache)))
        self.language_cache[key] = result
        return result

    def _milestone_frames(self, branch):
        from habitat_baselines.utils.common import batch_obs
        from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch

        steps = branch["trace"]["high_level_trace"]
        directory = self.cache_dir / "branches" / branch["id"] / "review_frames"
        directory.mkdir(parents=True, exist_ok=True)
        current_pose = self._pose()
        frames = []
        indices = branch.get("_review_frame_indices", history_indices(len(steps)))
        if (
            not indices
            or indices != sorted(set(indices))
            or indices[-1] != len(steps)
            or any((type(i) != int or not 0 <= i <= len(steps) for i in indices))
        ):
            raise ReviewPaused(
                "Review inputs must be causal observations from the continuous policy history."
            )
        try:
            for index in indices:
                pose = (
                    branch["next_pose"]
                    if index == len(steps)
                    else {
                        "position": steps[index]["position_before"],
                        "rotation": steps[index]["rotation_xyzw_before"],
                    }
                )
                self._set_pose(pose["position"], pose["rotation"])
                observations = self._observations()
                visual = {k: v for (k, v) in observations.items() if k != "instruction"}
                batch = apply_obs_transforms_batch(
                    batch_obs([visual], self.trainer.device), self.trainer.obs_transforms
                )
                sensors = []
                for name in self.config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS:
                    sensor = getattr(self.config.TASK_CONFIG.SIMULATOR, name)
                    sensor_id = getattr(sensor, "UUID", name.replace("_SENSOR", "").lower())
                    if sensor_id in observations and (
                        sensor_id == "rgb" or sensor_id.startswith("rgb_")
                    ):
                        yaw = int(round(math.degrees(sensor.ORIENTATION[1]))) % 360
                        sensors.append((yaw, sensor_id))
                sensors.sort()
                if len(sensors) != 12:
                    raise ReviewPaused(
                        "Review requires RGB observations from 12 directions consistent with the navigation model."
                    )
                sheet = Image.new("RGB", (224 * 4, 244 * 3), color=(15, 18, 25))
                draw = ImageDraw.Draw(sheet)
                for k, (yaw, name) in enumerate(sensors):
                    tile = Image.fromarray(batch[name][0].cpu().numpy()[..., :3].astype(np.uint8))
                    if tile.size != (224, 224):
                        raise ReviewPaused(
                            "RGB preprocessing dimensions do not match the current navigation policy."
                        )
                    (x, y) = (k % 4 * 224, k // 4 * 244)
                    draw.text((x + 5, y + 4), f"H{index} | yaw +{yaw} deg", fill=(235, 241, 249))
                    sheet.paste(tile, (x, y + 20))
                buffer = io.BytesIO()
                sheet.save(buffer, format="JPEG", quality=88)
                encoded = buffer.getvalue()
                image_hash = hashlib.sha256(encoded).hexdigest()
                path = directory / f"H{index}_{image_hash[:20]}.jpg"
                path.write_bytes(encoded)
                frames.append(
                    {
                        "decision_step": index,
                        "path": str(path),
                        "url": f"/cache/branches/{branch['id']}/review_frames/{path.name}",
                        "sha256": image_hash,
                    }
                )
        finally:
            self._set_pose(current_pose["position"], current_pose["rotation"])
        return frames

    def direction_frames(self, branch):
        from habitat_baselines.common.obs_transformers import apply_obs_transforms_batch
        from habitat_baselines.utils.common import batch_obs
        from .frames import save_views

        history = self._milestone_frames(branch)
        observations = self._observations()
        visual = {k: v for (k, v) in observations.items() if k != "instruction"}
        batch = apply_obs_transforms_batch(
            batch_obs([visual], self.trainer.device), self.trainer.obs_transforms
        )
        sensors = []
        for name in self.config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS:
            sensor = getattr(self.config.TASK_CONFIG.SIMULATOR, name)
            sensor_id = getattr(sensor, "UUID", name.replace("_SENSOR", "").lower())
            if sensor_id in observations and (sensor_id == "rgb" or sensor_id.startswith("rgb_")):
                yaw = int(round(math.degrees(sensor.ORIENTATION[1]))) % 360
                sensors.append((yaw, sensor_id))
        sensors.sort()
        if [yaw for (yaw, _) in sensors] != list(range(0, 360, 30)):
            raise ReviewPaused(
                "Direction selection requires exactly 12 cameras corresponding to 0–330°."
            )
        images = [
            Image.fromarray(batch[name][0].cpu().numpy()[..., :3].astype(np.uint8))
            for (_, name) in sensors
        ]
        packet = save_views(self.cache_dir, branch, images, history)
        packet["stage_frames"] = history
        return packet

    def _frame(self, branch, step_index, suffix, observations):
        directory = self.cache_dir / "branches" / branch["id"] / "frames"
        directory.mkdir(parents=True, exist_ok=True)
        name = f"s{step_index:02d}_{suffix}_{time.time_ns()}.jpg"
        Image.fromarray(np.asarray(observations["rgb"])[..., :3].astype(np.uint8)).save(
            directory / name, quality=88
        )
        return f"/cache/branches/{branch['id']}/frames/{name}"

    def step(self, branch, publish, preview_only=False):
        started = time.monotonic()
        step_index = len(branch["trace"]["high_level_trace"])
        original = branch["trace"]["instruction"]
        (instruction, direction) = (original, branch["_direction"])
        with self.torch.inference_mode():
            (current, wp, observations) = self._perceive(step_index)
            pose = self._pose()
            (embeds, masks, token_info) = self._language(instruction, original)
            inputs = self.trainer._nav_gmap_variable(
                [current], [np.array(pose["position"])], [np.array(pose["rotation"])], 1
            )
            no_frontier = inputs.pop("no_vp_left")[0]
            out = self.trainer.policy.net(
                mode="navigation", txt_embeds=embeds, txt_masks=masks, **inputs
            )
            probabilities = self.torch.softmax(out["global_logits"], 1)[0].cpu().numpy()
            selected_index = int(np.argmax(probabilities))
            self.gmap.node_stop_scores[current] = float(probabilities[0])
            topology = capture_topology(
                self.gmap,
                inputs["gmap_vp_ids"][0],
                probabilities,
                current,
                selected_index,
                out["global_logits"][0].cpu().tolist(),
            )
            self.agent.score(self.models, self.bank, branch, topology, pose, direction)
            policy_index = selected_index
            chosen = self.agent.select(
                topology,
                step_index,
                budget_exhausted=step_index >= 14,
                no_frontier=bool(no_frontier),
            )
            candidate_selection.attach(topology, chosen)
            if preview_only:
                topology["phase"] = "preview"
                return {
                    "high_level_step": step_index,
                    "topology_snapshot": topology,
                    "waypoint_candidates": [
                        {"angle_radians": float(a), "distance_meters": float(d)}
                        for (a, d) in zip(wp["cand_angles"][0], wp["cand_distances"][0])
                    ],
                    "graph_node_count": len(self.gmap.node_pos),
                    "graph_frontier_count": len(self.gmap.ghost_pos),
                    "policy_argmax_index": policy_index,
                    "policy_argmax_probability": float(probabilities[policy_index]),
                    "stop_probability": float(probabilities[0]),
                    "top_policy_choices": [
                        {
                            "index": int(i),
                            "vp": inputs["gmap_vp_ids"][0][i],
                            "probability": float(probabilities[i]),
                        }
                        for i in np.argsort(-probabilities)[:5]
                    ],
                    "effective_instruction": instruction,
                    "tokenization": token_info,
                    "model_input_frame_url": self._frame(
                        branch, step_index, "preview", observations
                    ),
                    "direction_suffix": direction,
                    "candidate_preview": True,
                    "inference_seconds": time.monotonic() - started,
                }
            selection = chosen
            selected_index = selection["selected_index"]
            stop = selected_index == 0
            reason = selection["reason"]
            if stop:
                selected = max(self.gmap.node_stop_scores, key=self.gmap.node_stop_scores.get)
                position = self.gmap.node_pos[selected]
                back_path = [
                    (vp, self.gmap.node_pos[vp])
                    for vp in self.gmap.shortest_path[current][selected][1:]
                ]
                action = {
                    "act": 0,
                    "cur_vp": current,
                    "stop_vp": selected,
                    "stop_pos": position,
                    "back_path": back_path,
                    "tryout": False,
                }
            else:
                selected = inputs["gmap_vp_ids"][0][selected_index]
                position = self.gmap.ghost_aug_pos[selected].copy()
                (_, front) = self.gmap.front_to_ghost_dist(selected)
                back_path = [
                    (vp, self.gmap.node_pos[vp])
                    for vp in self.gmap.shortest_path[current][front][1:]
                ]
                action = {
                    "act": 4,
                    "cur_vp": current,
                    "front_vp": front,
                    "front_pos": self.gmap.node_pos[front],
                    "ghost_vp": selected,
                    "ghost_pos": position,
                    "back_path": back_path,
                    "tryout": False,
                }
                self.previous = front
                self.gmap.delete_ghost(selected)
            step = {
                "high_level_step": step_index,
                "position_before": pose["position"],
                "rotation_xyzw_before": pose["rotation"],
                "distance_to_goal_before": pose["distance"],
                "position_after": pose["position"],
                "distance_to_goal_after": pose["distance"],
                "waypoint_candidates": [
                    {"angle_radians": float(a), "distance_meters": float(d)}
                    for (a, d) in zip(wp["cand_angles"][0], wp["cand_distances"][0])
                ],
                "graph_node_count": len(self.gmap.node_pos),
                "graph_frontier_count": len(self.gmap.ghost_pos),
                "topology_snapshot": finish_topology(
                    topology, "stop" if stop else "navigate", selected, position, reason
                ),
                "policy_argmax_index": policy_index,
                "selected_vp": selected,
                "policy_argmax_probability": float(probabilities[policy_index]),
                "execution_policy_index": selected_index,
                "execution_probability": float(probabilities[selected_index]),
                "candidate_selection": selection,
                "selected_position": np.asarray(position).tolist(),
                "selected_probability": float(probabilities[policy_index]),
                "stop_probability": float(probabilities[0]),
                "top_policy_choices": [
                    {
                        "index": int(i),
                        "vp": inputs["gmap_vp_ids"][0][i],
                        "probability": float(probabilities[i]),
                    }
                    for i in np.argsort(-probabilities)[:5]
                ],
                "executed_action": "stop" if stop else "navigate",
                "termination_reason": reason,
                "backtrack_waypoints": len(back_path),
                "collisions_added": 0,
                "low_level_segment_positions": [pose["position"]],
                "low_level_segment_rotations": [pose["rotation"]],
                "low_level_segment_distances": [pose["distance"]],
                "low_level_actions": [],
                "effective_instruction": instruction,
                "instruction_edited": instruction != original,
                "instruction_source": "original_instruction",
                "yaw_intervention_degrees": 0,
                "tokenization": token_info,
                "inference_seconds": time.monotonic() - started,
                "model_input_frame_url": self._frame(branch, step_index, "input", observations),
            }
            if direction is not None:
                step["direction_suffix"] = direction
        latest_frame = step["model_input_frame_url"]
        publish(step, latest_frame)
        original_wrap = self.env.wrap_act
        last_capture = [0.0]

        def record_low_action(act, vis_info):
            nonlocal latest_frame
            result = original_wrap(act, vis_info)
            current_pose = self._pose()
            step["low_level_segment_positions"].append(current_pose["position"])
            step["low_level_segment_rotations"].append(current_pose["rotation"])
            step["low_level_segment_distances"].append(current_pose["distance"])
            step["low_level_actions"].append(int(act))
            step["position_after"] = current_pose["position"]
            step["distance_to_goal_after"] = current_pose["distance"]
            step["collisions_added"] += int(self.env._env.sim.previous_step_collided)
            if time.monotonic() - last_capture[0] >= 0.12:
                latest_frame = self._frame(
                    branch, step_index, f"low{len(step['low_level_actions'])}", self._observations()
                )
                last_capture[0] = time.monotonic()
                publish(step, latest_frame)
            return result

        self.env.wrap_act = record_low_action
        try:
            (_, _, done, _) = self.env.step(action=action, vis_info=None)
        finally:
            self.env.wrap_act = original_wrap
        after = self._pose()
        step["position_after"] = after["position"]
        step["distance_to_goal_after"] = after["distance"]
        step["rotation_xyzw_after"] = after["rotation"]
        step["execution_seconds"] = time.monotonic() - started - step["inference_seconds"]
        step["result_frame_url"] = self._frame(branch, step_index, "result", self._observations())
        publish(step, step["result_frame_url"])
        self.active_key = (branch["id"], step_index + 1)
        return (step, after, bool(done or stop))

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
