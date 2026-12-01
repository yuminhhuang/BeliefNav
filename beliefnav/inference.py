from copy import deepcopy
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from vlnce_baselines.common.ops import pad_tensors_wgrad, gen_seq_masks
from vlnce_baselines.models.graph_utils import MAX_DIST
from vlnce_baselines.utils import get_camera_orientations12


class InferencePolicy:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda", config.TORCH_GPU_ID)
        self.max_len = 15

    def _initialize_policy(self, config, observation_space, action_space):
        from vlnce_baselines.models.R1Policy import R1Policy
        from vlnce_baselines.waypoint_pred.TRM_net import BinaryDistPredictor_TRM

        self.policy = R1Policy.from_config(config, observation_space, action_space).to(self.device)
        self.waypoint_predictor = BinaryDistPredictor_TRM(device=self.device)
        state = torch.load(
            "data/wp_pred/check_cwp_bestdist_hfov90", map_location="cpu", weights_only=False
        )
        self.waypoint_predictor.load_state_dict(state["predictor"]["state_dict"])
        self.waypoint_predictor.to(self.device).requires_grad_(False)
        ckpt = torch.load(config.IL.ckpt_to_load, map_location="cpu", weights_only=False)
        self.policy.net = torch.nn.DataParallel(
            self.policy.net, device_ids=[self.device], output_device=self.device
        )
        report = self.policy.load_state_dict(ckpt["state_dict"], strict=False)
        if report.missing_keys or report.unexpected_keys:
            raise RuntimeError("Checkpoint mismatch: " + str(report))
        self.policy.net = self.policy.net.module
        self.waypoint_predictor = torch.nn.DataParallel(
            self.waypoint_predictor, device_ids=[self.device], output_device=self.device
        )
        self.policy.requires_grad_(False)

    def _set_config(self):
        self.split = self.config.TASK_CONFIG.DATASET.SPLIT
        self.config.defrost()
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        self.config.SIMULATOR_GPU_IDS = self.config.SIMULATOR_GPU_IDS[self.config.local_rank]
        resize_config = self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES
        crop_config = self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS
        task_config = self.config.TASK_CONFIG
        camera_orientations = get_camera_orientations12()
        for sensor_type in ["RGB", "DEPTH"]:
            resizer_size = dict(resize_config)[sensor_type.lower()]
            cropper_size = dict(crop_config)[sensor_type.lower()]
            sensor = getattr(task_config.SIMULATOR, f"{sensor_type}_SENSOR")
            for action, orient in camera_orientations.items():
                camera_template = f"{sensor_type}_{action}"
                camera_config = deepcopy(sensor)
                camera_config.ORIENTATION = camera_orientations[action]
                camera_config.UUID = camera_template.lower()
                setattr(task_config.SIMULATOR, camera_template, camera_config)
                task_config.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
                resize_config.append((camera_template.lower(), resizer_size))
                crop_config.append((camera_template.lower(), cropper_size))
        self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES = resize_config
        self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS = crop_config
        self.config.TASK_CONFIG = task_config
        self.config.SENSORS = task_config.SIMULATOR.AGENT_0.SENSORS
        self.config.freeze()
        self.world_size = self.config.GPU_NUMBERS
        self.local_rank = self.config.local_rank
        self.batch_size = self.config.IL.batch_size
        torch.cuda.set_device(self.device)

    def _vp_feature_variable(self, obs):
        (batch_rgb_fts, batch_dep_fts, batch_loc_fts) = ([], [], [])
        (batch_nav_types, batch_view_lens) = ([], [])
        for i in range(self.envs.num_envs):
            (rgb_fts, dep_fts, loc_fts, nav_types) = ([], [], [], [])
            cand_idxes = np.zeros(12, dtype=bool)
            cand_idxes[obs["cand_img_idxes"][i]] = True
            rgb_fts.append(obs["cand_rgb"][i])
            dep_fts.append(obs["cand_depth"][i])
            loc_fts.append(obs["cand_angle_fts"][i])
            nav_types += [1] * len(obs["cand_angles"][i])
            rgb_fts.append(obs["pano_rgb"][i][~cand_idxes])
            dep_fts.append(obs["pano_depth"][i][~cand_idxes])
            loc_fts.append(obs["pano_angle_fts"][~cand_idxes])
            nav_types += [0] * (12 - np.sum(cand_idxes))
            batch_rgb_fts.append(torch.cat(rgb_fts, dim=0))
            batch_dep_fts.append(torch.cat(dep_fts, dim=0))
            batch_loc_fts.append(torch.cat(loc_fts, dim=0))
            batch_nav_types.append(torch.LongTensor(nav_types))
            batch_view_lens.append(len(nav_types))
        batch_rgb_fts = pad_tensors_wgrad(batch_rgb_fts)
        batch_dep_fts = pad_tensors_wgrad(batch_dep_fts)
        batch_loc_fts = pad_tensors_wgrad(batch_loc_fts).cuda()
        batch_nav_types = pad_sequence(batch_nav_types, batch_first=True).cuda()
        batch_view_lens = torch.LongTensor(batch_view_lens).cuda()
        return {
            "rgb_fts": batch_rgb_fts,
            "dep_fts": batch_dep_fts,
            "loc_fts": batch_loc_fts,
            "nav_types": batch_nav_types,
            "view_lens": batch_view_lens,
        }

    def _nav_gmap_variable(self, cur_vp, cur_pos, cur_ori, task_type):
        (batch_gmap_vp_ids, batch_gmap_step_ids, batch_gmap_lens) = ([], [], [])
        (batch_gmap_img_fts, batch_gmap_pos_fts) = ([], [])
        (batch_gmap_pair_dists, batch_gmap_visited_masks) = ([], [])
        batch_no_vp_left = []
        batch_gmap_task_embeddings = []
        for i, gmap in enumerate(self.gmaps):
            node_vp_ids = list(gmap.node_pos.keys())
            ghost_vp_ids = list(gmap.ghost_pos.keys())
            if len(ghost_vp_ids) == 0:
                batch_no_vp_left.append(True)
            else:
                batch_no_vp_left.append(False)
            gmap_vp_ids = [None] + node_vp_ids + ghost_vp_ids
            gmap_step_ids = (
                [0] + [gmap.node_stepId[vp] for vp in node_vp_ids] + [0] * len(ghost_vp_ids)
            )
            gmap_visited_masks = [0] + [1] * len(node_vp_ids) + [0] * len(ghost_vp_ids)
            gmap_img_fts = [gmap.get_node_embeds(vp) for vp in node_vp_ids] + [
                gmap.get_node_embeds(vp) for vp in ghost_vp_ids
            ]
            gmap_img_fts = torch.stack([torch.zeros_like(gmap_img_fts[0])] + gmap_img_fts, dim=0)
            gmap_pos_fts = gmap.get_pos_fts(cur_vp[i], cur_pos[i], cur_ori[i], gmap_vp_ids)
            gmap_pair_dists = np.zeros((len(gmap_vp_ids), len(gmap_vp_ids)), dtype=np.float32)
            for j in range(1, len(gmap_vp_ids)):
                for k in range(j + 1, len(gmap_vp_ids)):
                    vp1 = gmap_vp_ids[j]
                    vp2 = gmap_vp_ids[k]
                    if not vp1.startswith("g") and (not vp2.startswith("g")):
                        dist = gmap.shortest_dist[vp1][vp2]
                    elif not vp1.startswith("g") and vp2.startswith("g"):
                        (front_dis2, front_vp2) = gmap.front_to_ghost_dist(vp2)
                        dist = gmap.shortest_dist[vp1][front_vp2] + front_dis2
                    elif vp1.startswith("g") and vp2.startswith("g"):
                        (front_dis1, front_vp1) = gmap.front_to_ghost_dist(vp1)
                        (front_dis2, front_vp2) = gmap.front_to_ghost_dist(vp2)
                        dist = front_dis1 + gmap.shortest_dist[front_vp1][front_vp2] + front_dis2
                    else:
                        raise NotImplementedError
                    gmap_pair_dists[j, k] = gmap_pair_dists[k, j] = dist / MAX_DIST
            batch_gmap_vp_ids.append(gmap_vp_ids)
            gmap_step_ids_tensor = torch.LongTensor(gmap_step_ids)
            batch_gmap_step_ids.append(gmap_step_ids_tensor)
            batch_gmap_task_embeddings.append(torch.full_like(gmap_step_ids_tensor, task_type))
            batch_gmap_lens.append(len(gmap_vp_ids))
            batch_gmap_img_fts.append(gmap_img_fts)
            batch_gmap_pos_fts.append(torch.from_numpy(gmap_pos_fts))
            batch_gmap_pair_dists.append(torch.from_numpy(gmap_pair_dists))
            batch_gmap_visited_masks.append(torch.BoolTensor(gmap_visited_masks))
        batch_gmap_step_ids = pad_sequence(batch_gmap_step_ids, batch_first=True).cuda()
        batch_gmap_task_embeddings = pad_sequence(
            batch_gmap_task_embeddings, batch_first=True
        ).cuda()
        batch_gmap_img_fts = pad_tensors_wgrad(batch_gmap_img_fts)
        batch_gmap_pos_fts = pad_tensors_wgrad(batch_gmap_pos_fts).cuda()
        batch_gmap_lens = torch.LongTensor(batch_gmap_lens)
        batch_gmap_masks = gen_seq_masks(batch_gmap_lens).cuda()
        batch_gmap_visited_masks = pad_sequence(batch_gmap_visited_masks, batch_first=True).cuda()
        bs = self.envs.num_envs
        max_gmap_len = max(batch_gmap_lens)
        gmap_pair_dists = torch.zeros(bs, max_gmap_len, max_gmap_len).float()
        for i in range(bs):
            gmap_pair_dists[i, : batch_gmap_lens[i], : batch_gmap_lens[i]] = batch_gmap_pair_dists[
                i
            ]
        gmap_pair_dists = gmap_pair_dists.cuda()
        return {
            "gmap_vp_ids": batch_gmap_vp_ids,
            "gmap_step_ids": batch_gmap_step_ids,
            "gmap_img_fts": batch_gmap_img_fts,
            "gmap_pos_fts": batch_gmap_pos_fts,
            "gmap_masks": batch_gmap_masks,
            "gmap_visited_masks": batch_gmap_visited_masks,
            "gmap_pair_dists": gmap_pair_dists,
            "no_vp_left": batch_no_vp_left,
            "gmap_task_embeddings": batch_gmap_task_embeddings,
        }
