import numpy as np
from copy import deepcopy
import networkx as nx
from habitat.tasks.utils import cartesian_to_polar
from habitat.utils.geometry_utils import quaternion_rotate_vector, quaternion_from_coeff

MAX_DIST = 30
MAX_STEP = 10


def calc_position_distance(a, b):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    return dist


def calculate_vp_rel_pos_fts(a, b, base_heading=0, base_elevation=0, to_clock=False):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    xz_dist = max(np.sqrt(dx**2 + dz**2), 1e-08)
    xyz_dist = max(np.sqrt(dx**2 + dy**2 + dz**2), 1e-08)
    heading = np.arcsin(np.clip(-dx / xz_dist, -1.0, 1.0))
    if b[2] > a[2]:
        heading = np.pi - heading
    heading -= base_heading
    if to_clock:
        heading = 2 * np.pi - heading
    elevation = np.arcsin(np.clip(dz / xyz_dist, -1.0, 1.0))
    elevation -= base_elevation
    return (heading, elevation, xyz_dist)


def get_angle_fts(headings, elevations, angle_feat_size):
    ang_fts = [np.sin(headings), np.cos(headings), np.sin(elevations), np.cos(elevations)]
    ang_fts = np.vstack(ang_fts).transpose().astype(np.float32)
    num_repeats = angle_feat_size // 4
    if num_repeats > 1:
        ang_fts = np.concatenate([ang_fts] * num_repeats, 1)
    return ang_fts


def heading_from_quaternion(quat: np.array):
    quat = quaternion_from_coeff(quat)
    heading_vector = quaternion_rotate_vector(quat.inverse(), np.array([0, 0, -1]))
    phi = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
    return phi % (2 * np.pi)


def estimate_cand_pos(pos, ori, ang, dis):
    cand_num = len(ang)
    cand_pos = np.zeros([cand_num, 3])
    ang = np.array(ang)
    dis = np.array(dis)
    ang = (heading_from_quaternion(ori) + ang) % (2 * np.pi)
    cand_pos[:, 0] = pos[0] - dis * np.sin(ang)
    cand_pos[:, 1] = pos[1]
    cand_pos[:, 2] = pos[2] - dis * np.cos(ang)
    return cand_pos


class GraphMap(object):
    def __init__(self, loc_noise):
        self.graph_nx = nx.Graph()
        self.node_pos = {}
        self.node_embeds = {}
        self.node_stepId = {}
        self.ghost_cnt = 0
        self.ghost_pos = {}
        self.ghost_mean_pos = {}
        self.ghost_embeds = {}
        self.ghost_fronts = {}
        self.loc_noise = loc_noise
        self.shortest_path = None
        self.shortest_dist = None
        self.node_stop_scores = {}

    def _localize(self, qpos, kpos_dict):
        min_dis = 10000
        min_vp = None
        for kvp, kpos in kpos_dict.items():
            dis = ((qpos - kpos) ** 2).sum() ** 0.5
            if dis < min_dis:
                min_dis = dis
                min_vp = kvp
        min_vp = None if min_dis > self.loc_noise else min_vp
        return min_vp

    def identify_node(self, cur_pos, cur_ori, cand_ang, cand_dis):
        cur_vp = str(len(self.node_pos))
        cand_vp = [f"{cur_vp}_{str(i)}" for i in range(len(cand_ang))]
        cand_pos = [p for p in estimate_cand_pos(cur_pos, cur_ori, cand_ang, cand_dis)]
        return (cur_vp, cand_vp, cand_pos)

    def delete_ghost(self, vp):
        self.ghost_pos.pop(vp)
        self.ghost_mean_pos.pop(vp)
        self.ghost_embeds.pop(vp)
        self.ghost_fronts.pop(vp)

    def update_graph(
        self, prev_vp, step_id, cur_vp, cur_pos, cur_embeds, cand_vp, cand_pos, cand_embeds
    ):
        self.graph_nx.add_node(cur_vp)
        if prev_vp is not None:
            prev_pos = self.node_pos[prev_vp]
            dis = calc_position_distance(prev_pos, cur_pos)
            self.graph_nx.add_edge(prev_vp, cur_vp, weight=dis)
        self.node_pos[cur_vp] = cur_pos
        self.node_embeds[cur_vp] = cur_embeds
        self.node_stepId[cur_vp] = step_id
        for i, (cvp, cpos, cembeds) in enumerate(zip(cand_vp, cand_pos, cand_embeds)):
            localized_nvp = self._localize(cpos, self.node_pos)
            if localized_nvp is not None:
                dis = calc_position_distance(cur_pos, self.node_pos[localized_nvp])
                self.graph_nx.add_edge(cur_vp, localized_nvp, weight=dis)
            else:
                localized_gvp = self._localize(cpos, self.ghost_mean_pos)
                if localized_gvp is None:
                    gvp = f"g{str(self.ghost_cnt)}"
                    self.ghost_cnt += 1
                    self.ghost_pos[gvp] = [cpos]
                    self.ghost_mean_pos[gvp] = cpos
                    self.ghost_embeds[gvp] = [cembeds, 1]
                    self.ghost_fronts[gvp] = [cur_vp]
                else:
                    gvp = localized_gvp
                    self.ghost_pos[gvp].append(cpos)
                    self.ghost_mean_pos[gvp] = np.mean(self.ghost_pos[gvp], axis=0)
                    self.ghost_embeds[gvp][0] = self.ghost_embeds[gvp][0] + cembeds
                    self.ghost_embeds[gvp][1] += 1
                    self.ghost_fronts[gvp].append(cur_vp)
        self.ghost_aug_pos = deepcopy(self.ghost_mean_pos)
        self.shortest_path = dict(nx.all_pairs_dijkstra_path(self.graph_nx))
        self.shortest_dist = dict(nx.all_pairs_dijkstra_path_length(self.graph_nx))

    def front_to_ghost_dist(self, ghost_vp):
        min_dis = 10000
        min_front = None
        for front_vp in self.ghost_fronts[ghost_vp]:
            dis = calc_position_distance(self.node_pos[front_vp], self.ghost_aug_pos[ghost_vp])
            if dis < min_dis:
                min_dis = dis
                min_front = front_vp
        return (min_dis, min_front)

    def get_node_embeds(self, vp):
        if not vp.startswith("g"):
            return self.node_embeds[vp]
        else:
            return self.ghost_embeds[vp][0] / self.ghost_embeds[vp][1]

    def get_pos_fts(self, cur_vp, cur_pos, cur_ori, gmap_vp_ids):
        (rel_angles, rel_dists) = ([], [])
        for vp in gmap_vp_ids:
            if vp is None:
                rel_angles.append([0, 0])
                rel_dists.append([0, 0, 0])
            elif vp.startswith("g"):
                base_heading = heading_from_quaternion(cur_ori)
                base_elevation = 0
                vp_pos = self.ghost_aug_pos[vp]
                (rel_heading, rel_elevation, rel_dist) = calculate_vp_rel_pos_fts(
                    cur_pos, vp_pos, base_heading, base_elevation, to_clock=True
                )
                rel_angles.append([rel_heading, rel_elevation])
                (front_dis, front_vp) = self.front_to_ghost_dist(vp)
                shortest_dist = self.shortest_dist[cur_vp][front_vp] + front_dis
                shortest_step = len(self.shortest_path[cur_vp][front_vp]) + 1
                rel_dists.append(
                    [rel_dist / MAX_DIST, shortest_dist / MAX_DIST, shortest_step / MAX_STEP]
                )
            else:
                base_heading = heading_from_quaternion(cur_ori)
                base_elevation = 0
                vp_pos = self.node_pos[vp]
                (rel_heading, rel_elevation, rel_dist) = calculate_vp_rel_pos_fts(
                    cur_pos, vp_pos, base_heading, base_elevation, to_clock=True
                )
                rel_angles.append([rel_heading, rel_elevation])
                shortest_dist = self.shortest_dist[cur_vp][vp]
                shortest_step = len(self.shortest_path[cur_vp][vp])
                rel_dists.append(
                    [rel_dist / MAX_DIST, shortest_dist / MAX_DIST, shortest_step / MAX_STEP]
                )
        rel_angles = np.array(rel_angles).astype(np.float32)
        rel_dists = np.array(rel_dists).astype(np.float32)
        rel_ang_fts = get_angle_fts(rel_angles[:, 0], rel_angles[:, 1], angle_feat_size=4)
        return np.concatenate([rel_ang_fts, rel_dists], 1)
