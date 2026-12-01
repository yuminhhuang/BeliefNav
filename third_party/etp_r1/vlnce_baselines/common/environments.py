from typing import Any, Dict, Optional, Tuple, List, Union
import math
import habitat
import numpy as np
from habitat import Config, Dataset
from habitat.core.simulator import Observations
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from habitat_extensions.utils import heading_from_quaternion
from scipy.spatial.transform import Rotation as R


def quat_from_heading(heading, elevation=0):
    array_h = np.array([0, heading, 0])
    array_e = np.array([0, elevation, 0])
    rotvec_h = R.from_rotvec(array_h)
    rotvec_e = R.from_rotvec(array_e)
    quat = (rotvec_h * rotvec_e).as_quat()
    return quat


def calculate_vp_rel_pos(p1, p2, base_heading=0, base_elevation=0):
    dx = p2[0] - p1[0]
    p2[1] - p1[1]
    dz = p2[2] - p1[2]
    xz_dist = max(np.sqrt(dx**2 + dz**2), 1e-08)
    heading = np.arcsin(np.clip(-dx / xz_dist, -1.0, 1.0))
    if p2[2] > p1[2]:
        heading = np.pi - heading
    heading -= base_heading
    while heading < 0:
        heading += 2 * np.pi
    heading = heading % (2 * np.pi)
    return (heading, xz_dist)


@baseline_registry.register_env(name="R1Env")
class VLNCEDaggerEnv(habitat.RLEnv):
    def __init__(self, config: Config, dataset: Optional[Dataset] = None):
        super().__init__(config.TASK_CONFIG, dataset)
        self.prev_episode_id = "something different"
        self.video_option = config.VIDEO_OPTION
        self.video_dir = config.VIDEO_DIR
        self.video_frames = []
        self.plan_frames = []

    def get_reward_range(self) -> Tuple[float, float]:
        return (0.0, 0.0)

    def get_reward(self, observations: Observations) -> float:
        return 0.0

    def get_done(self, observations: Observations) -> bool:
        return self._env.episode_over

    def get_info(self, observations: Observations) -> Dict[Any, Any]:
        return self.habitat_env.get_metrics()

    def get_metrics(self):
        return self.habitat_env.get_metrics()

    def get_pos_ori(self):
        agent_state = self._env.sim.get_agent_state()
        pos = agent_state.position
        ori = np.array([*agent_state.rotation.imag, agent_state.rotation.real])
        return (pos, ori)

    def get_observation_at(
        self,
        source_position: List[float],
        source_rotation: List[Union[int, np.float64]],
        keep_agent_at_new_pose: bool = False,
    ):
        obs = self._env.sim.get_observations_at(
            source_position, source_rotation, keep_agent_at_new_pose
        )
        obs.update(
            self._env.task.sensor_suite.get_observations(
                observations=obs, episode=self._env.current_episode, task=self._env.task
            )
        )
        return obs

    def current_dist_to_goal(self):
        position = self._env.sim.get_agent_state().position
        return self._env.sim.geodesic_distance(
            position, self._env.current_episode.goals[-1].position
        )

    def reset(self):
        observations = self._env.reset()
        return observations

    def wrap_act(self, act, vis_info):
        observations = None
        self._env.sim.step_without_obs(act)
        self._env._task.measurements.update_measures(
            episode=self._env.current_episode, action=act, task=self._env.task
        )
        return observations

    def turn(self, ang, vis_info):
        act_l = HabitatSimActions.TURN_LEFT
        act_r = HabitatSimActions.TURN_RIGHT
        uni_l = self._env.sim.get_agent(0).agent_config.action_space[act_l].actuation.amount
        ang_degree = math.degrees(ang)
        ang_degree = round(ang_degree / uni_l) * uni_l
        observations = None
        if 180 < ang_degree <= 360:
            ang_degree -= 360
        if ang_degree >= 0:
            turns = [act_l] * (ang_degree // uni_l)
        else:
            turns = [act_r] * (-ang_degree // uni_l)
        for turn in turns:
            observations = self.wrap_act(turn, vis_info)
        return observations

    def single_step_control(self, pos, tryout, vis_info):
        act_f = HabitatSimActions.MOVE_FORWARD
        uni_f = self._env.sim.get_agent(0).agent_config.action_space[act_f].actuation.amount
        agent_state = self._env.sim.get_agent_state()
        (ang, dis) = calculate_vp_rel_pos(
            agent_state.position, pos, heading_from_quaternion(agent_state.rotation)
        )
        self.turn(ang, vis_info)
        ksteps = int(dis // uni_f)
        for _ in range(ksteps):
            self.wrap_act(act_f, vis_info)

    def multi_step_control(self, path, tryout, vis_info):
        for vp, vp_pos in path:
            self.single_step_control(vp_pos, tryout, vis_info)

    def step(self, action, vis_info, *args, **kwargs):
        act = action["act"]
        if act == 4:
            self.multi_step_control(action["back_path"], action["tryout"], vis_info)
            agent_state = self._env.sim.get_agent_state()
            observations = self.get_observation_at(agent_state.position, agent_state.rotation)
            self.single_step_control(action["ghost_pos"], action["tryout"], vis_info)
            agent_state = self._env.sim.get_agent_state()
            observations = self.get_observation_at(agent_state.position, agent_state.rotation)
        elif act == 0:
            self.multi_step_control(action["back_path"], action["tryout"], vis_info)
            observations = self._env.step(act)
        else:
            raise NotImplementedError
        reward = self.get_reward(observations)
        done = self.get_done(observations)
        info = self.get_info(observations)
        return (observations, reward, done, info)
