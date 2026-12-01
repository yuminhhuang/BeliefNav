from typing import Any
import math
import numpy as np
import random
from habitat.core.embodied_task import SimulatorTaskAction
from habitat.core.registry import registry
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from habitat.tasks.utils import cartesian_to_polar
from habitat.utils.geometry_utils import quaternion_rotate_vector


@registry.register_task_action
class MoveHighToLowAction(SimulatorTaskAction):
    def cal_heading(agent_state):
        heading_vector = quaternion_rotate_vector(
            agent_state.rotation.inverse(), np.array([0, 0, -1])
        )
        heading = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
        return math.degrees(heading)

    def turn(self, angle):
        left_action = HabitatSimActions.TURN_LEFT
        right_action = HabitatSimActions.TURN_RIGHT
        turn_unit = self._sim.get_agent(0).agent_config.action_space[left_action].actuation.amount
        angle = round(angle / turn_unit) * turn_unit
        if 180 < angle <= 360:
            angle -= 360
        if angle >= 0:
            turn_actions = [left_action] * (angle // turn_unit)
        else:
            turn_actions = [right_action] * (-angle // turn_unit)
        for turn_action in turn_actions:
            self._sim.step_without_obs(turn_action)

    def step(self, *args: Any, angle: float, distance: float, niu1niu: bool = False, **kwargs: Any):
        if not niu1niu:
            init_state = self._sim.get_agent_state()
            forward_action = HabitatSimActions.MOVE_FORWARD
            init_forward = (
                self._sim.get_agent(0).agent_config.action_space[forward_action].actuation.amount
            )
            theta = np.arctan2(init_state.rotation.imag[1], init_state.rotation.real) + angle / 2
            rotation = np.quaternion(np.cos(theta), 0, np.sin(theta), 0)
            self._sim.set_agent_state(init_state.position, rotation)
            ksteps = int(distance // init_forward)
            for k in range(ksteps):
                if k == ksteps - 1:
                    output = self._sim.step(forward_action)
                else:
                    self._sim.step_without_obs(forward_action)
            return output
        elif niu1niu:
            positions = []
            collisions = []
            forward_action = HabitatSimActions.MOVE_FORWARD
            left_action = HabitatSimActions.TURN_LEFT
            right_action = HabitatSimActions.TURN_RIGHT
            foward_unit = (
                self._sim.get_agent(0).agent_config.action_space[forward_action].actuation.amount
            )
            angle = math.degrees(angle)
            self.turn(angle)
            forward_step = int(distance // foward_unit)
            for k in range(forward_step):
                if k == forward_step - 1:
                    output = self._sim.step(forward_action)
                    positions.append(self._sim.get_agent_state().position)
                    collisions.append(self._sim.previous_step_collided)
                    break
                else:
                    self._sim.step_without_obs(forward_action)
                    positions.append(self._sim.get_agent_state().position)
                    collisions.append(self._sim.previous_step_collided)
                    if self._sim.previous_step_collided:
                        output = self._sim.step(forward_action)
                        break
            forward_step = forward_step - len(collisions)
            if forward_step > 0:
                init_try_angle = random.choice([90, 270])
                self.turn(init_try_angle)
                if init_try_angle == 90:
                    turn_seqs = [
                        {"head_turns": [], "tail_turns": [right_action] * 3},
                        {"head_turns": [right_action], "tail_turns": [right_action] * 2},
                        {"head_turns": [right_action], "tail_turns": [right_action]},
                        {"head_turns": [right_action] * 2, "tail_turns": [left_action]},
                        {"head_turns": [right_action], "tail_turns": [left_action] * 2},
                        {"head_turns": [right_action], "tail_turns": [left_action] * 3},
                    ]
                elif init_try_angle == 270:
                    turn_seqs = [
                        {"head_turns": [], "tail_turns": [left_action] * 3},
                        {"head_turns": [left_action], "tail_turns": [left_action] * 2},
                        {"head_turns": [left_action], "tail_turns": [left_action]},
                        {"head_turns": [left_action] * 2, "tail_turns": [right_action]},
                        {"head_turns": [left_action], "tail_turns": [right_action] * 2},
                        {"head_turns": [left_action], "tail_turns": [right_action] * 3},
                    ]
                for turn_seq in turn_seqs:
                    for turn in turn_seq["head_turns"]:
                        self._sim.step_without_obs(turn)
                    prev_position = self._sim.get_agent_state().position
                    self._sim.step_without_obs(forward_action)
                    post_posiiton = self._sim.get_agent_state().position
                    if list(prev_position) != list(post_posiiton):
                        positions.append(self._sim.get_agent_state().position)
                        collisions.append(self._sim.previous_step_collided)
                        for turn in turn_seq["tail_turns"]:
                            self._sim.step_without_obs(turn)
                        for k in range(forward_step):
                            if k == forward_step - 1:
                                output = self._sim.step(forward_action)
                                positions.append(self._sim.get_agent_state().position)
                                collisions.append(self._sim.previous_step_collided)
                            else:
                                self._sim.step_without_obs(forward_action)
                                positions.append(self._sim.get_agent_state().position)
                                collisions.append(self._sim.previous_step_collided)
                                if self._sim.previous_step_collided:
                                    output = self._sim.step(forward_action)
                                    break
                        break
            return output
