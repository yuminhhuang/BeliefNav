from beliefnav.selection import choose_utility
import copy
from beliefnav import pipeline, stages
from beliefnav.core import scoring, robot, fork, state_runtime


class Agent:
    select = staticmethod(choose_utility)
    name = "qj_r3_fork_b_dynamic_reference_guard"
    definition = {
        "projection_base": "raw_projection",
        "observed_base": "raw_projection",
        "observed_fork": True,
        "s_modulation": "fork",
        "t_modulation": "fork",
        "fork_provider": "visual_jev",
        "observed_provider": "visual_jev",
        "missing_history": "compute",
        "observed_choice_mode": "without_none",
        "intermediate_backflow": False,
        "s_degree_prior": "uniform",
        "t_degree_prior": "uniform",
        "s_source_aggregation": "single_weight",
        "t_source_aggregation": "single_weight",
        "observed_task_context": "neutral_task",
        "backflow_direction": "time_reverse",
        "observed_mix": "average",
        "observed_memory_update": "latest",
        "backflow_scoring": "path",
        "observed_wording": "neutral_initial_evidence",
        "probabilistic_robot": "active",
        "qj_local_reliability": "gmm_disambiguation",
        "qj_gmm_context": "marked_rays",
        "qj_gmm_update": "full_posterior",
        "qj_fork_mode": "live_routes_raw_prior_point",
        "qj_fork_estimator": "dynamic_reference_guard",
    }
    direction_contract = {
        "provider": "visual_jev_stage",
        "stage_provider": "jev",
        "stage_use_mode": "advisory",
        "stage_focus_mode": "timeline_focus",
        "stage_choice_variant": "subtask_history",
    }

    def direction(self, models, branch, packet):
        return stages.advisory(models, branch, packet)

    def score(self, models, bank, branch, snapshot, pose, direction):
        if not any((n["kind"] == "frontier" and (not n.get("masked")) for n in snapshot["nodes"])):
            return None
        (result, graphs, poses) = pipeline.prepare(
            branch, snapshot, pose, direction, self.definition
        )
        previous = robot.begin(branch, result, direction)
        (question, state, groups) = pipeline.fork_inputs(bank, result)
        (question, state) = robot.fork_prompt(
            question, state, result["probabilistic_robot"], branch
        )
        raw = pipeline.ask_fork(models, branch, result, question, state, groups)
        fork.estimate(
            models,
            bank,
            branch,
            result,
            snapshot,
            scoring.fork_probabilities(raw, result["fork_candidate_steps"]),
            terminal=robot.native_stop(branch, result, snapshot),
        )
        answer = robot.fork_answer(result["probabilistic_robot"], result["fork_candidate_steps"])
        pipeline.reassess(models, bank, branch, result, graphs, poses, answer)
        pipeline.base_channels(result, raw)
        pipeline.disambiguate(models, bank, branch, result, graphs, poses, previous)
        belief = result["probabilistic_robot"]
        estimation = belief["fork_estimation"]
        if robot.native_stop(branch, result, snapshot):
            estimation["base_fork"] = copy.deepcopy(belief["fork"])
            estimation["state_estimation"] = dict(
                protocol=state_runtime.PROTOCOL,
                method="dynamic_reference_guard",
                label="Dynamic stage / yaw",
                decision_step=result["decision_step"],
                status="skipped_native_stop",
                new_api_calls=0,
            )
        else:
            models.check()
            models.progress("fork B · dynamic phase and yaw")
            (case, descriptors) = state_runtime.current_case(models, bank, branch, result, snapshot)
            state_runtime.apply(belief, case, descriptors, previous)
            robot.apply_scores(result)
        models.publish("joint_state", estimation["state_estimation"])
        pipeline.seal_robot(result)
        return pipeline.complete(snapshot, result)


if __name__ == "__main__":
    from beliefnav.cli import run

    run(Agent())
