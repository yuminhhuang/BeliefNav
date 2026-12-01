from beliefnav.selection import choose_positive
from beliefnav import pipeline, stages


class Agent:
    select = staticmethod(choose_positive)
    name = "potential_best_fork_visual_r3"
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
        (question, state, groups) = pipeline.fork_inputs(bank, result)
        (question, state) = pipeline.advised_fork(branch, direction, question, state)
        answer = pipeline.ask_fork(models, branch, result, question, state, groups)
        pipeline.reassess(models, bank, branch, result, graphs, poses, answer)
        pipeline.base_channels(result, answer)
        return pipeline.complete(snapshot, result)


if __name__ == "__main__":
    from beliefnav.cli import run

    run(Agent())
