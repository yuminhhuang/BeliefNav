# Fixed implementation and ablation entry points

The web interface and `python -m beliefnav.agent EPISODE_ID` use only the final algorithm. The four ablations have separate Agents and entry points, each with an explicit call sequence. They do not pass ablation parameters into the final Agent. Shared projection, probability operations, observation handling, and continuous control use common functions.

| Order | Original web preset | Standalone entry point | Main change from the preceding version |
|---|---|---|---|
| 1 | Candidate R2: clean Visual R + BFS | `python -m ablations.r2 ID` | Local reassessment with the full instruction; average of the original projection and latest R; historical BFS for T |
| 2 | Selected v4: improved dual decontamination | `python -m ablations.v4 ID` | Apply fork modulation to T as well; count each source weight once per merged candidate |
| 3 | Candidate R3: soft stage + clean Visual R + full fork | `python -m ablations.r3 ID` | Causal timeline of four-direction captions, soft Jev stage hints, and stage advice for camera and fork selection; local R retains the full instruction |
| 4 | Automatic disambiguation + new fork / probabilistic robot: R3 soft stage, GMM disambiguation v3, and fork B | `python -m ablations.r3_gmm ID` | GMM over original and reassessed local opinions, automatic selection of pairs for disambiguation, marked rays and the full joint posterior; live-route fork B with prior backfill for UNRESOLVED |
| 5 | Fork B: joint state estimation (R3 baseline) / dynamic stage / yaw | `python -m beliefnav.agent ID` | Maintain a joint source, stage, and yaw state on top of the original B and local posteriors; read out source weights with a dynamic reference guard |

Command-line entry points use the same data, models, and environment variables as the web interface. The navigation environment must include `.deps/habitat-lab` and the repository root in `PYTHONPATH`.

`beliefnav/agent.py` implements the final decision flow; `stages.py` generates stage and twelve-camera evidence; `pipeline.py` manages sources, the latest compatible reassessment memory, and computation order; `core/` contains projection, GMM, ray disambiguation, fork B, and joint state estimation; `runtime.py` connects the public ETP-R1 backbone to continuous control. The original policy STOP, the limit of 15 high-level steps, and actual candidate generation and control behavior are retained.

`Agent.definition` is an immutable configuration identity record that preserves the original algorithm's state identifiers. The execution flow does not read it to select another algorithm. The estimator's neutral reference distribution is part of the dynamic stage/yaw method; the final algorithm still uses BFS to determine whether disambiguation is needed.

This implementation does not retain per-episode manual plans, manual responses, old experimental trajectories, old caches, alternative configurations, or interfaces for changing probabilities or switching models interactively. Instruction splitting for new runs uses only the original instruction. The web interface retains episode selection, search, stepping, continuous execution, pause, preview, rewind, evidence inspection, cameras, topology, trajectories, and export.

# Evidence identity and reproducible sampling

The original implementation used model fingerprints containing source files and local paths as part of evidence identity, which in turn influenced random seeds for numerical integration. The refactor separates cache fingerprints from numerical namespaces: the audit `fingerprint` records pinned public model versions, while `sampling_namespace` fixes the two digest values of the original directory's current public default configuration. Moving the directory or reorganizing code therefore does not change the sampling stream for identical numerical inputs. These digests are not secrets and contain no historical responses. Candidates, images, questions, and state still contribute to evidence identity; distinct evidence is not merged into a single sample.

Entry points accept runtime parameters such as data paths, output directories, and episode IDs. Model paths in environment files locate pinned public checkpoints; they do not select an inference backend or algorithm configuration.

Visual Jev uses the original VDM from public commit `a392eaed`. This project supplies the fixed pixel budget when constructing `AutoProcessor` after loading, accommodating the newer image processor's `size.longest_edge` behavior. The private VDM constructor modifications from the original directory are not required.
