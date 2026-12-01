# Regression record

Final implementation: `fork B: joint state estimation (R3 baseline) / dynamic stage / yaw`. All comparisons use the current source in the reference directory as the baseline; that directory was not modified.

| Check | Scope | Result |
|---|---|---|
| Numerical modules for five variants | Episodes 7, 13, and 247; 12 input decision points across 5 variants, including 30 projections, 140 reassessments, 60 local states, and 4 full posterior updates | Exact equality with zero tolerance |
| Full call chain of the final algorithm | 13 decision points and 48 model request inputs; 3 single-source states, 4 local disambiguations, and 1 native STOP | Matching requests, distributions, joint states, and selected candidates |
| Full call chains of four independent ablations | 3 decision points per variant, 12 in total | Matching requests, distributions, and selected candidates |
| Stage-to-camera integration | Two decision points from episode 7 | Identical Jev request states, prompts, and camera image bytes submitted for review |
| Navigation backbone and continuous control | Actual GPU inference: 2 high-level steps, 24 camera images, 3 historical panoramas, and 17 low-level actions | Identical image SHA-256 values, candidates, policy probabilities, and poses after every movement |
| Visual Jev | Actual public model loaded; stage, twelve-camera, and local scoring calls | Matching logits, probabilities, prompt context, and submitted images |
| Public VDM compatibility | Clean upstream `a392eaed` with the project's fixed pixel processor; all three request types rerun | Actual outputs identical to the patched VDM in the reference directory |
| Qwen | Actual public model loaded; single-image captions and panorama summaries | Matching generated text, parsed results, and token counts |
| Web interface | Actual HTTP service and Chrome; desktop and mobile layouts | All 1,839 episodes, fixed algorithm, export, fresh empty runs, rejection of configuration parameters, and no browser errors |
| Interactive run state | Single step, preview, continuous execution to completion, rewind, and pause after movement | Passed |
| Public assets | CRC/size checks for navigation data and checkpoints, CLIP SHA-256, pinned language model revisions and file sizes | Passed |

The numerical and full-chain differential checks fix causal inputs and model responses to isolate whether the refactor changes the algorithm. Full-chain local disambiguation uses deterministic test responses at the observation/model interface; the original and new implementations receive the same responses and independently compute the results being compared. Auxiliary audit descriptions of memory provenance that do not affect computation need not have identical text. Separate GPU comparisons validate the backbone, controller, Visual Jev, and Qwen; runtime and memory usage are not equality criteria.

This is not a fresh evaluation over 100 episodes and does not claim that new Jev API calls can reproduce historical service responses verbatim. The original history contains same-image ray disambiguation records that differ from the current code, so the full call chain is compared against the **current reference source**, rather than reproducing the disambiguation skips in old records. Two manually specified instruction plans from the original web interface were not included in the public implementation; every episode uses generic splitting of its original instruction.

`sampling_namespace` is separate from model cache fingerprints and preserves the numerical identity of the pinned public configuration, avoiding additional Monte Carlo sampling changes when paths move. See the [implementation notes](../docs/implementation.md) for details.

Machine-readable results are stored in the JSON files in this directory. Regression entry points:

```bash
python tests/regression.py --legacy /path/to/reference_project --steps 4
python tests/pipeline_replay.py --legacy /path/to/reference_project --reference /path/to/reference_states
python tests/ablation_pipeline.py --legacy /path/to/reference_project --reference /path/to/reference_states
python tests/stage_replay.py --reference /path/to/reference_states
python tests/session_smoke.py
```

Navigation and model checks run through `tests/navigation_probe.py` and `tests/model_probe.py`, respectively. Browser checks use `tests/website_smoke.py` and a temporary Chrome DevTools session, with dependencies from `requirements/test.txt`. External response records used for differential regression were only needed for this local validation; they are neither web runtime dependencies nor included in the project release. Normal use requires only the public assets listed in the README. Temporary test images, logs, and newly generated trajectories are stored in the ignored `validation/artifacts/` directory; the web interface does not read them.
