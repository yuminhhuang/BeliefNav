[BeliefNav: Deferred-Commitment Beliefs with a Structured Decision Model for Recoverable Vision-and-Language Navigation](https://arxiv.org/pdf/2611.38857)


https://github.com/user-attachments/assets/3c6bb582-e42a-4214-b27a-05583320de50

# Data preparation

All data and models use public releases; no additional project-specific private data is required. Complete the environment setup below, then download the R2R-CE validation set and navigation models from the repository root:

```bash
.venv-nav/bin/python scripts/download_data.py
.venv-visual/bin/python scripts/download_models.py
```

Navigation assets come from the [public ETP-R1 resource bundle](https://huggingface.co/datasets/cepillarskeira/ETP-R1-extra-files). The download script retrieves the required files using ZIP byte ranges and checks their sizes and CRC values; CLIP weights are also checked with SHA-256. Language models use pinned public revisions: [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [Visual Jev answer-SFT](https://huggingface.co/guanxuyu/visual-jev-4b-answer-sft), and [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).

Obtain MP3D scenes through the public [Matterport3D](https://niessner.github.io/Matterport/) application process and place the Habitat scene files at:

```text
data/scene_datasets/mp3d/<scan>/<scan>.glb
data/scene_datasets/mp3d/<scan>/<scan>.navmesh
```

Existing public assets may also be symlinked to these locations. The download scripts also populate `data/datasets/`, `data/wp_pred/`, `data/ddppo-models/`, `data/clip/`, `data/logs/checkpoints/`, and `pretrained/`. After preparation, run:

```bash
.venv-nav/bin/python scripts/check_assets.py
```

# Environment setup

Use Linux, Conda, Git, and an NVIDIA GPU with BF16 support. Local validation used an RTX 3090 with 24 GB of memory. Navigation, Visual Jev, and Qwen run in separate environments, with model inference processes switched as needed. Install the NVIDIA driver, system EGL/OpenGL libraries, and DejaVu Sans fonts (`fonts-dejavu-core` on Ubuntu), then run:

```bash
bash scripts/setup_environment.sh
```

Environment versions are pinned in `environment.yml` and `requirements/`. The setup script installs Habitat-Sim 0.3.3 and a pinned Habitat-Lab revision; training components are not required. After downloading the models, set your official Jev API key:

```bash
export TYPESAFE_API_KEY='your Jev API key'
```

Alternatively, copy `.env.example` to `.env.local` and fill in the values; this file is ignored by version control. Its Python path variables let you reuse existing environments. Model paths default to `models/`, and data paths default to `data/`.

# Editing model prompts

Fixed prompt text used to construct model requests is centralized in [configs/prompts.yaml](configs/prompts.yaml). Edit this file and restart the web service or inference process to apply changes. The original instruction, observation history, candidate options, and geometry values are filled in at runtime.

| Configuration group | Purpose |
| --- | --- |
| `observer` | Qwen scene captions, place summaries, ray descriptions, and truncation recovery |
| `stage`, `camera` | Stage selection and direction selection across twelve cameras |
| `fork`, `live_fork`, `task_belief` | Historical position selection, live continuation source selection, and task progress hints |
| `observed` | Local direction reassessment at observed positions |
| `contrast`, `grounding` | Pairwise disambiguation at current/historical positions and candidate ray descriptions |
| `visual_worker`, `qwen_worker`, `image_labels` | Model input context, layout descriptions, and instruction text on images |

Keep configuration keys and placeholder names such as `{instruction}` and `{options}`. The required placeholders are listed above each entry. Literal braces in JSON examples need no escaping. Entries named `prefix` or `suffix` are concatenated with other text, so preserve the required leading/trailing spaces and newlines. Model outputs must still follow the existing JSON format and option numbering conventions.

Validate the configuration or inspect one template without loading a model:

```bash
.venv-nav/bin/python -B -m beliefnav.prompt_config --check
.venv-nav/bin/python -B -m beliefnav.prompt_config --show observer.scene
.venv-nav/bin/python -B -m beliefnav.prompt_config --show stage.timeline
```

You can also copy the configuration for a separate experiment:

```bash
cp configs/prompts.yaml configs/prompts_experiment.yaml
BELIEFNAV_PROMPT_CONFIG=configs/prompts_experiment.yaml bash scripts/serve.sh
```

Relative paths in `BELIEFNAV_PROMPT_CONFIG` are resolved from the repository root. You can also set this variable in `.env.local`. Configuration is fixed for the lifetime of each process; restart after editing. Its contents contribute to local inference cache keys to prevent reuse of results from another prompt configuration. A mismatch between the main process and a model worker prompts a restart. Missing entries, duplicate keys, and misspelled placeholders produce errors that identify the configuration file.

# Using the web interface

```bash
bash scripts/serve.sh
```

Open **http://127.0.0.1:8765**. The sidebar lists all **1,839 validation episodes** and supports searching by ID, scene, or instruction. Select an episode, click **Start new run**, then choose **Step** or **Run continuously**.

The interface displays live camera views, stage hypotheses, fork decisions, local reassessment, GMM disambiguation, and joint state estimates in computation order. Expand evidence entries to inspect submitted images, probabilities, and request records. The topology map and low-level motion trajectory update during execution.

**Preview next step** computes the next decision without moving the robot and may still call Jev. **Pause** stops after the current low-level movement finishes. Use the timeline to inspect executed steps; **Restart from here** resumes from the executed prefix preceding the selected step. **Export this run** downloads the current run as JSON. Run files are written only to this repository's `runs/` directory, and previous runs are not loaded at startup. To change the port, run `bash scripts/serve.sh --port 8766`.
