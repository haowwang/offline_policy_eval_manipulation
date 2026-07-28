# Offline Policy Evaluation for Manipulation Policies via Discounted Liveness Formulation

<p align="center">
  <em>Official repository for the paper.</em>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.11479"><img src="https://img.shields.io/badge/arXiv-2605.11479-b31b1b.svg" alt="arXiv"></a>
  <a href="https://roboticsconference.org/program/papers/154/"><img src="https://img.shields.io/badge/RSS%202026-Paper-4b44ce.svg" alt="RSS 2026"></a>
</p>

<p align="center">
  Hao Wang, Joshua Bowden, Colton Crosby, Somil Bansal<br>
  <em>Robotics: Science and Systems (RSS), 2026</em>
</p>

Paper: [arXiv:2605.11479](https://arxiv.org/abs/2605.11479) &nbsp;|&nbsp; [RSS 2026 program page](https://roboticsconference.org/program/papers/154/)

# Setup

## Package Management

- We use [uv](https://docs.astral.sh/uv/) for package management.

```bash
uv --version
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

# Run Square Task Experiment
1. Download the datasets ([source folder](https://drive.google.com/drive/folders/1gyO8FZs1rnhQmEm7doJYor9XxY7VMulf?usp=sharing)) directly into `square_task/datasets/`:

   ```bash
   mkdir -p square_task/datasets
   gdown 1rl-WM2kd8odnsfzdPGUhvEKjvD2lujGj -O square_task/datasets/train_processed.pth
   gdown 1kxX77h54DaXtU2F8bwjPXOU12OOLfotK -O square_task/datasets/test_processed.pth
   ```

2. Set up logging in wandb:

   ```bash
   wandb login
   ```

   Then set `WANDB_ENTITY` in both `train_our_method_square_task.sh` and `train_all_baselines_square_task.sh`.

3. Run the experiments:

   ```bash
   cd square_task
   bash train_our_method_square_task.sh # train both stages of our method
   bash train_all_baselines_square_task.sh # train MC, MC-D, TD(0) baselines
   ```

# Setting up Your Custom Dataset

You need two files, a train split and a test split (e.g. `train_processed.pth` and
`test_processed.pth`). Both use the same format; they differ only in which episodes they
contain.

Each file is a single `torch.save`'d **dict**, keyed by `'episode_<idx>'` where `<idx>` is
an integer. Indices do not need to be contiguous or start at 0. Each value is a dict with
exactly these four fields:

| Key | Type | Shape | Contents |
| --- | --- | --- | --- |
| `image_embs_tensor` | `float32` | `(T, D)` | The model input at each of the `T` timesteps. Any per-step feature vector works, as long as `D` is the same everywhere. |
| `eval_label_tensor` | `float32` | `(T, 1)` | The episode outcome repeated at every step: `-1.0` at all `T` steps if the episode succeeded, `+1.0` at all `T` steps if it did not succeed before time-out. |
| `success_status` | `torch.bool` tensor | `(1,)` | Whether the episode succeeded. Must be a tensor, not a plain `bool`. |
| `episode_idx` | `int` | — | The same `<idx>` used in the dict key. |

`T` is the **trajectory length** of that episode: the number of timesteps in the rollout, and
therefore the number of rows in the episode's tensors. It varies from episode to episode —
nothing is padded or truncated to a common length.

`D` is the **latent state dimension**, i.e. the input dimension of the network. There is no
encoder inside the training loop: the model is an MLP whose first layer is
`nn.Linear(D, num_neurons_per_layer)`, so each row of `image_embs_tensor` is fed to it
directly. 

Requirements:

- **Rows are in time order.** Row `t+1` must be the successor of row `t`; next-state pairs
  are built by shifting `image_embs_tensor` down one row. The last row is excluded from the
  Bellman loss.
- **`D` must be identical** across every episode and across both files, and must match
  `--model-configs.input-dim`. In the released square task `D = 3090`, made up of four
  768-dim SigLIP2 image embeddings concatenated with an 18-dim proprioceptive state.
- **`eval_label_tensor` must be exactly `-1.0` / `+1.0`.** Success and failure are
  identified by equality against those two values, so any other encoding (e.g. `0`/`1`)
  silently produces empty success/failure sets in the metrics.
- **`success_status` must agree with `eval_label_tensor`** (`-1.0` ⇔ `True`). They are read
  independently and are not cross-checked.
- Episode keys must be unique across all files.


For reference, the released square task datasets:

| File | Episodes | Success Failure Split | Total steps | `D` |
| --- | --- | --- | --- | --- |
| `train_processed.pth` | 200 | 0.50 | 26,736 | 3090 |
| `test_processed.pth` | 100 | 0.50 | 13,387 | 3090 |

## Where `D = 3090` comes from

The latent state dimension is whatever your own features happen to be — 3090 is not a
required value. We walk through the latent state representation for the square task:

```
D = 3090 = (2 cameras × 2 frames × 768)  +  (2 frames × 9)
         =  3072                          +   18
            image embeddings                 proprioceptive state
```

**Images (3072).** The rollouts provide two camera streams, an agentview and a wrist view.
Each stream is paired with its own previous frame, giving four images per timestep stacked in
the order `(agent_prev, agent_curr, wrist_prev, wrist_curr)`. Each of the four is resized to
224×224 and encoded with `google/siglip2-base-patch16-224`, whose vision tower has a hidden
size of 768, and the four embeddings are concatenated: `4 × 768 = 3072`. Note these are four
*images*, not four distinct cameras — it is 2 cameras observed at 2 neighboring timesteps.

**Proprioceptive state (18).** The underlying state is 9-dimensional (end-effector position `3`,
orientation quaternion `4`, and gripper joint positions `2`). It is stored twice per row, as
`(prev_state, curr_state)`, mirroring the image stacking: `2 × 9 = 18`. These 18 columns sit
at the end of the feature vector (dims 3072–3089) and are copied in raw, without
normalization.

If you change the encoder, the number of cameras, or the frame stacking, `D` changes with it
and `--model-configs.input-dim` must be updated to match.

# Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{wang2026offline,
  title     = {Offline Policy Evaluation for Manipulation Policies via Discounted Liveness Formulation},
  author    = {Wang, Hao and Bowden, Joshua and Crosby, Colton and Bansal, Somil},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2026},
  eprint    = {2605.11479},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url       = {https://arxiv.org/abs/2605.11479}
}
```
