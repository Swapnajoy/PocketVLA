# PocketVLA

PocketVLA is a small PyTorch vision-language-action model trained from scratch to move a simulated gripper toward a named colour. It uses **SmolVLA-style flow matching** to generate chunks of continuous `(dx, dy)` commands.

I was inspired by [microVLA](https://github.com/varununayak/microvla), a minimal RT-2-style VLA with discreetized actions built from scratch in PyTorch and thought of extending the idea to a VLA which uses flow matching with continuous action chunks.

![Side-by-side PocketVLA rollouts for the red, green, and blue prompts](assets/pocketvla_rollouts.gif)

## Environment and demonstrations

- The gripper starts near the centre of a `64 × 64` RGB workspace with eight fixed square obstacles. Three coloured targets occupy distinct, jittered positions chosen from 12 perimeter slots.
- The expert takes a straight route when clear, or uses A* and simplifies the waypoints around obstacles. Expert paths keep an extra `1.5 px` of clearance. The simulator checks movement against the gripper’s physical footprint.
- Each episode follows one randomly chosen colour. At every visited state, the dataset stores one image and one normalized gripper position, plus an eight-action expert chunk for **each of the three prompts**. The same scene can therefore teach different actions depending on the instruction.

## Model and flow matching

![PocketVLA architecture showing how the observation encoder conditions the action expert and Euler sampler](assets/architecture.svg)

The observation encoder combines **64 image patch tokens, two instruction tokens, and one gripper-state token**. Two Transformer blocks turn these 67 tokens into context. Each block has four-head bidirectional self-attention and a GELU MLP.

The action expert embeds the noisy chunk, its action positions, and the flow time. Its two Transformer blocks each use four-head causal self-attention, four-head cross-attention to the observation context, and a GELU MLP. Every sublayer uses pre-norm and a residual connection. Training minimizes MSE against the flow velocity `noise - expert_actions`. At inference, ten Euler updates turn Gaussian noise into an eight-action chunk. The gripper executes the chunk synchronously, then observes and replans. It stops early if it reaches the target tolerance.

## Run it

From the repo root:

```sh
python -m pip install torch tqdm matplotlib pillow
python train.py
python rollout.py
```

Training caches demonstrations in `datasets/` and saves the checkpoint to `outputs/pocketvla.pt`. Rollout writes `pocketvla_rollouts.gif` in the repo root, with all three prompts evaluated from the same scene.

## Code layout

| File | Responsibility |
| --- | --- |
| `pocketvla/env.py` | Render scenes, check collisions, and move the gripper |
| `pocketvla/expert.py` | Plan routes and convert waypoints to continuous action chunks |
| `pocketvla/data.py` | Encode prompts and generate expert demonstrations |
| `pocketvla/model.py` | Observation encoder and action expert |
| `pocketvla/flow_matching.py` | Training objective and Euler sampler |
| `train.py` / `rollout.py` | Train, save checkpoints, and visualize rollouts |

## References

- Small, readable implementations that inspired this project. [Varun Nayak’s microVLA](https://github.com/varununayak/microvla) · [Andrej Karpathy’s MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/)
- SmolVLA. [SmolVLA paper](https://arxiv.org/abs/2506.01844) · [SmolVLA in LeRobot](https://github.com/huggingface/lerobot/tree/main/src/lerobot/policies/smolvla)
- Action tokenization reference. [RT-2 paper](https://proceedings.mlr.press/v229/zitkovich23a.html)
