"""Run a trained PocketVLA policy in the environment and save the trajectories as a GIF."""

import torch
import matplotlib.pyplot as plt
import math
import random
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path

from pocketvla.data import itos, normalize_position, encode_prompt
from pocketvla.env import sample_env_state, render_env, step
from pocketvla.model import ObservationEncoder, ActionExpert
from pocketvla.flow_matching import sample_action_chunk


def load_policy(checkpoint_path, device):
    """Load a trained PocketVLA policy from a checkpoint."""

    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoder_config = checkpoint["encoder_config"]
    expert_config = checkpoint["expert_config"]

    encoder = ObservationEncoder(**encoder_config).to(device)
    expert = ActionExpert(**expert_config).to(device)

    encoder.load_state_dict(checkpoint["encoder"])
    expert.load_state_dict(checkpoint["expert"])

    encoder.eval()
    expert.eval()

    return encoder, expert, expert_config["horizon"]


@torch.no_grad()
def run_rollout(encoder, expert, device, start, targets, prompt_ids, horizon, max_chunks=10, goal_tolerance=1.5):
    """Execute action chunks synchronously and return the visited positions."""

    colour = itos[prompt_ids[0, 1].item()]
    goal = targets[colour]
    prompt_ids = prompt_ids.to(device)

    pos = tuple(start)
    positions = [pos]

    if math.dist(pos, goal) <= goal_tolerance:
        return positions
    
    for _ in range(max_chunks):
        image = render_env(pos, targets).unsqueeze(0).to(device)
        state = torch.tensor([normalize_position(pos)], device=device, dtype=torch.float32)
        context = encoder(image, prompt_ids, state)

        chunk = sample_action_chunk(expert, context, horizon, num_steps=10)
        actions = chunk[0].tolist()

        for action in actions:
            pos = step(pos, action)
            positions.append(pos)

            if math.dist(pos, goal) <= goal_tolerance:
                return positions

    return positions


def save_rollout_gif(trajectories, prompts, targets, output_path, fps=6):
    """Save the prompt-conditioned trajectories side by side in one GIF."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(prompts), figsize=(4 * len(prompts), 4), squeeze=False, constrained_layout=True)

    panels = []
    for ax, prompt, positions in zip(axes[0], prompts, trajectories, strict=True):
        goal = targets[prompt.split()[-1]]
        image = ax.imshow(render_env(positions[0], targets).numpy(), interpolation="nearest")
        trail, = ax.plot([], [], color="cyan", linewidth=1.5)
        title = ax.set_title(prompt)
        ax.set_axis_off()
        panels.append((image, trail, title, positions, goal, prompt))

    def update(frame_index):
        for image, trail, title, positions, goal, prompt in panels:
            index = min(frame_index, len(positions) - 1)
            pos = positions[index]
            image.set_data(render_env(pos, targets).numpy())
            xs, ys = zip(*positions[:index + 1])
            trail.set_data(xs, ys)
            title.set_text(f"{prompt} | {math.dist(pos, goal):.1f} px")

    try:
        animation = FuncAnimation(
            fig,
            update,
            frames=max(len(positions) for positions in trajectories),
            interval=1000 / fps,
        )
        animation.save(output_path, writer=PillowWriter(fps=fps))
    finally:
        plt.close(fig)


def main():
    """Run the three colour prompts from one scene and save their trajectories."""
    
    SEED = 43
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy_path = Path("outputs") / "pocketvla.pt"
    encoder, expert, horizon = load_policy(policy_path, device)
    
    random.seed(SEED)
    torch.manual_seed(SEED)

    prompts = [f"reach {colour}" for colour in ("red", "green", "blue")]
    prompt_ids = torch.tensor([encode_prompt(prompt) for prompt in prompts], dtype=torch.long, device=device)

    gripper_pos, targets = sample_env_state()

    print("Running rollouts !!!")
    trajectories = [run_rollout(encoder, expert, device, gripper_pos, targets, ids.unsqueeze(0), horizon) for ids in prompt_ids]

    output_path = Path("pocketvla_rollouts.gif")
    save_rollout_gif(trajectories, prompts, targets, output_path)
    print(f"Saved rollouts to {output_path}")


if __name__ == "__main__":
    main()
