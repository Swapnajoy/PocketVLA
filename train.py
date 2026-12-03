"""Train PocketVLA on language-conditioned expert demonstrations."""

import torch
import torch.nn.functional as F
import random
import time

from pathlib import Path
from tqdm import tqdm

from pocketvla.data import generate_dataset
from pocketvla.model import ObservationEncoder, ActionExpert
from pocketvla.flow_matching import flow_matching_loss


def sample_batch(dataset, states_per_batch):
    """Sample states and pair each one with all three colour prompts and chunks."""

    images, states, prompt_ids, action_chunks = dataset
    num_colours = prompt_ids.shape[0]

    state_idx = torch.randint(0, images.shape[0], (states_per_batch,)).repeat_interleave(num_colours)
    colour_idx = torch.arange(num_colours).repeat(states_per_batch)

    return images[state_idx], states[state_idx], prompt_ids[colour_idx], action_chunks[state_idx, colour_idx]


def train(encoder, expert, dataset, device, steps, states_per_batch, lr):
    """
    Train the observation encoder and action expert jointly with flow matching.

    Return one scalar loss per optimizer update.
    """

    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(expert.parameters()), lr=lr)

    decay_start = int(steps * 0.71)
    loss_history = []
    encoder.to(device).train()
    expert.to(device).train()
    t0 = time.time()

    for step in range(1, steps + 1):
        if step > 1 and step > decay_start:
            frac = (step - decay_start) / max(1, steps - decay_start)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * max(0.1, 1.0 - 0.9 * frac)

        images, states, prompt_ids, action_chunks = sample_batch(dataset, states_per_batch)
        
        batch_images = images.to(device)
        batch_states = states.to(device)
        batch_prompt_ids = prompt_ids.to(device)
        batch_action_chunks = action_chunks.to(device)

        optimizer.zero_grad(set_to_none=True)

        context = encoder(batch_images, batch_prompt_ids, batch_states)
        loss = flow_matching_loss(expert, context, batch_action_chunks)

        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        if step % (0.1 * steps) == 0 or step == 1 or step == steps:
            elapsed = time.time() - t0
            print(f"step {step:4d} / {steps:4d} | loss: {loss_val:.4f} | elapsed: {elapsed:5.2f}s")

    return loss_history


def main():
    """Generate demonstrations, train PocketVLA, and save a checkpoint."""
    SEED = 42
    random.seed(SEED)

    # DATASET PARAMS
    NUM_EPISODES = 600
    EPISODE_LEN = 20
    HORIZON = 8

    # TRAINING PARAMS
    STEPS = 6000
    STATES_PER_BATCH = 16
    lr = 3e-4

    dataset_dir = Path("datasets")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = dataset_dir / f"dataset_e{NUM_EPISODES}_l{EPISODE_LEN}_h{HORIZON}.pt"

    if dataset_path.exists():
        print("Loading from existing data...")
        dataset = torch.load(dataset_path, map_location="cpu", weights_only=True)
    else:
        dataset = generate_dataset(NUM_EPISODES, EPISODE_LEN, horizon=HORIZON)
        torch.save(dataset, dataset_path)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    encoder_config = dict(img_size=64, patch_size=8, d_model=64, n_heads=4, n_layers=2)
    expert_config = dict(d_model=64, n_heads=4, n_layers=2, horizon=HORIZON, causal=True)

    torch.manual_seed(SEED)
    encoder = ObservationEncoder(**encoder_config).to(device)
    expert = ActionExpert(**expert_config).to(device)

    print(f"Training PocketVLA!")
    loss_history = train(
        encoder, 
        expert, 
        dataset, 
        device=device, 
        steps=STEPS, 
        states_per_batch=STATES_PER_BATCH, 
        lr=lr
    )

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "pocketvla.pt"
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "expert": expert.state_dict(),
            "encoder_config": encoder_config,
            "expert_config": expert_config,
            "loss_history": loss_history,
            "seed": SEED,
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()