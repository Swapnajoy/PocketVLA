"""Generate language-conditioned demonstrations for PocketVLA.

Each episode follows one randomly selected colour. At every visited
position, store the rendered image and normalized gripper state once,
along with an expert action chunk for each of the three colour prompts.
The prompt table and action chunks share the same colour order.
"""

import random
import torch
from tqdm import tqdm

from .env import (
    WORKSPACE_MAX,
    WORKSPACE_MIN,
    COLOURS,
    sample_env_state, 
    render_env, 
    step
)

from .expert import expert_action_chunk

VOCAB = ["reach", "red", "green", "blue"]
VOCAB_SIZE = len(VOCAB)

stoi = {word: i for i, word in enumerate(VOCAB)}
itos = {i: word for i, word in enumerate(VOCAB)}


def encode_prompt(prompt):
    """Return the two token IDs for a supported 'reach <colour>' instruction."""
    words = prompt.lower().split(' ')
    if len(words) != 2 or words[0] != "reach" or words[1] not in VOCAB[1:]:
        raise ValueError(f"Expected 'reach <colour>', got {prompt!r}")
    token_ids = [stoi[word] for word in words]
    return token_ids


def normalize_position(pos):
    """Map the gripper's workspace coordinates (x, y) to [-1, 1] on each axis."""
    span = WORKSPACE_MAX - WORKSPACE_MIN
    return tuple(2 * (coord - WORKSPACE_MIN) / span - 1 for coord in pos)


def generate_dataset(num_epsiodes, episode_len, horizon=8):
    """Collect rendered observations and expert action chunks for all three colours.

    Each episode follows one randomly selected navigation colour. At every
    visited position, store one image, the normalized gripper position, and
    an expert action chunk for each colour.

    Return (images, states, prompt_ids, action_chunks) with shapes
    [N, 64, 64, 3], [N, 2], [3, 2], and [N, 3, horizon, 2], respectively.
    N is the total number of recorded states. The rows in prompt_ids match
    the colour axis in action_chunks.
    """
    colours = list(COLOURS.keys())
    prompt_ids = torch.tensor([encode_prompt(f"reach {colour}") for colour in colours], dtype=torch.long)

    images = []
    states = []
    action_chunks = []

    for _ in tqdm(range(num_epsiodes), desc="Generating PocketVLA dataset"):
        gripper_pos, targets = sample_env_state()
        nav_colour = random.choice(colours)

        for _ in range(episode_len):
            images.append(render_env(gripper_pos, targets))
            states.append(normalize_position(gripper_pos))

            chunks = [expert_action_chunk(gripper_pos, targets[colour], horizon) for colour in colours]
            action_chunks.append(chunks)

            nav_action = chunks[colours.index(nav_colour)][0]

            if nav_action == (0.0, 0.0):
                break
            
            gripper_pos = step(gripper_pos, nav_action)

    images = torch.stack(images)
    states = torch.tensor(states, dtype=torch.float32)
    action_chunks = torch.tensor(action_chunks, dtype=torch.float32)

    return images, states, prompt_ids, action_chunks

