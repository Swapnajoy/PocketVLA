"""
Train and sample continuous action chunks with flow matching.

Flow time runs from clean expert actions at t=0 to Gaussian noise
at t=1. Training learns the velocity field along that path, and
sampling integrates it backward from t=1 to t=0.
"""

import torch
import torch.nn.functional as F

def make_flow_matching_inputs(actions, noise, time):
    """
    Interpolate expert actions and noise at one flow time per example.

    Return the interpolated chunk and the target velocity, noise minus actions.
    Both outputs have shape [B, horizon, 2].
    """
    t = time[:, None, None]     # [B, 1, 1]
    noisy_actions = (1-t)*actions + t*noise
    target_velocity = noise - actions

    return noisy_actions, target_velocity


def flow_matching_loss(expert, context, actions):
    """
    Compute the mean squared error between predicted and target flow velocities.
    Sample Gaussian noise and a uniform flow time for each example, then
    evaluate the action expert once using the observation context.
    """
    B = actions.shape[0]
    noise = torch.randn_like(actions)
    time = torch.rand(B, device=actions.device, dtype=actions.dtype)

    noisy_actions, target_velocity = make_flow_matching_inputs(actions, noise, time)

    predicted_velocity = expert(noisy_actions, time, context)

    return F.mse_loss(predicted_velocity, target_velocity)


@torch.no_grad()
def sample_action_chunk(expert, context, horizon, num_steps=10, noise=None):
    """
    Generate a continuous action chunk by integrating from noise to actions.
    Use the supplied noise or draw a Gaussian chunk of shape [B, horizon, 2].
    Reuse the observation context at every Euler step while integrating
    backward from flow time 1 to 0.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    
    B = context.shape[0]
    dt = -1.0 / num_steps

    chunk = noise
    if chunk is None:
        chunk = torch.randn(B, horizon, 2, device=context.device, dtype=context.dtype)
    
    for i in range(num_steps):
        time = torch.full((B,), 1.0 + i * dt, device=context.device, dtype=context.dtype)
        velocity = expert(chunk, time, context)
        chunk = chunk + dt * velocity

    return chunk