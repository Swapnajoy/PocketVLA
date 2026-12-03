"""
Define PocketVLA's observation encoder and flow-matching action expert.

The observation encoder combines RGB image patches, instruction tokens,
and normalized gripper coordinates into a sequence of context embeddings.
The action expert attends to that context and predicts a continuous flow
velocity for each action in a noisy chunk at a given flow time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import VOCAB_SIZE

class PatchEmbed(nn.Module):
    """Project non-overlapping RGB patches and add learned spatial positions."""

    def __init__(self, img_size: int = 64, patch_size: int = 8, d_model: int = 64):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.convlayer = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)
        self.patch_pos_emb = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

    def forward(self, img: torch.Tensor):
        B = img.size(0)
        img = img.permute(0, 3, 1, 2)       # [B, H, W, C] -> [B, C, H, W]
        x = self.convlayer(img)             # [B, 3, 64, 64] -> [B, d_model, 8, 8]
        x =x.flatten(2).transpose(1,2)      # [B, d_model, 8, 8] -> [B, d_model, 64] -> [B, 64, d_model] 
        return x + self.patch_pos_emb


class SelfAttention(nn.Module):
    """Apply multi-head self-attention with an optional causal mask."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, causal: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.causal = causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class EncoderBlock(nn.Module):
    """Apply pre-norm self-attention and a GELU MLP with residual connections."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, causal: bool = False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ObservationEncoder(nn.Module):
    """Encode image patches, instruction tokens, and gripper state into context."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, img_size: int = 64, patch_size: int = 8, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, d_model)
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.state_proj = nn.Linear(2, d_model)
        self.token_pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads) for _ in range(n_layers)])

    def forward(self, image, prompt, state):
        image_tokens = self.patch_embed(image)
        prompt_tokens = self.token_embed(prompt) + self.token_pos_emb
        state_token = self.state_proj(state).unsqueeze(1)
        x = torch.cat([image_tokens, prompt_tokens, state_token], dim=1)

        for block in self.blocks:
            x = block(x)

        return x


class CrossAttention(nn.Module):
    """Let action queries attend to keys and values from the observation context."""

    def __init__(self, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, action_seq_emb:torch.Tensor, obs_context: torch.Tensor):
        B, T_action, C = action_seq_emb.shape
        T_obs = obs_context.size(1)

        q = self.q(action_seq_emb).view(B, T_action, self.n_heads, self.head_dim)
        k = self.k(obs_context).view(B, T_obs, self.n_heads, self.head_dim)
        v = self.v(obs_context).view(B, T_obs, self.n_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).reshape(B, T_action, C)
        return self.proj(out)


class ActionExpertBlock(nn.Module):
    """Update action embeddings with self-attention, cross-attention, and a GELU MLP."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, causal: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = SelfAttention(d_model, n_heads, causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_heads)
        self.ln3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        x = x + self.self_attn(self.ln1(x))
        x = x + self.cross_attn(self.ln2(x), context)
        x = x + self.mlp(self.ln3(x))
        return x


class ActionExpert(nn.Module):
    """Predict the flow velocity of a noisy action chunk at a given flow time."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, causal: bool = True, n_layers: int = 2, horizon: int = 8):
        super().__init__()
        self.actionexpertblocks = nn.ModuleList([ActionExpertBlock(d_model, n_heads, causal) for _ in range(n_layers)])
        self.action_emb = nn.Linear(2, d_model)
        self.action_pos_emb = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        self.time_emb = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.proj = nn.Linear(d_model, 2)

    def forward(self, noisy_actions: torch.Tensor, time: torch.Tensor, context: torch.Tensor):
        x = self.action_emb(noisy_actions) + self.action_pos_emb + self.time_emb(time[:, None]).unsqueeze(1)

        for block in self.actionexpertblocks:
            x = block(x, context)
        
        return self.proj(x)