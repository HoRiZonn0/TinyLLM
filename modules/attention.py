"""
Multi-Head Attention Implementation
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .rope import RotaryEmbedding, apply_rotary_pos_emb
from .config import Qwen3Config


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, device=None, dtype=None):
        """
        Qwen3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        # hidden_states must be a Tensor here; caller should ensure this.
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen3Attention(nn.Module):
    """Qwen3 Multi-Head Attention Module"""

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        if self.head_dim * self.num_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        # Q, K, V 投影
        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )

        # Q/K Normalization
        self.q_norm = RMSNorm(
            self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype
        )
        self.k_norm = RMSNorm(
            self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype
        )

        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
            device=device,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.size()
        # 1. QKV 投影
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # 2. 形状变换为多头格式
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        # 3. Q/K Normalization
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 4. 应用 RoPE
        cos, sin = self.rotary_emb(v, seq_len=seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 5.GQA
        if self.num_key_value_groups > 1:
            k = self._repeat_kv(k, self.num_key_value_groups)
            v = self._repeat_kv(v, self.num_key_value_groups)

        # 6. 注意力计算
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / scale

        if attention_mask is not None:
            if attention_mask.dim() == 4:
                attn_scores = attn_scores + attention_mask
            else:
                attn_scores = attn_scores.masked_fill(~attention_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
                
        attn_scores_max = attn_scores.max(dim=-1, keepdim=True)[0]
        exp_attn_scores = torch.exp(attn_scores - attn_scores_max)
        attn_probs = exp_attn_scores / exp_attn_scores.sum(dim=-1, keepdim=True)

        attn_output = torch.matmul(attn_probs, v)

        # 7. 输出投影
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        out = self.o_proj(attn_output)
        return out

    def _repeat_kv(self, hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        """
        This is equivalent to torch.repeat_interleave(x, dim=1, repeats=n_rep).
        The hidden_states.repeat(...).view(...) is more optimized when using torch.compile.
        """
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_key_value_heads, n_rep, slen, head_dim
        )
        return hidden_states.reshape(
            batch, num_key_value_heads * n_rep, slen, head_dim
        )