"""
Feed Forward Network (FFN) 实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .config import Qwen3Config


class Qwen3MLP(nn.Module):
    """Qwen3 前馈网络模块"""

    def __init__(
        self, config: Qwen3Config, device=None, dtype: Optional[torch.dtype] = None
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        if dtype is None:
            dtype = torch.float32
        
        # 门控投影
        self.gate_proj = nn.Linear(
            self.hidden_size,
            self.intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        # 上投影
        self.up_proj = nn.Linear(
            self.hidden_size,
            self.intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        # 下投影
        self.down_proj = nn.Linear(
            self.intermediate_size,
            self.hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 计算门控投影和上投影
        gate_output = self.gate_proj(x)
        up_output = self.up_proj(x)
        
        # 2. 应用 SiLU 激活函数到 gate_output
        silu_gate_output = F.silu(gate_output)
        
        # 3. 执行 SwiGLU 门控：逐元素相乘
        swiglu_output = silu_gate_output * up_output
        
        # 4. 通过下投影层
        down_output = self.down_proj(swiglu_output) 
        return down_output