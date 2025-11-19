import torch
import torch.nn as nn
import torch.nn.functional as F


class MoEHead(nn.Module):
    """
    Lightweight MoE head on top of Kangaroo adapter output (MHA).

    Input:
        hidden_states: [B, T, H]  -- adapter output
    Output:
        expert_logits: [B, T, E, V]
        router_probs:  [B, T, E]
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        use_residual: bool = True,
        expert_intermediate_size: int = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.use_residual = use_residual
        
        # If not specified, use hidden_size as intermediate (much smaller than 4*hidden_size)
        # For Llama-7B (4096), this reduces 16384 -> 4096 (4x smaller)
        if expert_intermediate_size is None:
            self.expert_intermediate_size = hidden_size
        else:
            self.expert_intermediate_size = expert_intermediate_size

        # Router: h -> scores over experts
        self.router = nn.Linear(hidden_size, num_experts, bias=False)

        # Per-expert lightweight MLP on top of adapter hidden
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, self.expert_intermediate_size, bias=False),
                    nn.SiLU(),
                    nn.Linear(self.expert_intermediate_size, hidden_size, bias=False),
                )
                for _ in range(num_experts)
            ]
        )

        # Shared LM head weights (cloned from KangarooModel.head_model)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def set_lm_head_weight(self, weight_tensor: torch.Tensor) -> None:
        """
        Copy lm_head weight from external linear layer.

        Args:
            weight_tensor: [vocab_size, hidden_size]
        """
        if weight_tensor.shape != self.lm_head.weight.shape:
            raise ValueError(
                f"lm_head weight shape mismatch: expected {self.lm_head.weight.shape}, "
                f"got {weight_tensor.shape}"
            )
        with torch.no_grad():
            self.lm_head.weight.copy_(weight_tensor.to(self.lm_head.weight.dtype))

    def forward(self, hidden_states: torch.Tensor):
        """
        Args:
            hidden_states: [B, T, H] adapter output

        Returns:
            expert_logits: [B, T, E, V]
            router_probs:  [B, T, E]
        """
        B, T, H = hidden_states.shape

        # Router probabilities per position
        router_logits = self.router(hidden_states)  # [B, T, E]
        router_probs = F.softmax(router_logits, dim=-1)  # [B, T, E]

        # Per-expert MLP
        expert_outputs = []
        for e in range(self.num_experts):
            h_e = self.experts[e](hidden_states)  # [B, T, H]
            if self.use_residual:
                h_e = h_e + hidden_states
            expert_outputs.append(h_e)

        # [E, B, T, H] -> [B, T, E, H]
        expert_hidden = torch.stack(expert_outputs, dim=2)

        # Project each expert hidden with shared lm_head
        logits = self.lm_head(expert_hidden.view(B * T * self.num_experts, H))
        logits = logits.view(B, T, self.num_experts, self.vocab_size)

        return logits, router_probs
