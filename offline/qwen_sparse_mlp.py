"""Replace selected Qwen2 decoder MLPs with token-routed copies."""

from copy import deepcopy

import torch
from torch import nn


class SparseQwenMLP(nn.Module):
    """Route each token through only its top-k feed-forward experts."""

    def __init__(self, dense_mlp, num_experts=4, top_k=2):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("Require 1 <= top_k <= num_experts.")

        self.top_k = top_k
        weight = dense_mlp.gate_proj.weight
        self.router = nn.Linear(
            weight.shape[1], num_experts, bias=False,
            device=weight.device, dtype=weight.dtype,
        )
        self.experts = nn.ModuleList(
            deepcopy(dense_mlp) for _ in range(num_experts)
        )

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        scores, choices = self.router(tokens).float().topk(self.top_k, dim=-1)
        mixing_weights = scores.softmax(dim=-1).to(tokens.dtype)

        output = torch.zeros_like(tokens)
        for expert_index, expert in enumerate(self.experts):
            token_indices, slots = torch.where(choices == expert_index)
            if token_indices.numel() == 0:
                continue
            values = expert(tokens.index_select(0, token_indices))
            weights = mixing_weights[token_indices, slots].unsqueeze(-1)
            output.index_add_(0, token_indices, values * weights)

        return output.reshape_as(hidden_states)


class SparseQwenAdapterMLP(nn.Module):
    """Share a frozen projection and route tokens to separate low-rank updates."""

    def __init__(self, dense_mlp, num_experts, top_k, rank):
        super().__init__()
        if not 1 <= top_k <= num_experts or rank < 1:
            raise ValueError("Require 1 <= top_k <= num_experts and rank >= 1.")
        self.base = dense_mlp.requires_grad_(False)
        self.top_k = top_k
        hidden = dense_mlp.gate_proj.in_features
        intermediate = dense_mlp.gate_proj.out_features
        device = dense_mlp.gate_proj.weight.device
        self.router = nn.Linear(hidden, num_experts, bias=False, device=device)
        self.adapters = nn.ModuleList(
            nn.Sequential(
                nn.Linear(intermediate, rank, bias=False, device=device),
                nn.Linear(rank, hidden, bias=False, device=device),
            ) for _ in range(num_experts)
        )
        for adapter in self.adapters:
            nn.init.zeros_(adapter[1].weight)

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        intermediate = self.base.act_fn(self.base.gate_proj(tokens)) * self.base.up_proj(tokens)
        output = self.base.down_proj(intermediate)
        scores, choices = self.router(tokens.float()).topk(self.top_k, dim=-1)
        weights = scores.softmax(dim=-1)
        # Run every low-rank update on every token and give unselected experts
        # zero weight. The updates are tiny, and unlike gathering tokens per
        # expert this never waits for the GPU to report group sizes.
        experts = len(self.adapters)
        routing = weights.new_zeros(tokens.shape[0], experts).scatter(1, choices, weights)
        down = torch.cat([adapter[0].weight for adapter in self.adapters])
        up = torch.cat([adapter[1].weight for adapter in self.adapters], dim=1)
        low = intermediate.float() @ down.t()
        low = (low.view(tokens.shape[0], experts, -1) * routing.unsqueeze(-1)).flatten(1)
        correction = low @ up.t()
        return (output.float() + correction).to(output.dtype).reshape_as(hidden_states)


def install_sparse_mlps(model, layer_indices=(26, 27), num_experts=4, top_k=2, adapter_rank=None):
    """Modify a loaded PyTorch Qwen2ForCausalLM in place."""
    layers = model.model.layers
    indices = tuple(dict.fromkeys(layer_indices))
    if any(index < 0 or index >= len(layers) for index in indices):
        raise ValueError(f"Layer indices must be between 0 and {len(layers) - 1}.")
    if any(isinstance(layers[index].mlp, (SparseQwenMLP, SparseQwenAdapterMLP)) for index in indices):
        raise ValueError("A selected layer already has a sparse MLP.")

    for index in indices:
        layer = layers[index]
        if adapter_rank is None:
            sparse_mlp = SparseQwenMLP(layer.mlp, num_experts, top_k)
        else:
            sparse_mlp = SparseQwenAdapterMLP(layer.mlp, num_experts, top_k, adapter_rank)
        layer.mlp = sparse_mlp.train(layer.training)
    return model


def moe_training_parameters(model):
    """Yield the parameters updated and saved by FIMRouterTrainer."""
    for name, parameter in model.named_parameters():
        if ".mlp.router." in name or ".mlp.adapters." in name or (
            ".mlp.experts." in name and name.endswith(".down_proj.weight")
        ):
            yield name, parameter
