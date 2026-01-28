import torch
import torch.nn as nn

class SoftWeightAggregator(nn.Module):
    def __init__(self, alpha: float = 1.0):
        """
        alpha: 控制靠近当前层的权重增长速度，越大表示越偏向最近的层
        """
        super().__init__()
        self.alpha = alpha

    def forward(self, previous_hidden_states: list[torch.Tensor]):
        """
        previous_hidden_states: list of [B, T, D]，表示前 i-1 层的输出
        return: [B, T, D] 聚合表示
        """
        num_layers = len(previous_hidden_states)
        B, T, D = previous_hidden_states[0].shape
        device = previous_hidden_states[0].device
        dtype = previous_hidden_states[0].dtype
        # for idx, h in enumerate(previous_hidden_states):
        #     n = torch.norm(h).item()
        #     contains_nan = torch.isnan(h).any().item()
        #     print(f"  prev[{idx}] norm = {n:.4f}, contains NaN: {contains_nan}")

        # [L, B, T, D]
        stacked = torch.stack(previous_hidden_states, dim=0)
        # if torch.isnan(stacked).any():
        #     print("❗ NaN in aggregator input")
        # if torch.isinf(stacked).any():
        #     print("❗ Inf in aggregator input")    

        # 构造指数加权 [L]
        powers = torch.arange(num_layers, device=device, dtype=dtype)
        weights = torch.exp(self.alpha * (powers - powers.max()))
        weights = weights / weights.sum()
        weights = weights.view(-1, 1, 1, 1)  # [L, 1, 1, 1] for broadcasting

        # 加权聚合 → [B, T, D]
        aggregated = (stacked * weights).sum(dim=0)
        return aggregated