import math
import torch
from torch import nn
from torch import Tensor


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    # x (batch,d_model)
    # torch.max() return values,indices
    # += /= 原位操作 会导致内存改变 --> chain断裂无法反向传播
    p = torch.exp(x - x.max(dim=dim, keepdim=True).values)
    p = p/torch.sum(p, dim=dim, keepdim=True)
    return p


class Softmax(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.exp(x - x.max(dim=self.dim, keepdim=True).values)
        p /= torch.sum(p, dim=self.dim, keepdim=True)
        return p


class CrossEntropyLoss(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.softmax = Softmax(dim=dim)

    def log_softmax(self, logits, targets, batch_size):
        # (batch_size,seq_len,vocab)->(batch_size,seq_len)
        logits -= torch.max(logits, dim=-1, keepdim=True).values

        predicts = logits[torch.arange(batch_size), targets]
        summation = torch.sum(torch.exp(logits), dim=-1)
        out = predicts - torch.log(summation)
        return out

    def forward(self, predicted_logits, targets):
        # predicted_logits (..., vocab_size)
        # 数值不稳定  p = self.softmax(predicted_logits)
        batch_size = targets.shape[0]
        log_p = self.log_softmax(predicted_logits, targets, batch_size)
        loss = -torch.sum(log_p)/batch_size
        return loss


class GradientClipping(nn.Module):
    '''
    p (Parameter)
│
├── p.data        → 纯 tensor（参数值）
│
└── p.grad        → loss 对 p 的梯度
        │
        └── p.grad.data → 纯 tensor 梯度
    '''
    def __init__(self, max_l2_norm: float, eps: float = 1e-6):
        super().__init__()
        self.max_l2_norm = max_l2_norm
        self.eps = eps

    def forward(self, parm):
        # 修改属性 无需return
        total_l2_norm = 0.
        for p in parm:
            if p.grad is not None:
                total_l2_norm += self._l2_norm(p.grad)
        total_l2_norm = math.sqrt(total_l2_norm)
        if total_l2_norm < self.max_l2_norm:
            return
        else:
            factor = self.max_l2_norm/(total_l2_norm+self.eps)
            for p in parm:
                if p.grad is not None:
                    p.grad.data.mul_(factor)

    def _l2_norm(self, g: Tensor) -> float:
        norm = torch.sum(g.pow(2)).item()
        return norm

















