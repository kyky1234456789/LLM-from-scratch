import math
import torch
from torch import optim
from collections.abc import Callable, Iterable
import numpy as np
'''
self.param_groups: list, managing parameters and hype_parameters, 不同参数可以使用不同超参数。
self.state: dict; 对应参数所需要的历史/optimizer状态
'''


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3,
                 betas: tuple = (0.9, 0.999),
                 eps: float = 1e-8,
                 weight_decay: float = 1.0
                 ):
        default = {'lr': lr, 'betas': betas, 'eps': eps, 'weight_decay': weight_decay}

        super().__init__(params,default)

    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr, eps, weight_decay = group['lr'], group['eps'], group['weight_decay']
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get('t', 1)
                m = state.get('m', torch.zeros_like(p))
                v = state.get('v', torch.zeros_like(p))
                # Compute adjusted 𝛼 for iteration 𝑡
                alpha_t = lr*np.sqrt(1-beta2**t)/(1-beta1**t)
                # Apply weight decay
                p.data -= lr*weight_decay*p.data
                grad = p.grad.data
                # Update the first moment estimate and the second moment estimate,t
                state['m'] = beta1*m + (1-beta1)*grad
                state['v'] = beta2*v + (1-beta2)*grad.pow(2)
                state['t'] = t+1
                # Apply moment-adjusted weight updates
                p.data -= alpha_t*state['m']/(torch.sqrt(state['v'])+eps)
        return loss


def learning_rate_scheduler(step: int,
                            max_lr: float,
                            min_lr: float,
                            warmup_iters: int,
                            cosine_cycle_iters: int) -> float:

    if step < warmup_iters:
        return step*max_lr/warmup_iters
    elif warmup_iters <= step < cosine_cycle_iters:
        lr = min_lr+0.5*(1+np.cos((step-warmup_iters)/(cosine_cycle_iters-warmup_iters)
                                  *math.pi))*(max_lr-min_lr)
        return lr
    else:
        return min_lr
