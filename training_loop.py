from __future__ import annotations
import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO
from cs336_basics.utils import *
from cs336_basics.model import *
import numpy.typing as npt
import torch

from torch import Tensor
from cs336_basics.optimizer import *
from cs336_basics.data import *

from cs336_basics.Byte_Pair_Tokenizer import *

# text data --> tokenizer --> data indices -->dataloader -->(batch,seq_len) -->forward pass model( transformer)
# -->loss-->optimizer/ AdamW --> backward pass--> gradient clipping--> step update --> checking point


def prepare_dataset(file_path, tokenizer_path):
    tokenizer = load_tokenizer(tokenizer_path)
    with open(file_path, 'r') as file:
        num = len(file)
        text = [file.readline() for _ in range(num)]
        text = ''.join(text)
    # 编码整个文件
    tokens = tokenizer.encode(text)
    # 转换为 Numpy 数组 (uint32 或 int32 节省空间，训练时转为 LongTensor)
    dataset = np.array(tokens, dtype=np.int32)
    return dataset

dataset = prepare_dataset('/root/cs336_basics/owt_valid.txt',"tokenizer.json")

# overfitting a baby model
'''
model = Transformer()
optimizer = AdamW()
criteria = CrossEntropyLoss()

fro i in training loop:
    logits = model(x)  
    loss = criteria(logits,y)
    loss.step()
    GradientClipping(model.parameters(),max_norm=1)
    optimizer.lr = learning_rate_scheduler(step)
    optimizer.step()
    if i%1000==0:
        save_checkpoint(model, optimizer, iteration, out)
'''
# 32 100 51
max_iteration = 5000
vocab_size = 50
context_length = 512
d_model = 768
num_layers = 12
num_heads = 12
d_ff = 3072
rope_theta = 10000
device='cuda'
dtype= torch.bfloat16
max_lr=3e-4
min_lr=3e-5
warmup_iters=2000
cosine_cycle_iters=100000
# initialize
model = Transformer(vocab_size=vocab_size,context_length=context_length,d_model=d_model,
                    num_layers=num_layers,num_heads=num_heads,d_ff=d_ff,
                    rope_theta=rope_theta,use_rope=True,device=device,dtype=dtype)
criteria = CrossEntropyLoss(dim=-1)
optimizer = AdamW(model.parameters())
gradient_clipping = GradientClipping(max_l2_norm=1)

os.makedirs("checkpoints", exist_ok=True)
for step in range(max_iteration):
    # forward pass
    with torch.autograd.set_detect_anomaly(True, check_nan=False):
        x,y = get_batch(dataset,16,256,device)
        logits = model(x)

        optimizer.zero_grad()
        loss = criteria(logits.view(-1, logits.size(-1)), y.view(-1))
        # update learning rate
        lr = learning_rate_scheduler(step,max_lr=max_lr,min_lr=min_lr,warmup_iters=warmup_iters,cosine_cycle_iters=cosine_cycle_iters)
        for group in optimizer.param_groups:
            group['lr'] = lr

        loss.backward()
        gradient_clipping(model.parameters())
        optimizer.step()

        if step%50==0:
            print(f'{step}: loss={loss.item()}, ')
        if step%1000==0:

            out = f"checkpoints/ckpt_iter_{step}.pt"
            save_checkpoint(model,optimizer,step,out)
            print(f"Saved checkpoint to {out}")






