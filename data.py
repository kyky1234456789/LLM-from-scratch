import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset



# batch_size, a context_length and a PyTorch device string (e.g., 'cpu' or 'cuda:0'), and returns
# a pair of tensors: the sampled input sequences and the corresponding next-token targets.

def get_batch(dataset, batch_size, seq_len, device:str,):
    assert device in ['cpu','cuda:0','mps']
    max_idx = len(dataset)-1-seq_len
    # random sample. np.random.randint(0,max_idx+1,(batch_size,)) 在（0,max_idx+1）采样batch_size个
    idx = np.random.randint(0,max_idx+1,(batch_size,))
    x_list = [dataset[i:i+seq_len] for i in idx]
    y_list = [dataset[i+1:i+1+seq_len] for i in idx]
    x_tensor = torch.from_numpy(np.stack(x_list)).to(device).long()
    y_tensor = torch.from_numpy(np.stack(y_list)).to(device).long()
    return (x_tensor, y_tensor)

# parameters, optimizer state, step
def save_checkpoint(model, optimizer, iteration, out):
    states = {}
    states['model'] = model.state_dict()
    states['optimizer'] = optimizer.state_dict()
    states['iteration'] = iteration
    torch.save(states,out)

def load_checkpoint(src, model, optimizer):
    states = torch.load(src, weights_only=False)
    iteration = states['iteration']
    model.load_state_dict(states['model'])
    optimizer.load_state_dict(states['optimizer'])
    print('Loaded checkpoint')
    return iteration

