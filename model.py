import math
import torch
from torch import nn
from torch import Tensor
from .utils import softmax

class Linear(nn.Module):
    def __init__(self,in_features, out_features,device=None, dtype=None):
        super().__init__()

        self.d_in = in_features
        self.d_out = out_features
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.empty(out_features,in_features,device=device,dtype=dtype))
        # self.b = nn.Parameter(torch.zeros(out_features,device=device,dtype=dtype))
        sigma = math.sqrt(2/(in_features+out_features))
        nn.init.trunc_normal_(self.weight,mean=0,std=sigma,a=-3*sigma,b=3*sigma)

    def forward(self,x):
        out = torch.matmul(x, self.weight.T)
        return out


class Embedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        '''
                num_embeddings: int Size of the vocabulary
                embedding_dim: int Dimension of the embedding vectors, i.e., 𝑑model
                device: torch.device | None = None Device to store the parameters on
                dtype: torch.dtype | None = None Data type of the parameters
        '''
        super().__init__(num_embeddings, embedding_dim)
        self.weight = nn.Parameter(torch.empty(num_embeddings,embedding_dim,device=device,dtype=dtype))
        nn.init.trunc_normal_(self.weight,mean=0,std=1,a=-3,b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self,d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        '''
        d_model: int Hidden dimension of the model
        eps: float = 1e-5 Epsilon value for numerical stability
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        '''
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model,device=device,dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        (batch_size, sequence_length, d_model)
        '''
        # You should upcast your input to torch.float32 to prevent overflow when you square the input.
        in_dtype = x.dtype
        x = x.to(torch.float32)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1,keepdim=True)+self.eps)
        out = x*norm*self.weight
        return out.to(in_dtype)


class SiLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.sigmoid = nn.Sigmoid()

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        return x*self.sigmoid(x)


class Swiglu(nn.Module):
    def __init__(self, d_model:int, d_ff:int, device=None, dtype=None):
        super().__init__()
        #  𝑑ff to approximately 8
        # 3 × 𝑑model in your implementation, while ensuring that the
        # dimensionality of the inner feed-forward layer is a multiple of 64
        d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)
        self.silu = SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # d_model-->d_ff
        out = self.silu(self.w1(x))
        glu = self.w3(x)
        out = self.w2(out*glu)
        return out


# TODO RotaryPositionEmbedding

class RotaryPositionEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        '''
        theta: float Θ value for the RoPE
        d_k: int dimension of query and key vectors
        max_seq_len: int Maximum sequence length that will be input
        device: torch.device | None = None Device to store the buffer on
        '''
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        # initialize
        self.register_buffer("cos_cache",torch.zeros(self.max_seq_len,self.d_k),persistent=False)
        self.register_buffer("sin_cache",torch.zeros(self.max_seq_len,self.d_k), persistent=False)
        self.is_built = False

    def _build_cache(self,x: Tensor):
        # x(batch,num_heads, seq_len,d_model); cos_cache (m,n)
        seq_len, d_model = x.shape[-2], x.shape[-1]
        if self.is_built:
            return
        self.is_built = True
        # rheta d_attn
        theta = 1. / (self.theta ** (torch.arange(0, self.d_k, 2,device=self.device).float() / self.d_k)).to(x.device)
        pos = torch.arange(0,self.max_seq_len,device=self.device).float().to(x.device)
        #
        w = torch.einsum('i,j->ij', pos, theta)
        # max_seq_len,d/2 -> max_seq_len,d
        # w_2 = torch.cat([w,w],dim=1)
        # 将 [f0, f1, f2] 变成 [f0, f0, f1, f1, f2, f2]
        w_2 = w.repeat_interleave(2, dim=-1)
        # broadcast (batch_size, num_heads, seq_len, d_model)
        self.cos_cache = w_2.cos().view(1,1,self.max_seq_len,self.d_k)
        self.sin_cache = w_2.sin().view(1,1,self.max_seq_len,self.d_k)

    def _negative_pair(self,x: Tensor) -> torch.Tensor:
        half_dim = x.shape[-1] // 2
        # x1 = x[..., :half_dim]
        # x2 = x[..., half_dim:]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        # return torch.cat((-x2,x1),dim=-1)

        return torch.stack((-x2,x1),dim=-1).flatten(-2)

    def forward(self,x: Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # (batch,num_heads, seq_len,d_model)
        seq_len = x.shape[-2]
        self._build_cache(x)
        negative_pair_x = self._negative_pair(x)
        # (..., seq_len, d_model)
        if token_positions is None:
            cos = self.cos_cache[..., :seq_len, :]
            sin = self.sin_cache[..., :seq_len, :]
        else:
            cos = self.cos_cache[...,token_positions,:]
            sin = self.sin_cache[...,token_positions,:]
        return cos*x + sin*negative_pair_x


def Scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask=None) -> torch.Tensor:
    '''
    query: batch_size, seq_len, d_k
    key: batch_size keys d_k
    out: batch_size keys d_v
    mask : (1,1,max_length,max_length)
    '''
    q_seq_len, d_model = query.shape[-2], query.shape[-1]
    k_seq_len = key.shape[-2]
    # batch_size seq_len keys
    scores = torch.matmul(query, key.transpose(-1, -2))/math.sqrt(d_model)
    if mask is not None:
        # 自动匹配最后两个维度
        shifted_mask = mask[..., :q_seq_len, :k_seq_len]
        # mask==True 填充为value
        scores = softmax(scores.masked_fill(shifted_mask==0,-1e9),dim=-1)
    else:
        scores = softmax(scores,dim=-1)
    out = torch.matmul(scores,value)
    return out



class CausalAttention(nn.Module):
    def __init__(self,layer_index: int,d_model: int, n_heads: int,  max_length=500, theta:float=10000,use_rope=False, device=None,
                dtype=None):
        super().__init__()
        self.d_attn = d_model // n_heads
        self.d_model = d_model
        self.n_heads = n_heads
        self.max_length = max_length
        self.use_rope = use_rope
        self.theta = theta
        self.device = device
        self.layer_index = layer_index

        # initialize
        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)
        self.rope = rope = RotaryPositionEmbedding(self.theta, self.d_attn, self.max_length, self.device)

        # mask
        self.register_buffer('mask', torch.tril(torch.ones(max_length,max_length,device=device,dtype=dtype).view(1,1,max_length,max_length)),persistent=False)

    def forward(self, x: torch.Tensor, token_positions:torch.Tensor=None, kv_cache=None):
        # batch,seq_len,d_model*3
        batch_size, seq_len, d_model =x.shape

        # batch,seq_len,d_model
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # batch,num_heads,seq_len,d_attn
        # ToDo add rope to query and key

        q = q.view(batch_size, seq_len, self.n_heads, self.d_attn).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_attn).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_attn).transpose(1, 2)
        # apply ROPE for each heads
        if self.use_rope:
            q = self.rope(q,token_positions)
            k = self.rope(k,token_positions)

        # apply kv cache
        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_index,k,v)

        #  attention (batch,num_heads,seq_len,d_attn)
        attn_scores = Scaled_dot_product_attention(q,k,v,mask=self.mask)
        out = attn_scores.transpose(1,2).contiguous().view(batch_size,seq_len,d_model)
        # (batch,seq_len,d_model)-->(batch,seq_len,vocab_size)
        out = self.output_proj(out)
        return out


# TOdo
class Transformer_Block(nn.Module):
    def __init__(self,layer_index:int , d_model: int, n_heads: int, d_ff: int, max_length: int,device=None,dtype=None,use_rope=False, theta:float=10000.0,

                 ):
        super().__init__()
        self.d_model =d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_length = max_length
        # initialize attention layer and FFN
        self.attn = CausalAttention(layer_index, d_model, n_heads, max_length, device=device, dtype=dtype,use_rope=use_rope,theta=theta)
        self.ffn = Swiglu(d_model, d_ff, device=device, dtype=dtype)
        self.ln1 = RMSNorm(d_model,device=device,dtype=dtype)
        self.ln2 = RMSNorm(d_model,device=device,dtype=dtype)

    def forward(self,x,kv_cache=None,token_positions:torch.Tensor=None,):
        out = self.attn(self.ln1(x),kv_cache=kv_cache,token_positions=token_positions)+x
        out = self.ffn(self.ln2(out))+out
        return out



class Transformer(nn.Module):
    '''
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    '''
    def __init__(self,vocab_size: int,context_length: int,d_model: int,num_layers: int,
    num_heads: int,d_ff: int,
    rope_theta: float,use_rope=True,device=None,dtype=None):
        super().__init__()
        # initialize attribution
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta
        self.use_rope = use_rope
        self.device=device
        self.dtype = dtype

        # initialize block
        self.token_embeddings = Embedding(vocab_size,d_model,device,dtype)
        self.layers = nn.ModuleList([Transformer_Block(layer_index,d_model, num_heads, d_ff,
                                                       max_length=context_length,
                                                       use_rope=True,theta=rope_theta,device=device,dtype=dtype)
                                     for layer_index in range(num_layers)])

        self.ln_final = RMSNorm(d_model,device=device,dtype=dtype)
        self.lm_head = Linear(d_model,vocab_size,device,dtype)

    def forward(self,x,kv_cache=None,token_positions:torch.Tensor=None,):
        out = self.token_embeddings(x)
        for layer in self.layers:
            out = layer(out,kv_cache=kv_cache,token_positions=token_positions)
        out = self.lm_head(self.ln_final(out))
        return out

    def decoding(self, x: list, tau, threshold, max_length, eos_id,use_kvcache=True):
        '''
        x : prompt (seq_len)
        tau : temperature
        threshold: threshold for top_p sampling
        max_length: the maximum length of output
        eos_id : the indice of the special token
        '''

        generation = []
        kv_cache = DynamicKVCache(self.num_layers)
        # (1,ses_lne)
        tokens = torch.tensor(x,device=self.device,dtype=torch.long).unsqueeze(0)
        self.eval()
        with torch.no_grad():
                for i in range(max_length):
                    # logits (batch,seq_len,d_model)-->(d_model)
                    if use_kvcache:
                        if i==0:
                            token_positions = torch.arange(0,tokens.shape[1],device=self.device,dtype=torch.long)
                            curr_input = tokens
                        else:
                            token_positions = torch.tensor([tokens.size(1) - 1], device=self.device,dtype=torch.long)
                            curr_input = tokens[:,-1:]
                        logits = self.forward(curr_input,kv_cache=kv_cache,token_positions=token_positions)
                    else:
                        logits = self.forward(tokens)

                    # samping
                    next_token = self._top_p_sampling(logits[...,-1,:], tau, threshold)
                    if next_token.item() == eos_id:
                        break
                    generation.append(next_token.item())
                # (1,
                    tokens = torch.cat([tokens, next_token], dim=-1)
        return generation
    def _top_p_sampling(self,logits, tau, threshold):
        probs = softmax(logits / tau, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)

        # top_p
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = torch.where(cumulative_probs > threshold, -float('inf'), 1)
        #adjusted_probs = sorted_probs * mask / torch.sum(sorted_probs * mask, dim=-1, keepdims=True)
        adjusted_probs = softmax(sorted_probs*mask,dim=-1)

        # sampling
        predicts = torch.multinomial(adjusted_probs, num_samples=1)
        next_token = torch.gather(sorted_indices, -1, predicts)
        return next_token


class DynamicKVCache():
    def __init__(self,num_layers: int):
        self.num_layers = num_layers
        self.k_cache: list[torch.Tensor | None] = [None] * num_layers
        self.v_cache: list[torch.Tensor | None] = [None] * num_layers
        self._seq_len = 0

    def get_seq_len(self):
        return self._seq_len

    def update(self, layer_index: int, k_value: torch.tensor, v_value: torch.tensor):
        # k_value( num_heads,seq_len,d_model)
        if self.k_cache[layer_index] is None:
            full_k_value = k_value
            full_v_value = v_value
        else:
            full_k_value = self.k_cache[layer_index]
            full_v_value = self.v_cache[layer_index]
            # concatenate k_value with prior value
            full_k_value = torch.cat((full_k_value,k_value), dim=-2)
            full_v_value = torch.cat((full_v_value,v_value), dim=-2)
            # update
        self.k_cache[layer_index] = full_k_value
        self.v_cache[layer_index] = full_v_value
        # All layers grow by the same amount every decoding step, so tracking
        # the first layer is enough to know the current cached sequence length.
        if layer_index == 0:
            self._seq_len = full_v_value.shape[-2]
        return full_k_value, full_v_value


    def clean(self):
        for layer in range(self.num_layers):
            self.k_cache[layer] = None
            self.v_cache[layer] = None
        self._seq_len = 0















