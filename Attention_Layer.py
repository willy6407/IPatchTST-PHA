import torch
import torch.nn as nn
import numpy as np
from math import sqrt
from einops import rearrange

   
class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask
    
class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)
        
class Physics_Attention_Irregular_Mesh(nn.Module):
    ## for irregular meshes in 1D, 2D or 3D space

    def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)

        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        for l in [self.in_project_slice]:
            torch.nn.init.orthogonal_(l.weight)  # use a principled initialization
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # B N C
        B, N, C = x.shape

        ### (1) Slice
        fx_mid = self.in_project_fx(x).reshape(B, N, self.heads, self.dim_head) \
            .permute(0, 2, 1, 3).contiguous()  # B H N C
        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head) \
            .permute(0, 2, 1, 3).contiguous()  # B H N C
        slice_weights = self.softmax(self.in_project_slice(x_mid) / self.temperature)  # B H N G
        slice_norm = slice_weights.sum(2)  # B H G
        slice_token = torch.einsum("bhnc,bhng->bhgc", fx_mid, slice_weights)
        slice_token = slice_token / ((slice_norm + 1e-5)[:, :, :, None].repeat(1, 1, 1, self.dim_head))

        ### (2) Attention among slice tokens
        q_slice_token = self.to_q(slice_token)
        k_slice_token = self.to_k(slice_token)
        v_slice_token = self.to_v(slice_token)
        dots = torch.matmul(q_slice_token, k_slice_token.transpose(-1, -2)) * self.scale
        attn = self.softmax(dots)
        attn = self.dropout(attn)
        out_slice_token = torch.matmul(attn, v_slice_token)  # B H G D

        ### (3) Deslice
        out_x = torch.einsum("bhgc,bhng->bhnc", out_slice_token, slice_weights)
        out_x = rearrange(out_x, 'b h n d -> b n (h d)')
        return self.to_out(out_x)


class HybridPhysicsFullAttention(nn.Module):
    def __init__(
        self,
        d_model,
        n_head=8,
        mask_flag=True,
        attention_dropout=0.1,
        output_attention=False,
        physics_dropout=0.1,
        slice_num=64,
        fusion="add",   # "add" or "gate"
    ):
        super().__init__()

        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        self.fusion = fusion

        # standard full attention branch
        self.scale = 1.0 / sqrt(d_model // n_head)

        # physics branch
        self.physics_attn = Physics_Attention_Irregular_Mesh(
            dim=d_model,
            heads=n_head,
            dim_head=d_model // n_head,
            dropout=physics_dropout,
            slice_num=slice_num
        )

        if fusion == "gate":
            self.gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.Sigmoid()
            )
    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        # queries, keys, values: [B,L,H,E] or [B,L,E]
        squeeze_head = False
        if queries.dim() == 3:
            squeeze_head = True
            B, L, E = queries.shape
            H = 1
            queries = queries.unsqueeze(2)   # [B,L,1,E]
            keys    = keys.unsqueeze(2)
            values  = values.unsqueeze(2)
        else:
            B, L, H, E = queries.shape
        
        _, S, _, D = values.shape
        
        # -------- standard full attention branch --------
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            scores = scores.masked_fill(attn_mask.mask, -np.inf)
        
        A = self.dropout(torch.softmax(self.scale * scores, dim=-1))
        V_full = torch.einsum("bhls,bshd->blhd", A, values)   # [B,L,H,D]
        V_full_merged = V_full.reshape(B, L, H * D)          # [B,L,d_model]
        
        # -------- physics attention branch --------
        # use the value stream as the physics-mixed representation
        v_in = values.reshape(B, S, H * D)                   # [B,S,d_model]
        V_phys = self.physics_attn(v_in)                     # [B,S,d_model]
        
        # if L == S (self-attention), align directly
        if L != S:
            raise ValueError("HybridPhysicsFullAttention currently expects self-attention with L == S.")
        
        # -------- fusion strategy --------
        if self.fusion == "add":
            V_out = V_full_merged + V_phys
        elif self.fusion == "gate":
            gate = self.gate(torch.cat([V_full_merged, V_phys], dim=-1))
            V_out = gate * V_full_merged + (1 - gate) * V_phys
        else:
            raise ValueError(f"Unknown fusion mode: {self.fusion}")
        
        # reshape back if needed
        if not squeeze_head:
            V_out = V_out.view(B, L, H, D)
        
        if squeeze_head:
            if self.output_attention:
                return V_out.contiguous(), A.squeeze(1)
            return V_out.contiguous(), None
        else:
            if self.output_attention:
                return V_out.contiguous(), A
            return V_out.contiguous(), None

class HybridFusedAttention(nn.Module):
    def __init__(self, n_head, d_model, dropout=0.0, fusion: str = "gate", slice_num=64):
        super().__init__()
        self.n_head = n_head
        self.d_model = d_model
        self.d_k = self.d_v = d_model // n_head

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.attention = HybridPhysicsFullAttention(
            d_model=d_model,
            n_head=n_head,
            mask_flag=True,
            attention_dropout=dropout,
            output_attention=True,
            physics_dropout=dropout,
            slice_num=slice_num,
            fusion=fusion
        )

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None, tau=None, delta=None, **kwargs):
        B, L, _ = q.shape
        _, S, _ = k.shape

        q = self.q_proj(q).view(B, L, self.n_head, self.d_k)
        k = self.k_proj(k).view(B, S, self.n_head, self.d_k)
        v = self.v_proj(v).view(B, S, self.n_head, self.d_v)

        out, attn = self.attention(q, k, v, attn_mask=mask, tau=tau, delta=delta)
        out = out.contiguous().view(B, L, self.d_model)
        out = self.out_proj(out)
        out = self.dropout(out)
        return out, attn
    
class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, use_qkv_projections=True,
                 d_keys=None, d_values=None):
        super().__init__()
        self.inner_attention = attention
        self.use_qkv = use_qkv_projections

        if self.use_qkv:
            d_keys = d_keys or (d_model // n_heads)
            d_values = d_values or (d_model // n_heads)
            self.query_projection = nn.Linear(d_model, d_keys * n_heads)
            self.key_projection   = nn.Linear(d_model, d_keys * n_heads)
            self.value_projection = nn.Linear(d_model, d_values * n_heads)
            self.out_projection   = nn.Linear(d_values * n_heads, d_model)
            self.n_heads = n_heads
        else:
            # No outer projections; inner attention handles heads & output dim
            self.query_projection = nn.Identity()
            self.key_projection   = nn.Identity()
            self.value_projection = nn.Identity()
            self.out_projection   = nn.Identity()
            self.n_heads = n_heads  # kept for API compatibility

    def forward(self, queries, keys, values, attn_mask=None, **kwargs):
        q = self.query_projection(queries)
        k = self.key_projection(keys)
        v = self.value_projection(values)
        out, attn = self.inner_attention(q, k, v, attn_mask, **kwargs)
        out = self.out_projection(out)
        return out, attn
    
