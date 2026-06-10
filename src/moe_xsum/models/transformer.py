# From-scratch encoder-decoder MoE transformer.
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math

from moe_xsum.config import MoEConfig
from moe_xsum.moe import SparseMoELayer

class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = query.size(0)

        Q = self.q_proj(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        output = torch.matmul(attn, V)

        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        output = self.out_proj(output)

        return output

class TransformerEncoderLayer(nn.Module):

    def __init__(self, config: MoEConfig, use_moe: bool = True):
        super().__init__()

        self.attention = MultiHeadAttention(config.d_model, config.n_heads, config.dropout)

        if use_moe:
            self.ffn = SparseMoELayer(config)
            self.use_moe = True
        else:
            self.ffn = nn.Sequential(
                nn.Linear(config.d_model, config.d_ff),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_ff, config.d_model),
                nn.Dropout(config.dropout)
            )
            self.use_moe = False

        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        if self.use_moe:
            ffn_output, aux_loss = self.ffn(x)
            x = self.norm2(x + ffn_output)
            return x, aux_loss
        else:
            ffn_output = self.ffn(x)
            x = self.norm2(x + ffn_output)
            return x, torch.tensor(0.0, device=x.device)

class TransformerEncoder(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(config, use_moe=True)
            for _ in range(config.n_layers)
        ])

        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        total_aux_loss = 0.0

        for layer in self.layers:
            x, aux_loss = layer(x, mask)
            total_aux_loss += aux_loss

        x = self.norm(x)

        return x, total_aux_loss

class TransformerDecoderLayer(nn.Module):

    def __init__(self, config: MoEConfig, use_moe: bool = True):
        super().__init__()

        self.self_attention = MultiHeadAttention(config.d_model, config.n_heads, config.dropout)

        self.cross_attention = MultiHeadAttention(config.d_model, config.n_heads, config.dropout)

        if use_moe:
            self.ffn = SparseMoELayer(config)
            self.use_moe = True
        else:
            self.ffn = nn.Sequential(
                nn.Linear(config.d_model, config.d_ff),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_ff, config.d_model),
                nn.Dropout(config.dropout)
            )
            self.use_moe = False

        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.norm3 = nn.LayerNorm(config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, enc_output: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        self_attn = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(self_attn))

        cross_attn = self.cross_attention(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn))

        if self.use_moe:
            ffn_output, aux_loss = self.ffn(x)
            x = self.norm3(x + ffn_output)
            return x, aux_loss
        else:
            ffn_output = self.ffn(x)
            x = self.norm3(x + ffn_output)
            return x, torch.tensor(0.0, device=x.device)

class TransformerDecoder(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config

        self.layers = nn.ModuleList([
            TransformerDecoderLayer(config, use_moe=True)
            for _ in range(config.n_layers)
        ])

        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor, enc_output: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        total_aux_loss = 0.0

        for layer in self.layers:
            x, aux_loss = layer(x, enc_output, src_mask, tgt_mask)
            total_aux_loss += aux_loss

        x = self.norm(x)

        return x, total_aux_loss

class MoETransformer(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config

        self.src_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.tgt_embedding = nn.Embedding(config.vocab_size, config.d_model)

        self.pos_encoding = PositionalEncoding(config.d_model, config.max_seq_length)

        self.encoder = TransformerEncoder(config)

        self.decoder = TransformerDecoder(config)

        self.output_proj = nn.Linear(config.d_model, config.vocab_size)

        self.embedding_dropout = nn.Dropout(config.dropout)

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=self.config.init_scale)
            elif 'bias' in name:
                nn.init.zeros_(p)

    def encode(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.src_embedding(src) * math.sqrt(self.config.d_model)
        x = self.pos_encoding(x)
        x = self.embedding_dropout(x)

        enc_output, aux_loss = self.encoder(x, src_mask)

        return enc_output, aux_loss

    def decode(self, tgt: torch.Tensor, enc_output: torch.Tensor,
               src_mask: Optional[torch.Tensor] = None,
               tgt_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.tgt_embedding(tgt) * math.sqrt(self.config.d_model)
        x = self.pos_encoding(x)
        x = self.embedding_dropout(x)

        dec_output, aux_loss = self.decoder(x, enc_output, src_mask, tgt_mask)

        return dec_output, aux_loss

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_output, enc_aux_loss = self.encode(src, src_mask)

        dec_output, dec_aux_loss = self.decode(tgt, enc_output, src_mask, tgt_mask)

        logits = self.output_proj(dec_output)

        total_aux_loss = enc_aux_loss + dec_aux_loss

        return logits, total_aux_loss

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        expert_params = 0
        for layer in self.encoder.layers:
            if hasattr(layer.ffn, 'experts'):
                expert_params += sum(p.numel() for p in layer.ffn.experts.parameters())
        for layer in self.decoder.layers:
            if hasattr(layer.ffn, 'experts'):
                expert_params += sum(p.numel() for p in layer.ffn.experts.parameters())

        return {
            'total': total,
            'trainable': trainable,
            'expert_params': expert_params,
            'non_expert_params': total - expert_params
        }

def create_padding_mask(seq: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask

def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
    mask = mask.unsqueeze(0).unsqueeze(1)
    return mask

def create_masks(src: torch.Tensor, tgt: torch.Tensor,
                pad_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    src_mask = create_padding_mask(src, pad_idx)

    tgt_len = tgt.size(1)
    tgt_causal_mask = create_causal_mask(tgt_len, tgt.device)

    tgt_pad_mask = create_padding_mask(tgt, pad_idx)

    tgt_mask = tgt_causal_mask & tgt_pad_mask

    return src_mask, tgt_mask

def print_model_summary(model: MoETransformer):

    param_counts = model.count_parameters()

    print("\n" + "="*80)
    print("MoE Transformer Model Summary")
    print("="*80)

    print(f"\nArchitecture:")
    print(f"  Model Dimension:       {model.config.d_model}")
    print(f"  Number of Heads:       {model.config.n_heads}")
    print(f"  Number of Layers:      {model.config.n_layers}")
    print(f"  FFN Dimension:         {model.config.d_ff}")
    print(f"  Vocabulary Size:       {model.config.vocab_size}")

    print(f"\nMoE Configuration:")
    print(f"  Number of Experts:     {model.config.num_experts}")
    print(f"  Top-k:                 {model.config.k_top}")
    print(f"  Routing Algorithm:     {model.config.routing_algorithm}")
    print(f"  Load Balancing:        {model.config.use_load_balancing}")
    print(f"  Capacity Factor:       {model.config.expert_capacity_factor}")

    print(f"\nParameters:")
    print(f"  Total:                 {param_counts['total']:,}")
    print(f"  Trainable:             {param_counts['trainable']:,}")
    print(f"  Expert Params:         {param_counts['expert_params']:,}")
    print(f"  Non-Expert Params:     {param_counts['non_expert_params']:,}")
    print(f"  Trainable %:           {100 * param_counts['trainable'] / param_counts['total']:.2f}%")

    print(f"\nMemory Estimate:")
    memory_mb = param_counts['total'] * 4 / (1024 ** 2)
    print(f"  Model Size (fp32):     {memory_mb:.2f} MB")
    print(f"  Model Size (bf16):     {memory_mb / 2:.2f} MB")

    print("="*80)

def test_transformer():

    print("\n" + "="*80)
    print("Testing Complete MoE Transformer")
    print("="*80)

    config = MoEConfig(
        d_model=128,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        num_experts=4,
        k_top=2,
        vocab_size=1000,
        routing_algorithm="topk",
        use_load_balancing=True,
        use_mixed_precision=True
    )

    model = MoETransformer(config)
    print_model_summary(model)

    batch_size = 2
    src_len = 10
    tgt_len = 8

    src = torch.randint(0, config.vocab_size, (batch_size, src_len))
    tgt = torch.randint(0, config.vocab_size, (batch_size, tgt_len))

    print(f"\nTesting forward pass:")
    print(f"  Source shape: {src.shape}")
    print(f"  Target shape: {tgt.shape}")

    src_mask, tgt_mask = create_masks(src, tgt, pad_idx=0)

    logits, aux_loss = model(src, tgt, src_mask, tgt_mask)

    print(f"\nOutput:")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Aux loss: {aux_loss.item():.6f}")

    enc_output, enc_aux_loss = model.encode(src, src_mask)
    print(f"\nEncoder output:")
    print(f"  Shape: {enc_output.shape}")
    print(f"  Aux loss: {enc_aux_loss.item():.6f}")

    dec_output, dec_aux_loss = model.decode(tgt, enc_output, src_mask, tgt_mask)
    print(f"\nDecoder output:")
    print(f"  Shape: {dec_output.shape}")
    print(f"  Aux loss: {dec_aux_loss.item():.6f}")

    print("\n✓ All transformer tests passed!")
    print("="*80)

if __name__ == "__main__":
    test_transformer()

    print("\n" + "="*80)
    print("Creating Models with Different Routing Algorithms")
    print("="*80)

    config_topk = MoEConfig(
        num_experts=8,
        k_top=2,
        routing_algorithm="topk",
        use_load_balancing=True,
        use_mixed_precision=True
    )
    model_topk = MoETransformer(config_topk)
    print(f"\n1. TopK Routing Model:")
    print(f"   Parameters: {model_topk.count_parameters()['total']:,}")

    config_hash = MoEConfig(
        num_experts=8,
        routing_algorithm="hash",
        use_load_balancing=True,
        use_mixed_precision=True
    )
    model_hash = MoETransformer(config_hash)
    print(f"\n2. Hash Routing Model:")
    print(f"   Parameters: {model_hash.count_parameters()['total']:,}")

    config_no_lb = MoEConfig(
        num_experts=8,
        k_top=2,
        routing_algorithm="topk",
        use_load_balancing=False,
        use_mixed_precision=True
    )
    model_no_lb = MoETransformer(config_no_lb)
    print(f"\n3. Without Load Balancing:")
    print(f"   Parameters: {model_no_lb.count_parameters()['total']:,}")

    print("\n" + "="*80)
