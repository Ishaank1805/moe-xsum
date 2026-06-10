# From-scratch Grouped-Query Attention module and MoE transformer layers.
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

from moe_xsum.config import MoEConfig
from moe_xsum.moe import SparseMoELayer

class GroupedQueryAttention(nn.Module):

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, dropout: float = 0.1):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_groups = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim)

        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)

        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = query.size(0)

        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        K = K.view(batch_size, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)

        K = K.repeat_interleave(self.num_groups, dim=1)
        V = V.repeat_interleave(self.num_groups, dim=1)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        output = torch.matmul(attn, V)

        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        output = self.out_proj(output)

        return output

class TransformerEncoderLayerGQA(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()

        self.attention = GroupedQueryAttention(
            config.d_model,
            config.n_heads,
            config.num_kv_heads,
            config.dropout
        )

        self.ffn = SparseMoELayer(config)

        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:

        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        ffn_output, aux_loss = self.ffn(x)
        x = self.norm2(x + ffn_output)

        return x, aux_loss

class TransformerDecoderLayerGQA(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()

        self.self_attention = GroupedQueryAttention(
            config.d_model,
            config.n_heads,
            config.num_kv_heads,
            config.dropout
        )

        self.cross_attention = GroupedQueryAttention(
            config.d_model,
            config.n_heads,
            config.num_kv_heads,
            config.dropout
        )

        self.ffn = SparseMoELayer(config)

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

        ffn_output, aux_loss = self.ffn(x)
        x = self.norm3(x + ffn_output)

        return x, aux_loss

class MoETransformerGQA(nn.Module):

    def __init__(self, config: MoEConfig):
        super().__init__()

        assert config.use_gqa, "Config must have use_gqa=True"

        self.config = config

        self.src_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.tgt_embedding = nn.Embedding(config.vocab_size, config.d_model)

        from moe_xsum.models.transformer import PositionalEncoding
        self.pos_encoding = PositionalEncoding(config.d_model, config.max_seq_length)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayerGQA(config)
            for _ in range(config.n_layers)
        ])

        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayerGQA(config)
            for _ in range(config.n_layers)
        ])

        self.output_proj = nn.Linear(config.d_model, config.vocab_size)

        self.embedding_dropout = nn.Dropout(config.dropout)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p, gain=self.config.init_scale)

    def encode(self, src, src_mask=None):
        x = self.src_embedding(src) * math.sqrt(self.config.d_model)
        x = self.pos_encoding(x)
        x = self.embedding_dropout(x)

        total_aux_loss = 0.0
        for layer in self.encoder_layers:
            x, aux_loss = layer(x, src_mask)
            total_aux_loss += aux_loss

        return x, total_aux_loss

    def decode(self, tgt, enc_output, src_mask=None, tgt_mask=None):
        x = self.tgt_embedding(tgt) * math.sqrt(self.config.d_model)
        x = self.pos_encoding(x)
        x = self.embedding_dropout(x)

        total_aux_loss = 0.0
        for layer in self.decoder_layers:
            x, aux_loss = layer(x, enc_output, src_mask, tgt_mask)
            total_aux_loss += aux_loss

        return x, total_aux_loss

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_output, enc_aux_loss = self.encode(src, src_mask)
        dec_output, dec_aux_loss = self.decode(tgt, enc_output, src_mask, tgt_mask)
        logits = self.output_proj(dec_output)
        total_aux_loss = enc_aux_loss + dec_aux_loss
        return logits, total_aux_loss

def compare_gqa_vs_mha(d_model: int = 512, num_heads: int = 8, num_kv_heads: int = 2):

    from moe_xsum.models.transformer import MultiHeadAttention

    print("\n" + "="*80)
    print("GQA vs MHA Parameter Comparison")
    print("="*80)

    mha = MultiHeadAttention(d_model, num_heads)
    gqa = GroupedQueryAttention(d_model, num_heads, num_kv_heads)

    mha_params = sum(p.numel() for p in mha.parameters())
    gqa_params = sum(p.numel() for p in gqa.parameters())

    print(f"\nConfiguration:")
    print(f"  d_model: {d_model}")
    print(f"  num_heads: {num_heads}")
    print(f"  num_kv_heads (GQA): {num_kv_heads}")
    print(f"  groups: {num_heads // num_kv_heads}")

    print(f"\nParameters:")
    print(f"  MHA:  {mha_params:,}")
    print(f"  GQA:  {gqa_params:,}")
    print(f"  Reduction: {mha_params - gqa_params:,} ({100*(1-gqa_params/mha_params):.2f}%)")

    print(f"\nProjection sizes:")
    print(f"  MHA - Q: {d_model} → {num_heads * (d_model // num_heads)}")
    print(f"  MHA - K: {d_model} → {num_heads * (d_model // num_heads)}")
    print(f"  MHA - V: {d_model} → {num_heads * (d_model // num_heads)}")

    print(f"\n  GQA - Q: {d_model} → {num_heads * (d_model // num_heads)}")
    print(f"  GQA - K: {d_model} → {num_kv_heads * (d_model // num_heads)}")
    print(f"  GQA - V: {d_model} → {num_kv_heads * (d_model // num_heads)}")

    print("="*80)

def test_gqa_forward_pass():

    print("\n" + "="*80)
    print("Testing GQA Forward Pass")
    print("="*80)

    d_model = 512
    num_heads = 8
    num_kv_heads = 2
    batch_size = 2
    seq_len = 10

    gqa = GroupedQueryAttention(d_model, num_heads, num_kv_heads)

    x = torch.randn(batch_size, seq_len, d_model)

    print(f"\nInput shape: {x.shape}")

    output = gqa(x, x, x)

    print(f"Output shape: {output.shape}")
    assert output.shape == x.shape, "Output shape mismatch!"

    mask = torch.ones(batch_size, 1, seq_len, seq_len).bool()
    output_masked = gqa(x, x, x, mask)

    print(f"Output (with mask) shape: {output_masked.shape}")

    print("\n✓ GQA forward pass test passed!")
    print("="*80)

def compare_gqa_models():

    from moe_xsum.models.transformer import MoETransformer

    print("\n" + "="*80)
    print("Comparing Full Models: GQA vs MHA")
    print("="*80)

    config_mha = MoEConfig(
        d_model=512,
        n_heads=8,
        n_layers=6,
        num_experts=8,
        use_gqa=False
    )

    config_gqa = MoEConfig(
        d_model=512,
        n_heads=8,
        num_kv_heads=2,
        n_layers=6,
        num_experts=8,
        use_gqa=True
    )

    model_mha = MoETransformer(config_mha)
    model_gqa = MoETransformerGQA(config_gqa)

    mha_params = sum(p.numel() for p in model_mha.parameters())
    gqa_params = sum(p.numel() for p in model_gqa.parameters())

    print(f"\nFull Model Parameters:")
    print(f"  MHA Model:  {mha_params:,}")
    print(f"  GQA Model:  {gqa_params:,}")
    print(f"  Reduction:  {mha_params - gqa_params:,} ({100*(1-gqa_params/mha_params):.2f}%)")

    mha_memory = mha_params * 4 / (1024**2)
    gqa_memory = gqa_params * 4 / (1024**2)

    print(f"\nMemory Estimate (float32):")
    print(f"  MHA Model:  {mha_memory:.2f} MB")
    print(f"  GQA Model:  {gqa_memory:.2f} MB")
    print(f"  Savings:    {mha_memory - gqa_memory:.2f} MB")

    print(f"\nKV Cache Size per layer (for seq_len=400):")
    seq_len = 400
    kv_cache_mha = 2 * config_mha.n_heads * seq_len * (config_mha.d_model // config_mha.n_heads) * 4 / 1024
    kv_cache_gqa = 2 * config_gqa.num_kv_heads * seq_len * (config_gqa.d_model // config_gqa.n_heads) * 4 / 1024

    print(f"  MHA:        {kv_cache_mha:.2f} KB")
    print(f"  GQA:        {kv_cache_gqa:.2f} KB")
    print(f"  Reduction:  {100*(1-kv_cache_gqa/kv_cache_mha):.2f}%")

    print("="*80)

def train_gqa_model(config: MoEConfig, output_dir: str = './outputs/bonus2/gqa'):

    assert config.use_gqa, "Config must have use_gqa=True for this function"

    print("\n" + "="*80)
    print("BONUS TASK 2: Training Model with GQA")
    print("="*80)

    from moe_xsum.training.trainer import train_moe_model
    from moe_xsum.data.dataset import prepare_dataloaders

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = MoETransformerGQA(config).to(device)

    print(f"\nGQA Model created:")
    params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {params:,}")
    print(f"  GQA heads: {config.n_heads} Q heads, {config.num_kv_heads} KV heads")

    print("\n✓ Use train.py with GQA config to train this model")
    print(f"  Config: use_gqa=True, num_kv_heads={config.num_kv_heads}")

    return model

if __name__ == "__main__":
    print("BONUS TASK 2: Grouped Query Attention")
    print("="*80)

    compare_gqa_vs_mha(d_model=512, num_heads=8, num_kv_heads=2)

    test_gqa_forward_pass()

    compare_gqa_models()

    print("\n" + "="*80)
    print("Testing Different GQA Configurations")
    print("="*80)

    configs = [
        (8, 8, "Standard MHA"),
        (8, 4, "GQA (4 KV heads)"),
        (8, 2, "GQA (2 KV heads)"),
        (8, 1, "Multi-Query Attention"),
    ]

    for num_heads, num_kv_heads, name in configs:
        if num_kv_heads == num_heads:
            from moe_xsum.models.transformer import MultiHeadAttention
            attn = MultiHeadAttention(512, num_heads)
        else:
            attn = GroupedQueryAttention(512, num_heads, num_kv_heads)

        params = sum(p.numel() for p in attn.parameters())
        print(f"{name:30} - {params:,} parameters")

    print("\n✅ Bonus Task 2 module complete!")
