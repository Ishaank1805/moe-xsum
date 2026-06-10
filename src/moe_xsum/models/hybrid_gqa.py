# Hybrid BART+MoE model with BART attention replaced by from-scratch GQA.
import torch
import torch.nn as nn
from transformers import BartConfig
from typing import Optional, Tuple

from moe_xsum.config import MoEConfig
from moe_xsum.models.hybrid import create_hybrid_model

class BartGQAAttention(nn.Module):
    def __init__(self, config: BartConfig, num_kv_heads: int):
        super().__init__()
        self.d_model = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = self.d_model // self.num_heads
        self.num_kv_heads = num_kv_heads

        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )

        self.scaling = self.head_dim**-0.5
        self.dropout = config.attention_dropout

        self.q_proj = nn.Linear(self.d_model, self.d_model)

        self.k_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim)

        self.out_proj = nn.Linear(self.d_model, self.d_model)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int, num_heads: int):
        return tensor.view(bsz, seq_len, num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        cache_position: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        is_cross_attention = key_value_states is not None
        bsz, tgt_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states) * self.scaling

        if is_cross_attention:
            key_states = self._shape(self.k_proj(key_value_states), -1, bsz, self.num_kv_heads)
            value_states = self._shape(self.v_proj(key_value_states), -1, bsz, self.num_kv_heads)
        else:
            key_states = self._shape(self.k_proj(hidden_states), -1, bsz, self.num_kv_heads)
            value_states = self._shape(self.v_proj(hidden_states), -1, bsz, self.num_kv_heads)

        query_states = self._shape(query_states, tgt_len, bsz, self.num_heads)

        num_groups = self.num_heads // self.num_kv_heads
        key_states = key_states.repeat_interleave(num_groups, dim=1)
        value_states = value_states.repeat_interleave(num_groups, dim=1)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3))

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)

        if layer_head_mask is not None:
            attn_weights = attn_weights * layer_head_mask

        attn_probs = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)

        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, self.d_model)

        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights if output_attentions else None

def create_hybrid_gqa_model(moe_config: MoEConfig, bart_model_name: str = "facebook/bart-base"):
    print("Creating standard hybrid BART+MoE model as a base...")
    model = create_hybrid_model(moe_config, bart_model_name)
    bart_config = model.config

    print(f"Loading original BART model from {bart_model_name} for attention weights...")
    from transformers import BartForConditionalGeneration
    pretrained_bart = BartForConditionalGeneration.from_pretrained(bart_model_name)

    print("\n" + "="*80)
    print(f"Replacing standard attention with from-scratch GQA (Q: {moe_config.n_heads}, KV: {moe_config.num_kv_heads})...")

    for i, layer in enumerate(model.model.encoder.layers):
        original_attn = pretrained_bart.model.encoder.layers[i].self_attn
        gqa_attn = BartGQAAttention(bart_config, moe_config.num_kv_heads)

        gqa_attn.q_proj.load_state_dict(original_attn.q_proj.state_dict())
        gqa_attn.out_proj.load_state_dict(original_attn.out_proj.state_dict())

        kv_dim = gqa_attn.k_proj.out_features
        gqa_attn.k_proj.weight.data.copy_(original_attn.k_proj.weight.data[:kv_dim, :])
        gqa_attn.k_proj.bias.data.copy_(original_attn.k_proj.bias.data[:kv_dim])
        gqa_attn.v_proj.weight.data.copy_(original_attn.v_proj.weight.data[:kv_dim, :])
        gqa_attn.v_proj.bias.data.copy_(original_attn.v_proj.bias.data[:kv_dim])

        layer.self_attn = gqa_attn

    for i, layer in enumerate(model.model.decoder.layers):
        original_self_attn = pretrained_bart.model.decoder.layers[i].self_attn
        gqa_self_attn = BartGQAAttention(bart_config, moe_config.num_kv_heads)
        gqa_self_attn.q_proj.load_state_dict(original_self_attn.q_proj.state_dict())
        gqa_self_attn.out_proj.load_state_dict(original_self_attn.out_proj.state_dict())
        kv_dim_self = gqa_self_attn.k_proj.out_features
        gqa_self_attn.k_proj.weight.data.copy_(original_self_attn.k_proj.weight.data[:kv_dim_self, :])
        gqa_self_attn.k_proj.bias.data.copy_(original_self_attn.k_proj.bias.data[:kv_dim_self])
        gqa_self_attn.v_proj.weight.data.copy_(original_self_attn.v_proj.weight.data[:kv_dim_self, :])
        gqa_self_attn.v_proj.bias.data.copy_(original_self_attn.v_proj.bias.data[:kv_dim_self])
        layer.self_attn = gqa_self_attn

        original_cross_attn = pretrained_bart.model.decoder.layers[i].encoder_attn
        gqa_cross_attn = BartGQAAttention(bart_config, moe_config.num_kv_heads)
        gqa_cross_attn.q_proj.load_state_dict(original_cross_attn.q_proj.state_dict())
        gqa_cross_attn.out_proj.load_state_dict(original_cross_attn.out_proj.state_dict())
        kv_dim_cross = gqa_cross_attn.k_proj.out_features
        gqa_cross_attn.k_proj.weight.data.copy_(original_cross_attn.k_proj.weight.data[:kv_dim_cross, :])
        gqa_cross_attn.k_proj.bias.data.copy_(original_cross_attn.k_proj.bias.data[:kv_dim_cross])
        gqa_cross_attn.v_proj.weight.data.copy_(original_cross_attn.v_proj.weight.data[:kv_dim_cross, :])
        gqa_cross_attn.v_proj.bias.data.copy_(original_cross_attn.v_proj.bias.data[:kv_dim_cross])
        layer.encoder_attn = gqa_cross_attn

    del pretrained_bart
    print("✓ All attention layers successfully replaced with GQA.")
    print("="*80)

    return model
