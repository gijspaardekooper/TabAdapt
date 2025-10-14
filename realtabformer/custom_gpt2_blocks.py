from transformers.models.gpt2.modeling_gpt2 import GPT2Block
import torch
import torch.nn as nn
from typing import Optional, Tuple, Union


class GPT2BlockWithCrossAttention(GPT2Block):
    def __init__(self, config, layer_idx=None, shared_layer=None, add_cross_attention=False):
        super().__init__(config, layer_idx=layer_idx)
        self.shared_layer = shared_layer  # Reference to the encoder layer to share weights
        print(f"Using attention implementation: {config._attn_implementation}")

    def forward(
            self,
            hidden_states: Optional[torch.FloatTensor],
            layer_past: Optional[Tuple[torch.Tensor]] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            head_mask: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            encoder_attention_mask: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = False,
            output_attentions: Optional[bool] = False,
    ) -> Union[Tuple[torch.Tensor], Optional[Tuple[torch.Tensor, Tuple[torch.FloatTensor, ...]]]]:

        # Use shared encoder layer weights for the initial self-attention and feed-forward
        hidden_states = self.shared_layer(
            hidden_states, layer_past=layer_past, attention_mask=attention_mask,
            head_mask=head_mask, use_cache=use_cache, output_attentions=output_attentions
        )

        # Apply cross-attention only in decoder mode when encoder_hidden_states are provided
        if hasattr(self, 'crossattention') and encoder_hidden_states is not None:
            residual = hidden_states
            hidden_states = self.ln_cross_attn(hidden_states)
            cross_attention_outputs = self.crossattention(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                head_mask=head_mask,
                output_attentions=output_attentions,
            )
            hidden_states = residual + cross_attention_outputs[0]

        # Continue with the rest of the forward pass as defined in GPT2Block
        return super().forward(
            hidden_states,
            layer_past=layer_past,
            attention_mask=attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
