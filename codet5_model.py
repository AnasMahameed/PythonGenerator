"""
codet5_model.py
===============
A from-scratch implementation of the T5 / CodeT5-small architecture in PyTorch.

CodeT5-small IS a T5 model (encoder-decoder Transformer) with ~60M parameters,
specialized for code only by its tokenizer and its pretraining data. The network
below reproduces the T5 architecture itself:

  - Encoder: N blocks of [self-attention -> feed-forward], pre-norm + residuals.
  - Decoder: N blocks of [masked self-attention -> cross-attention -> feed-forward].
  - Relative position bias added to attention scores (NOT absolute pos embeddings).
  - T5-style LayerNorm (scale only, no bias, no mean subtraction).
  - No bias terms in linear layers. Tied input/output embeddings.

Default hyperparameters below match codet5-small:
  d_model=512, d_ff=2048, num_layers=6 (each side), num_heads=8, d_kv=64.

------------------------------------------------------------------
TWO WAYS TO USE THIS FILE:

1) Random init (pure from-scratch, must be trained a long time on lots of data):
       from codet5_model import build_codet5_small
       model = build_codet5_small(vocab_size=tokenizer.vocab_size)

2) Load the REAL pretrained CodeT5 weights into this architecture (recommended,
   so your existing training script still converges quickly):
       from codet5_model import from_pretrained_codet5
       model = from_pretrained_codet5("Salesforce/codet5-small")

Option 2 gives you this hand-written architecture but with Salesforce's trained
weights copied in, so fine-tuning behaves like before. Option 1 is for learning /
demonstrating the architecture end to end.
------------------------------------------------------------------
"""

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ======================================================================
# CONFIG
# ======================================================================
@dataclass
class T5Config:
    vocab_size: int = 32100          # codet5-small vocab
    d_model: int = 512               # hidden size
    d_kv: int = 64                   # size per attention head
    d_ff: int = 2048                 # feed-forward inner size
    num_layers: int = 6              # encoder blocks (decoder uses the same count)
    num_heads: int = 8               # attention heads
    dropout: float = 0.1
    layer_norm_eps: float = 1e-6
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    pad_token_id: int = 0
    eos_token_id: int = 1
    decoder_start_token_id: int = 0  # T5 starts decoding from pad


# ======================================================================
# T5 LAYER NORM  (scale only — no bias, no mean subtraction)
# ======================================================================
class T5LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        # RMS-style: divide by root-mean-square of the activations, then scale.
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(self.weight.dtype)


# ======================================================================
# FEED-FORWARD
# ======================================================================
class T5FeedForward(nn.Module):
    def __init__(self, cfg: T5Config):
        super().__init__()
        self.wi = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wo = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layer_norm = T5LayerNorm(cfg.d_model, cfg.layer_norm_eps)

    def forward(self, x):
        h = self.layer_norm(x)
        h = self.wo(self.dropout(F.relu(self.wi(h))))
        return x + self.dropout(h)


# ======================================================================
# RELATIVE POSITION BIAS  (T5's replacement for positional encodings)
# ======================================================================
def relative_position_bucket(relative_position, bidirectional, num_buckets, max_distance):
    """Map a relative distance to a bucket id (T5 scheme)."""
    ret = 0
    n = -relative_position
    if bidirectional:
        num_buckets //= 2
        ret += (n < 0).long() * num_buckets
        n = torch.abs(n)
    else:
        n = torch.maximum(n, torch.zeros_like(n))
    max_exact = num_buckets // 2
    is_small = n < max_exact
    val_if_large = max_exact + (
        torch.log(n.float() / max_exact)
        / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)
    ).long()
    val_if_large = torch.minimum(val_if_large, torch.full_like(val_if_large, num_buckets - 1))
    ret += torch.where(is_small, n, val_if_large)
    return ret


class T5Attention(nn.Module):
    def __init__(self, cfg: T5Config, has_relative_bias=False, bidirectional=True):
        super().__init__()
        self.d_model = cfg.d_model
        self.num_heads = cfg.num_heads
        self.d_kv = cfg.d_kv
        self.inner = cfg.num_heads * cfg.d_kv
        self.bidirectional = bidirectional

        self.q = nn.Linear(cfg.d_model, self.inner, bias=False)
        self.k = nn.Linear(cfg.d_model, self.inner, bias=False)
        self.v = nn.Linear(cfg.d_model, self.inner, bias=False)
        self.o = nn.Linear(self.inner, cfg.d_model, bias=False)

        self.has_relative_bias = has_relative_bias
        if has_relative_bias:
            self.relative_attention_bias = nn.Embedding(
                cfg.relative_attention_num_buckets, cfg.num_heads
            )
        self.num_buckets = cfg.relative_attention_num_buckets
        self.max_distance = cfg.relative_attention_max_distance
        self.dropout = nn.Dropout(cfg.dropout)

    def compute_bias(self, qlen, klen, device):
        ctx = torch.arange(qlen, device=device)[:, None]
        mem = torch.arange(klen, device=device)[None, :]
        rel = mem - ctx
        buckets = relative_position_bucket(
            rel, self.bidirectional, self.num_buckets, self.max_distance
        )
        values = self.relative_attention_bias(buckets)         # (qlen, klen, heads)
        return values.permute(2, 0, 1).unsqueeze(0)            # (1, heads, qlen, klen)

    def shape(self, x, bsz):
        return x.view(bsz, -1, self.num_heads, self.d_kv).transpose(1, 2)

    def forward(self, hidden, key_value=None, mask=None, position_bias=None):
        bsz, qlen = hidden.shape[:2]
        kv = hidden if key_value is None else key_value
        klen = kv.shape[1]

        q = self.shape(self.q(hidden), bsz)
        k = self.shape(self.k(kv), bsz)
        v = self.shape(self.v(kv), bsz)

        scores = torch.matmul(q, k.transpose(-1, -2))   # NOTE: T5 does NOT scale by sqrt(d)

        if position_bias is None and self.has_relative_bias:
            position_bias = self.compute_bias(qlen, klen, hidden.device)
            if mask is not None:
                position_bias = position_bias + mask
        elif position_bias is None:
            position_bias = torch.zeros(1, self.num_heads, qlen, klen, device=hidden.device)
            if mask is not None:
                position_bias = position_bias + mask

        scores = scores + position_bias
        attn = F.softmax(scores.float(), dim=-1).type_as(scores)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, qlen, self.inner)
        out = self.o(out)
        return out, position_bias


class T5SelfAttentionLayer(nn.Module):
    def __init__(self, cfg, has_relative_bias, bidirectional):
        super().__init__()
        self.layer_norm = T5LayerNorm(cfg.d_model, cfg.layer_norm_eps)
        self.attn = T5Attention(cfg, has_relative_bias, bidirectional)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, mask=None, position_bias=None):
        h = self.layer_norm(x)
        out, position_bias = self.attn(h, mask=mask, position_bias=position_bias)
        return x + self.dropout(out), position_bias


class T5CrossAttentionLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layer_norm = T5LayerNorm(cfg.d_model, cfg.layer_norm_eps)
        self.attn = T5Attention(cfg, has_relative_bias=False, bidirectional=True)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, kv, mask=None, position_bias=None):
        h = self.layer_norm(x)
        out, position_bias = self.attn(h, key_value=kv, mask=mask, position_bias=position_bias)
        return x + self.dropout(out), position_bias


# ======================================================================
# ENCODER / DECODER BLOCKS
# ======================================================================
class T5EncoderBlock(nn.Module):
    def __init__(self, cfg, has_relative_bias):
        super().__init__()
        self.self_attn = T5SelfAttentionLayer(cfg, has_relative_bias, bidirectional=True)
        self.ff = T5FeedForward(cfg)

    def forward(self, x, mask=None, position_bias=None):
        x, position_bias = self.self_attn(x, mask=mask, position_bias=position_bias)
        x = self.ff(x)
        return x, position_bias


class T5DecoderBlock(nn.Module):
    def __init__(self, cfg, has_relative_bias):
        super().__init__()
        self.self_attn = T5SelfAttentionLayer(cfg, has_relative_bias, bidirectional=False)
        self.cross_attn = T5CrossAttentionLayer(cfg)
        self.ff = T5FeedForward(cfg)

    def forward(self, x, enc, self_mask=None, cross_mask=None,
                self_bias=None, cross_bias=None):
        x, self_bias = self.self_attn(x, mask=self_mask, position_bias=self_bias)
        x, cross_bias = self.cross_attn(x, enc, mask=cross_mask, position_bias=cross_bias)
        x = self.ff(x)
        return x, self_bias, cross_bias


class T5Stack(nn.Module):
    def __init__(self, cfg, is_decoder):
        super().__init__()
        self.is_decoder = is_decoder
        block = T5DecoderBlock if is_decoder else T5EncoderBlock
        # only the first block computes relative bias; the rest reuse it
        self.blocks = nn.ModuleList(
            [block(cfg, has_relative_bias=(i == 0)) for i in range(cfg.num_layers)]
        )
        self.final_norm = T5LayerNorm(cfg.d_model, cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, hidden, attn_mask=None, enc_hidden=None, enc_mask=None):
        hidden = self.dropout(hidden)
        self_bias = cross_bias = None
        if self.is_decoder:
            for blk in self.blocks:
                hidden, self_bias, cross_bias = blk(
                    hidden, enc_hidden, self_mask=attn_mask, cross_mask=enc_mask,
                    self_bias=self_bias, cross_bias=cross_bias,
                )
        else:
            pos_bias = None
            for blk in self.blocks:
                hidden, pos_bias = blk(hidden, mask=attn_mask, position_bias=pos_bias)
        return self.final_norm(self.dropout(hidden))


# ======================================================================
# FULL MODEL
# ======================================================================
class CodeT5(nn.Module):
    """T5 encoder-decoder with tied embeddings and an LM head.

    Note on weight tying: lm_head.weight and shared.weight are the SAME tensor
    (standard T5). The HF Trainer's default safetensors saver rejects shared
    tensors, so the training script sets save_safetensors=False (regular .bin
    format handles tied weights correctly). On load we re-tie them.
    """

    # Tells HF-style savers these keys are tied (harmless if unused).
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, cfg: T5Config):
        super().__init__()
        self.cfg = cfg
        self.shared = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.encoder = T5Stack(cfg, is_decoder=False)
        self.decoder = T5Stack(cfg, is_decoder=True)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # tie weights (input embedding == output projection)
        self.lm_head.weight = self.shared.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=1.0)

    def tie_weights(self):
        """Re-point the LM head at the shared embedding (call after loading)."""
        self.lm_head.weight = self.shared.weight

    # --- mask helpers ---
    @staticmethod
    def _ext_mask(mask):
        """(bsz, len) 1/0 -> (bsz, 1, 1, len) additive mask with -inf on padding."""
        m = mask[:, None, None, :].to(torch.float32)
        return (1.0 - m) * torch.finfo(torch.float32).min

    def _causal_mask(self, ids):
        bsz, L = ids.shape
        causal = torch.tril(torch.ones(L, L, device=ids.device))
        causal = causal[None, None, :, :]
        return (1.0 - causal) * torch.finfo(torch.float32).min

    def _shift_right(self, labels):
        """Prepend decoder_start_token_id, drop the last token (T5 teacher forcing)."""
        start = self.cfg.decoder_start_token_id
        shifted = labels.new_zeros(labels.shape)
        shifted[:, 1:] = labels[:, :-1].clone()
        shifted[:, 0] = start
        shifted.masked_fill_(shifted == -100, self.cfg.pad_token_id)
        return shifted

    def encode(self, input_ids, attention_mask):
        x = self.shared(input_ids)
        enc_mask = self._ext_mask(attention_mask)
        return self.encoder(x, attn_mask=enc_mask)

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                decoder_input_ids=None, encoder_outputs=None):
        if attention_mask is None and input_ids is not None:
            attention_mask = (input_ids != self.cfg.pad_token_id).long()

        if encoder_outputs is None:
            encoder_outputs = self.encode(input_ids, attention_mask)

        if decoder_input_ids is None:
            assert labels is not None, "Need labels or decoder_input_ids"
            decoder_input_ids = self._shift_right(labels)

        dec_x = self.shared(decoder_input_ids)
        self_mask = self._causal_mask(decoder_input_ids)
        cross_mask = self._ext_mask(attention_mask)
        dec = self.decoder(dec_x, attn_mask=self_mask,
                           enc_hidden=encoder_outputs, enc_mask=cross_mask)

        # T5 scales the decoder output by d_model^-0.5 before the (tied) LM head
        dec = dec * (self.cfg.d_model ** -0.5)
        logits = self.lm_head(dec)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits, "encoder_outputs": encoder_outputs}

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, max_length=192,
                 eos_token_id=None, **kwargs):
        """Greedy decoding. (Beam search is left to the HF model in inference.)"""
        eos_token_id = eos_token_id or self.cfg.eos_token_id
        if attention_mask is None:
            attention_mask = (input_ids != self.cfg.pad_token_id).long()
        enc = self.encode(input_ids, attention_mask)
        bsz = input_ids.size(0)
        dec = torch.full((bsz, 1), self.cfg.decoder_start_token_id,
                         dtype=torch.long, device=input_ids.device)
        for _ in range(max_length):
            out = self.forward(attention_mask=attention_mask,
                               decoder_input_ids=dec, encoder_outputs=enc)
            next_tok = out["logits"][:, -1, :].argmax(-1, keepdim=True)
            dec = torch.cat([dec, next_tok], dim=1)
            if (next_tok == eos_token_id).all():
                break
        return dec


# ======================================================================
# BUILDERS
# ======================================================================
def build_codet5_small(vocab_size=32100, **overrides):
    """Random-init CodeT5-small architecture."""
    cfg = T5Config(vocab_size=vocab_size, **overrides)
    return CodeT5(cfg)


def from_pretrained_codet5(name="Salesforce/codet5-small"):
    """
    Build THIS architecture but copy in the real Salesforce pretrained weights,
    so fine-tuning converges as it did before. Requires `transformers`.

    Returns (model, tokenizer).
    """
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    hf = AutoModelForSeq2SeqLM.from_pretrained(name, use_safetensors=True)
    tok = AutoTokenizer.from_pretrained(name, use_fast=False)

    hf_cfg = hf.config
    cfg = T5Config(
        vocab_size=hf_cfg.vocab_size,
        d_model=hf_cfg.d_model,
        d_kv=hf_cfg.d_kv,
        d_ff=hf_cfg.d_ff,
        num_layers=hf_cfg.num_layers,
        num_heads=hf_cfg.num_heads,
        relative_attention_num_buckets=hf_cfg.relative_attention_num_buckets,
        relative_attention_max_distance=getattr(hf_cfg, "relative_attention_max_distance", 128),
        pad_token_id=hf_cfg.pad_token_id,
        eos_token_id=hf_cfg.eos_token_id,
        decoder_start_token_id=hf_cfg.decoder_start_token_id,
    )
    model = CodeT5(cfg)
    _copy_hf_weights(hf, model)
    return model, tok


def _copy_hf_weights(hf, ours):
    """Map HuggingFace T5 parameter names onto our module names."""
    h = hf.state_dict()
    new = ours.state_dict()

    def setp(dst, src):
        if dst in new and src in h and new[dst].shape == h[src].shape:
            new[dst] = h[src].clone()
            return True
        return False

    setp("shared.weight", "shared.weight")

    for side, hf_side in [("encoder", "encoder"), ("decoder", "decoder")]:
        n_layers = ours.cfg.num_layers
        for i in range(n_layers):
            base_o = f"{side}.blocks.{i}"
            base_h = f"{hf_side}.block.{i}"

            # self-attention (HF layer .0)
            setp(f"{base_o}.self_attn.attn.q.weight", f"{base_h}.layer.0.SelfAttention.q.weight")
            setp(f"{base_o}.self_attn.attn.k.weight", f"{base_h}.layer.0.SelfAttention.k.weight")
            setp(f"{base_o}.self_attn.attn.v.weight", f"{base_h}.layer.0.SelfAttention.v.weight")
            setp(f"{base_o}.self_attn.attn.o.weight", f"{base_h}.layer.0.SelfAttention.o.weight")
            setp(f"{base_o}.self_attn.layer_norm.weight", f"{base_h}.layer.0.layer_norm.weight")
            if i == 0:
                setp(f"{base_o}.self_attn.attn.relative_attention_bias.weight",
                     f"{base_h}.layer.0.SelfAttention.relative_attention_bias.weight")

            if side == "decoder":
                # cross-attention (HF layer .1), then FF (HF layer .2)
                setp(f"{base_o}.cross_attn.attn.q.weight", f"{base_h}.layer.1.EncDecAttention.q.weight")
                setp(f"{base_o}.cross_attn.attn.k.weight", f"{base_h}.layer.1.EncDecAttention.k.weight")
                setp(f"{base_o}.cross_attn.attn.v.weight", f"{base_h}.layer.1.EncDecAttention.v.weight")
                setp(f"{base_o}.cross_attn.attn.o.weight", f"{base_h}.layer.1.EncDecAttention.o.weight")
                setp(f"{base_o}.cross_attn.layer_norm.weight", f"{base_h}.layer.1.layer_norm.weight")
                setp(f"{base_o}.ff.wi.weight", f"{base_h}.layer.2.DenseReluDense.wi.weight")
                setp(f"{base_o}.ff.wo.weight", f"{base_h}.layer.2.DenseReluDense.wo.weight")
                setp(f"{base_o}.ff.layer_norm.weight", f"{base_h}.layer.2.layer_norm.weight")
            else:
                setp(f"{base_o}.ff.wi.weight", f"{base_h}.layer.1.DenseReluDense.wi.weight")
                setp(f"{base_o}.ff.wo.weight", f"{base_h}.layer.1.DenseReluDense.wo.weight")
                setp(f"{base_o}.ff.layer_norm.weight", f"{base_h}.layer.1.layer_norm.weight")

        setp(f"{side}.final_norm.weight", f"{hf_side}.final_layer_norm.weight")

    new["lm_head.weight"] = new["shared.weight"]
    ours.load_state_dict(new)


if __name__ == "__main__":
    # quick smoke test with random init
    m = build_codet5_small(vocab_size=32100)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"Built CodeT5-small architecture: {n_params/1e6:.1f}M parameters")
    ids = torch.randint(0, 32100, (2, 10))
    labels = torch.randint(0, 32100, (2, 12))
    out = m(input_ids=ids, labels=labels)
    print("logits:", tuple(out["logits"].shape), "| loss:", round(out["loss"].item(), 3))