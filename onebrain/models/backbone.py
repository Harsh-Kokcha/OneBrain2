"""Perception + language backbones.

Interface: backbone(images uint8 (B,3,S,S), tasks list[str]) -> (features (B,L,D), valid_mask (B,L))

* SmolVLMBackbone: a pretrained vision-language model (default HuggingFaceTB/SmolVLM2-256M).
  Supports three fine-tuning modes for the ablation: frozen / lora / full. Like SmolVLA, the
  language model can be truncated to its first `num_layers` layers: middle-layer features are
  cheaper and often work as well as the last layer for action prediction.
* ScratchCNNBackbone: small CNN + hashed bag-of-words trained from scratch. Used for the
  "does the pretrained VLM help at all?" ablation and for fast CPU tests.
"""
from __future__ import annotations

import zlib

import torch
from torch import nn


class ScratchCNNBackbone(nn.Module):
    def __init__(self, d_model: int = 256, grid: int = 4, vocab: int = 4096, **_):
        super().__init__()
        self.out_dim = d_model
        self.vocab = vocab
        ch = [32, 64, 128, d_model]
        layers, c_in = [], 3
        for c in ch:
            layers += [nn.Conv2d(c_in, c, 3, stride=2, padding=1), nn.GroupNorm(8, c), nn.GELU()]
            c_in = c
        self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(grid))
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, d_model))
        self.word_emb = nn.EmbeddingBag(vocab, d_model, mode="mean")

    def _hash_words(self, tasks: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
        ids, offsets = [], []
        for t in tasks:
            offsets.append(len(ids))
            words = t.lower().split() or ["<empty>"]
            ids.extend(zlib.crc32(w.encode()) % self.vocab for w in words)
        return torch.tensor(ids, device=device), torch.tensor(offsets, device=device)

    def forward(self, images: torch.Tensor, tasks: list[str]):
        x = images.float() / 255.0
        x = (x - 0.5) / 0.25
        f = self.cnn(x).flatten(2).transpose(1, 2) + self.pos       # (B, g*g, D)
        ids, off = self._hash_words(tasks, images.device)
        w = self.word_emb(ids, off).unsqueeze(1)                     # (B, 1, D)
        feats = torch.cat([f, w], dim=1)
        return feats, torch.ones(feats.shape[:2], dtype=torch.bool, device=images.device)


class SmolVLMBackbone(nn.Module):
    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        finetune: str = "lora",           # frozen | lora | full
        num_layers: int | None = None,    # truncate the LM (None = keep all)
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        train_vision: bool = False,
        image_longest_edge: int = 512,
        dtype: str = "bfloat16",
        **_,
    ):
        super().__init__()
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # older transformers
            from transformers import AutoModelForVision2Seq as AutoVLM

        torch_dtype = getattr(torch, dtype) if torch.cuda.is_available() else torch.float32
        if torch_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            torch_dtype = torch.float32   # e.g. Kaggle T4
        self.processor = AutoProcessor.from_pretrained(model_name)
        ip = self.processor.image_processor
        if hasattr(ip, "do_image_splitting"):
            ip.do_image_splitting = False          # 1 image -> a fixed, small number of tokens
        if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
            ip.size = {"longest_edge": image_longest_edge}

        try:  # transformers >= 4.56 renamed torch_dtype -> dtype
            full = AutoVLM.from_pretrained(model_name, dtype=torch_dtype)
        except TypeError:
            full = AutoVLM.from_pretrained(model_name, torch_dtype=torch_dtype)
        self.vlm = full.model                      # drop the LM head: we only need features
        del full

        text = getattr(self.vlm, "text_model", None) or getattr(self.vlm, "language_model")
        if num_layers is not None and num_layers < len(text.layers):
            text.layers = nn.ModuleList(list(text.layers)[:num_layers])
            text.config.num_hidden_layers = num_layers
        self.out_dim = text.config.hidden_size
        self.finetune = finetune
        self._configure_trainable(finetune, train_vision, lora_r, lora_alpha, lora_dropout)

    def _configure_trainable(self, mode, train_vision, r, alpha, dropout):
        for p in self.vlm.parameters():
            p.requires_grad = False
        if mode == "frozen":
            return
        if mode == "lora":
            from peft import LoraConfig, inject_adapter_in_model

            cfg = LoraConfig(
                r=r,
                lora_alpha=alpha,
                lora_dropout=dropout,
                # regex: only the language model's attention projections, not the vision tower
                target_modules=r".*(text_model|language_model).*\.(q_proj|k_proj|v_proj|o_proj)",
            )
            self.vlm = inject_adapter_in_model(cfg, self.vlm)
            for n, p in self.vlm.named_parameters():
                p.requires_grad = "lora_" in n
        elif mode == "full":
            for n, p in self.vlm.named_parameters():
                is_vision = "vision" in n
                p.requires_grad = train_vision or not is_vision
        else:
            raise ValueError(f"finetune must be frozen|lora|full, got {mode!r}")

    def _prompts(self, tasks: list[str]) -> list[str]:
        prompts = []
        for t in tasks:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t}]}]
            prompts.append(self.processor.apply_chat_template(msgs, add_generation_prompt=False))
        return prompts

    def forward(self, images: torch.Tensor, tasks: list[str]):
        device = next(self.vlm.parameters()).device
        imgs = [[im.permute(1, 2, 0).cpu().numpy()] for im in images]   # HWC uint8
        inputs = self.processor(text=self._prompts(tasks), images=imgs, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(next(self.vlm.parameters()).dtype)
        ctx = torch.no_grad() if self.finetune == "frozen" else torch.enable_grad()
        with ctx:
            out = self.vlm(**inputs, use_cache=False)
        return out.last_hidden_state.float(), inputs["attention_mask"].bool()


def build_backbone(cfg) -> nn.Module:
    kind = cfg.type
    kwargs = {k: v for k, v in dict(cfg).items() if k != "type"}
    if kind == "smolvlm":
        return SmolVLMBackbone(**kwargs)
    if kind == "scratch_cnn":
        return ScratchCNNBackbone(**kwargs)
    raise ValueError(f"unknown backbone {kind!r}")
