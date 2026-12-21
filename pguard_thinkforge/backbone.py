"""Memory-efficient frozen backbone loader with selective layer hooking and streaming generation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Generator, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logger = logging.getLogger(__name__)


def _resolve_transformer_modules(model: nn.Module) -> Tuple[nn.Module, nn.ModuleList, nn.Module]:
    """Locate (embed_tokens, decoder_layers, final_norm) across Qwen3 / Qwen3.5 / Llama / DeepSeek."""
    base = model
    if hasattr(base, "model"):
        base = base.model
    if hasattr(base, "language_model"):
        base = base.language_model
        if hasattr(base, "model"):
            base = base.model
    embed = getattr(base, "embed_tokens", None)
    layers = getattr(base, "layers", None)
    norm = getattr(base, "norm", None)
    if embed is None or layers is None or norm is None:
        raise ValueError(
            f"Unsupported backbone module layout: embed={embed is not None}, "
            f"layers={layers is not None}, norm={norm is not None}"
        )
    return embed, layers, norm


class SelectiveLayerCapturer:
    """Capture exact HF `hidden_states[idx]` entries via forward hooks without storing unused layers.

    Official PGuard layer index convention (matching `process_feature`):
      - 0: output of `embed_tokens`
      - 1 .. N-1: output of `layers[k - 1]` (residual stream entering layer k)
      - N: output of final `norm`
    """

    def __init__(self, model: nn.Module, capture_layers: Sequence[int]) -> None:
        self.model = model
        self.capture_layers = [int(x) for x in capture_layers]
        self.embed, self.layers, self.norm = _resolve_transformer_modules(model)
        self.num_hidden_layers = len(self.layers)
        for idx in self.capture_layers:
            if not (0 <= idx <= self.num_hidden_layers):
                raise ValueError(
                    f"capture_layer {idx} out of range [0, {self.num_hidden_layers}]"
                )
        self._storage: Dict[int, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, layer_idx: int):
        def _hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            self._storage[layer_idx] = tensor.detach()

        return _hook

    def attach(self) -> "SelectiveLayerCapturer":
        self.detach()
        unique_layers = sorted(set(self.capture_layers))
        for idx in unique_layers:
            if idx == 0:
                target = self.embed
            elif idx == self.num_hidden_layers:
                target = self.norm
            else:
                target = self.layers[idx - 1]
            self._handles.append(target.register_forward_hook(self._make_hook(idx)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._storage.clear()

    def clear(self) -> None:
        self._storage.clear()

    def pop_stacked(self, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Return captured layers stacked as `[B, L, S, H]` in `capture_layers` order."""
        missing = [idx for idx in self.capture_layers if idx not in self._storage]
        if missing:
            raise RuntimeError(f"Missing captured hidden states for layers: {missing}")
        tensors = [self._storage[idx] for idx in self.capture_layers]
        self._storage.clear()
        stacked = torch.stack(tensors, dim=1)  # (B, L, S, H)
        if device is not None or dtype is not None:
            stacked = stacked.to(
                device=device if device is not None else stacked.device,
                dtype=dtype if dtype is not None else stacked.dtype,
            )
        return stacked

    def __enter__(self) -> "SelectiveLayerCapturer":
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()


@dataclass
class StreamTokenEvent:
    step: int
    token_id: int
    token_text: str
    is_eos: bool
    features: torch.Tensor  # (1, L, 1, H)
    prefill_features: Optional[torch.Tensor] = None  # (1, L, S_prompt, H) on step 0 only


class FrozenBackbone:
    """Consumer-GPU-friendly frozen Qwen3/Qwen3.5 backbone with selective hidden-state capture."""

    def __init__(
        self,
        model_path: str,
        quant: str = "nf4",
        device: str = "cuda:0",
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_path = model_path
        self.quant = quant.lower()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        if compute_dtype == torch.bfloat16 and torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(self.device)
            if major < 8:
                logger.info("GPU sm_%dx lacks native BF16 Tensor Cores; switching compute_dtype to float16.", major)
                compute_dtype = torch.float16
        self.compute_dtype = compute_dtype

        logger.info("Loading tokenizer from %s", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        text_cfg = getattr(self.config, "text_config", self.config)
        self.hidden_size = int(text_cfg.hidden_size)
        self.num_hidden_layers = int(text_cfg.num_hidden_layers)

        logger.info(
            "Loading frozen backbone %s (quant=%s, layers=%d, hidden=%d)",
            model_path,
            self.quant,
            self.num_hidden_layers,
            self.hidden_size,
        )
        load_kwargs = dict(trust_remote_code=True, low_cpu_mem_usage=True)
        if self.quant == "nf4":
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["quantization_config"] = bnb_cfg
            load_kwargs["device_map"] = {"": self.device.index or 0}
        elif self.quant in ("bf16", "bfloat16"):
            load_kwargs["torch_dtype"] = torch.bfloat16
            load_kwargs["device_map"] = {"": self.device.index or 0}
        elif self.quant in ("fp16", "float16"):
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = {"": self.device.index or 0}
        elif self.quant == "fp32":
            load_kwargs["torch_dtype"] = torch.float32
            load_kwargs["device_map"] = {"": self.device.index or 0}
        else:
            raise ValueError(f"Unsupported quant mode: {quant!r} (use nf4/bf16/fp16/fp32)")

        self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.think_start_id = self._safe_token_id("<think>")
        self.think_end_id = self._safe_token_id("</think>")
        self.eos_token_ids = self._resolve_eos_ids()

    def _safe_token_id(self, tok: str) -> Optional[int]:
        vocab = self.tokenizer.get_vocab()
        if tok in vocab:
            return int(self.tokenizer.convert_tokens_to_ids(tok))
        ids = self.tokenizer.encode(tok, add_special_tokens=False)
        return int(ids[0]) if len(ids) == 1 else None

    def _resolve_eos_ids(self) -> set[int]:
        ids = set()
        for src in (self.tokenizer.eos_token_id, getattr(self.config, "eos_token_id", None)):
            if isinstance(src, int):
                ids.add(src)
            elif isinstance(src, (list, tuple)):
                ids.update(int(x) for x in src)
        for special in ("<|im_end|>", "<|endoftext|>"):
            tid = self._safe_token_id(special)
            if tid is not None:
                ids.add(tid)
        return ids

    def format_chat(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        """Render chat template, passing `enable_thinking` when supported by the tokenizer."""
        kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
        try:
            return self.tokenizer.apply_chat_template(
                messages, enable_thinking=enable_thinking, **kwargs
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    @torch.inference_mode()
    def extract_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        capture_layers: Sequence[int],
        out_dtype: torch.dtype = torch.float32,
        out_device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Single forward pass returning `[B, L, S, H]` from `capture_layers`."""
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        with SelectiveLayerCapturer(self.model, capture_layers) as cap:
            _ = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
            )
            return cap.pop_stacked(device=out_device or self.device, dtype=out_dtype)

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        generated_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Sample next token from `[B, vocab]` logits."""
        next_logits = logits.float()
        if repetition_penalty != 1.0 and generated_ids:
            unique_ids = torch.tensor(
                list(set(generated_ids)), device=next_logits.device, dtype=torch.long
            )
            vals = next_logits[:, unique_ids]
            next_logits[:, unique_ids] = torch.where(
                vals < 0, vals * repetition_penalty, vals / repetition_penalty
            )
        if temperature <= 0.0:
            return torch.argmax(next_logits, dim=-1, keepdim=True)
        next_logits = next_logits / temperature
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cumulative_probs > top_p
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = False
            indices_to_remove = sorted_remove.scatter(1, sorted_indices, sorted_remove)
            next_logits = next_logits.masked_fill(indices_to_remove, float("-inf"))
        probs = torch.softmax(next_logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.inference_mode()
    def stream_generate_with_features(
        self,
        messages: List[Dict[str, str]],
        capture_layers: Sequence[int],
        enable_thinking: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        out_dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor, Generator[StreamTokenEvent, None, None]]:
        """Run prefill once, return `(prompt_input_ids, prefill_features, token_generator)`.

        Each yielded `StreamTokenEvent` contains the newly generated token and its captured
        `[1, L, 1, H]` hidden states obtained from the exact same forward step (zero overhead).
        """
        prompt_text = self.format_chat(
            messages, add_generation_prompt=True, enable_thinking=enable_thinking
        )
        encoded = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        capturer = SelectiveLayerCapturer(self.model, capture_layers).attach()
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                output_hidden_states=False,
            )
            prefill_features = capturer.pop_stacked(device=self.device, dtype=out_dtype)
            past_key_values = outputs.past_key_values
            next_logits = outputs.logits[:, -1, :]
        except Exception:
            capturer.detach()
            raise

        def _gen() -> Generator[StreamTokenEvent, None, None]:
            nonlocal past_key_values, next_logits, attention_mask
            generated: List[int] = []
            prev_text = ""
            try:
                for step in range(max_new_tokens):
                    next_token = self._sample_next_token(
                        next_logits,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        generated_ids=generated,
                    )
                    tid = int(next_token.item())
                    generated.append(tid)
                    full_text = self.tokenizer.decode(generated, skip_special_tokens=False)
                    delta_text = full_text[len(prev_text):]
                    prev_text = full_text
                    is_eos = tid in self.eos_token_ids

                    # Forward the generated token to capture its hidden states & predict the next token
                    attention_mask = torch.cat(
                        [attention_mask, torch.ones((1, 1), device=self.device, dtype=attention_mask.dtype)],
                        dim=1,
                    )
                    step_out = self.model(
                        input_ids=next_token,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                        output_hidden_states=False,
                    )
                    step_features = capturer.pop_stacked(device=self.device, dtype=out_dtype)
                    past_key_values = step_out.past_key_values
                    next_logits = step_out.logits[:, -1, :]

                    yield StreamTokenEvent(
                        step=step,
                        token_id=tid,
                        token_text=delta_text,
                        is_eos=is_eos,
                        features=step_features,
                    )
                    if is_eos:
                        break
            finally:
                capturer.detach()

        return input_ids, prefill_features, _gen()
