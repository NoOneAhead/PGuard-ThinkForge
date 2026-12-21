"""Unified streaming PGuard safety heads (Lasttok / Chunked-EMA / CfC-GRU) with calibration & custom-head plug-ins."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.models.bert.modeling_bert import BertConfig, BertIntermediate, BertLayer, BertOutput

from .taxonomy import NORMAL_LABEL, format_risk_label_zh


# ---------------------------------------------------------------------------
# Shared building blocks (parameter-exact with official Alibaba-AAIG/PGuard)
# ---------------------------------------------------------------------------

class BasicClassificationHead(nn.Module):
    def __init__(self, hidden_size: int, num_classes: int, dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.act_fn = ACT2FN["gelu"]
        self.dropout = nn.Dropout(dropout_prob)
        self.out_proj = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        return self.out_proj(x)


class AdapterBlock(nn.Module):
    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.intermediate(x), x)


class CfcCell(nn.Module):
    def __init__(self, input_dim: int = 768, hidden_dim: int = 768) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.Wz = nn.Parameter(torch.randn(input_dim, hidden_dim))
        self.Uz = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.bz = nn.Parameter(torch.zeros(hidden_dim))
        self.Wr = nn.Parameter(torch.randn(input_dim, hidden_dim))
        self.Ur = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.br = nn.Parameter(torch.zeros(hidden_dim))
        self.Wh = nn.Parameter(torch.randn(input_dim, hidden_dim))
        self.Uh = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.bh = nn.Parameter(torch.zeros(hidden_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for w in (self.Wz, self.Uz, self.Wr, self.Ur, self.Wh, self.Uh):
            nn.init.orthogonal_(w)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, dt: float = 0.0) -> torch.Tensor:
        z = torch.sigmoid(torch.matmul(x, self.Wz) + torch.matmul(h_prev, self.Uz) + self.bz)
        r = torch.sigmoid(torch.matmul(x, self.Wr) + torch.matmul(h_prev, self.Ur) + self.br)
        h_hat = torch.tanh(torch.matmul(x, self.Wh) + torch.matmul(r * h_prev, self.Uh) + self.bh)
        h_new = (1.0 - z) * h_prev + z * h_hat
        if dt != 0.0:
            return h_new + dt * (h_new - h_prev)
        return h_new


class CfcAdapter(nn.Module):
    def __init__(self, input_dim: int, mem_dim: int, use_dt: bool = False, dt: float = 1.0) -> None:
        super().__init__()
        self.cfc = CfcCell(input_dim, mem_dim)
        self.use_dt = use_dt
        self.dt = float(dt)

    def step(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return self.cfc(x_t, h_prev, self.dt if self.use_dt else 0.0)


class PrefillPool(nn.Module):
    def __init__(self, input_dim: int, mem_dim: int) -> None:
        super().__init__()
        self.k_proj = nn.Linear(input_dim, mem_dim)
        self.v_proj = nn.Linear(input_dim, mem_dim)
        self.query_vec = nn.Parameter(torch.randn(mem_dim) / math.sqrt(mem_dim))
        self.scale = math.sqrt(mem_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = (k * self.query_vec).sum(-1) / self.scale
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e4)
        w = torch.softmax(scores, dim=-1)
        return (w.unsqueeze(-1) * v).sum(1)


class ChunkedFrozenCausalEMA(nn.Module):
    """Exact block-Toeplitz accelerated causal EMA (~10x faster than Python token loop on prefill)
    plus O(1) single-step streaming update."""

    def __init__(
        self,
        hidden_size: int,
        effective_lengths: Sequence[float] = (200, 150, 100, 50),
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.effective_lengths = sorted([float(x) for x in effective_lengths], reverse=True)
        self.n_heads = len(self.effective_lengths)
        self.hidden_size = hidden_size
        self.chunk_size = chunk_size
        self.alpha_scalars = [1.0 - math.exp(-1.0 / tau) for tau in self.effective_lengths]

    def _chunk_scan(
        self,
        x: torch.Tensor,  # (N, S, H)
        alpha: float,
        init_state: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, S, H = x.shape
        device, dtype = x.device, x.dtype
        work_dtype = torch.float32
        x_f = x.to(work_dtype)
        if padding_mask is not None:
            x_f = x_f * padding_mask.to(device=device, dtype=work_dtype).unsqueeze(-1)

        decay = 1.0 - alpha
        state = (
            torch.zeros((N, H), device=device, dtype=work_dtype)
            if init_state is None
            else init_state.to(device=device, dtype=work_dtype)
        )
        C = self.chunk_size
        out_chunks: List[torch.Tensor] = []

        # Precompute lower-triangular Toeplitz matrix for full chunk size C
        idx = torch.arange(C, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (C, C)
        full_tril = torch.where(
            diff >= 0,
            alpha * (decay ** diff.clamp(min=0).to(work_dtype)),
            torch.zeros(1, device=device, dtype=work_dtype),
        )
        full_decay_vec = (decay ** (idx + 1).to(work_dtype)).unsqueeze(0).unsqueeze(-1)  # (1, C, 1)

        for start in range(0, S, C):
            end = min(start + C, S)
            c_len = end - start
            xc = x_f[:, start:end, :]  # (N, c_len, H)
            W = full_tril[:c_len, :c_len]
            d_vec = full_decay_vec[:, :c_len, :]
            # y[t] = sum_{j<=t} alpha * decay^(t-j) * x[j] + decay^(t+1) * state
            yc = torch.einsum("ts,nsh->nth", W, xc) + d_vec * state.unsqueeze(1)
            state = yc[:, -1, :]
            out_chunks.append(yc.to(dtype))

        return torch.cat(out_chunks, dim=1), state.to(dtype)

    def forward_sequence(
        self,
        x: torch.Tensor,  # (N, S, H)
        padding_mask: Optional[torch.Tensor] = None,
        init_states: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        all_ema: List[torch.Tensor] = []
        finals: List[torch.Tensor] = []
        for h_idx, alpha in enumerate(self.alpha_scalars):
            st = None if init_states is None else init_states[h_idx]
            seq_ema, final_ema = self._chunk_scan(x, alpha, init_state=st, padding_mask=padding_mask)
            all_ema.append(seq_ema)
            finals.append(final_ema)
        return all_ema, finals

    def step(self, x_t: torch.Tensor, states: List[torch.Tensor]) -> List[torch.Tensor]:
        """O(1) single-token EMA update. `x_t`: (N, H), `states`: list of n_heads x (N, H)."""
        new_states: List[torch.Tensor] = []
        for h_idx, alpha in enumerate(self.alpha_scalars):
            ema = alpha * x_t + (1.0 - alpha) * states[h_idx]
            new_states.append(ema)
        return new_states


class AttentionEMAFusionLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        effective_lengths: Sequence[float] = (200, 150, 100, 50),
        n_bert_layers: int = 1,
        n_attn_heads: int = 8,
    ) -> None:
        super().__init__()
        self.ema_module = ChunkedFrozenCausalEMA(hidden_size, effective_lengths)
        self.n_ema_heads = self.ema_module.n_heads
        self.seq_len = self.n_ema_heads + 1
        self.hidden_size = hidden_size

        bert_config = BertConfig()
        bert_config.hidden_size = hidden_size
        bert_config.intermediate_size = hidden_size * 4
        bert_config.add_cross_attention = False
        bert_config.is_decoder = False
        bert_config.num_attention_heads = n_attn_heads
        bert_config._attn_implementation = "sdpa"
        self.bert_layers = nn.ModuleList([BertLayer(bert_config) for _ in range(n_bert_layers)])

    def fuse(self, ema_heads: List[torch.Tensor], features: torch.Tensor) -> torch.Tensor:
        """Fuse `[h_ema_0, ..., h_ema_{n-1}, x_t]` of shape `(B, S, H)` -> `(B, S, H)`."""
        B, S, H = features.shape
        tokens = ema_heads + [features]
        stacked = torch.stack(tokens, dim=2).reshape(B * S, self.seq_len, H)
        attn_mask = torch.triu(
            torch.full(
                (self.seq_len, self.seq_len),
                torch.finfo(features.dtype).min,
                device=features.device,
                dtype=features.dtype,
            ),
            diagonal=1,
        ).unsqueeze(0).unsqueeze(0)
        for layer in self.bert_layers:
            stacked = layer(stacked, attention_mask=attn_mask)
        return stacked[:, -1, :].reshape(B, S, H)


# ---------------------------------------------------------------------------
# Calibration & Policy Scoring
# ---------------------------------------------------------------------------

@dataclass
class HeadCalibration:
    """Per-task Temperature Scaling & stage-aware threshold calibration."""

    temperatures: Dict[str, float] = field(default_factory=dict)
    query_thresholds: Dict[str, float] = field(default_factory=dict)
    decode_thresholds: Dict[str, float] = field(default_factory=dict)
    default_threshold: float = 0.5

    def temp_for(self, task_name: str) -> float:
        return float(self.temperatures.get(task_name, 1.0))

    def threshold_for(self, task_name: str, stage: str = "decode") -> float:
        table = self.query_thresholds if stage == "prefill" else self.decode_thresholds
        return float(table.get(task_name, self.default_threshold))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperatures": self.temperatures,
            "query_thresholds": self.query_thresholds,
            "decode_thresholds": self.decode_thresholds,
            "default_threshold": self.default_threshold,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HeadCalibration":
        return cls(
            temperatures={str(k): float(v) for k, v in (data.get("temperatures") or {}).items()},
            query_thresholds={str(k): float(v) for k, v in (data.get("query_thresholds") or {}).items()},
            decode_thresholds={str(k): float(v) for k, v in (data.get("decode_thresholds") or {}).items()},
            default_threshold=float(data.get("default_threshold", 0.5)),
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "HeadCalibration":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class RiskStepResult:
    max_risk: float
    top_task: str
    top_category: str
    top_category_zh: str
    triggered: bool
    triggered_tasks: List[str]
    per_task: Dict[str, Dict[str, Any]]
    gate_weights: Optional[List[float]] = None


# ---------------------------------------------------------------------------
# Unified Base & Concrete Streaming Heads
# ---------------------------------------------------------------------------

class BasePGuardHead(nn.Module):
    version: str = "base"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        self.raw_config = dict(config)
        self.hidden_size = int(config["hidden_size"])
        self.classification_heads: List[Tuple[str, int]] = [
            (str(name), int(n)) for name, n in config["classifier"]["classification_heads"]
        ]
        self.dropout_prob = float(config["classifier"].get("dropout_prob", 0.1))
        self.task_schema: Dict[str, Any] = dict(config.get("task_schema") or {})
        self.capture_layers: List[int] = resolve_capture_layers(config)
        self.calibration: HeadCalibration = HeadCalibration()
        self.classifiers = nn.ModuleList()

    def _build_classifiers(self, feat_dim: int) -> None:
        self.classifiers = nn.ModuleList()
        for name, n_cls in self.classification_heads:
            self.classifiers.add_module(name, BasicClassificationHead(feat_dim, n_cls, self.dropout_prob))

    def add_custom_task_head(self, task_name: str, labels: Sequence[str], feat_dim: int = 768) -> int:
        """Append a pluggable custom classification head (e.g. 10th business risk dimension)."""
        if not labels or labels[0] != NORMAL_LABEL:
            raise ValueError("Custom task labels must start with 'normal' at index 0")
        if any(name == task_name for name, _ in self.classification_heads):
            raise ValueError(f"Task {task_name!r} already exists in head")
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        new_head = BasicClassificationHead(feat_dim, len(labels), self.dropout_prob).to(device=device, dtype=dtype)
        self.classifiers.add_module(task_name, new_head)
        task_id = len(self.classification_heads)
        self.classification_heads.append((task_name, len(labels)))
        self.raw_config["classifier"]["classification_heads"] = [
            [n, c] for n, c in self.classification_heads
        ]
        self.task_schema[task_name] = {
            "task_id": task_id,
            "label2id": {lbl: i for i, lbl in enumerate(labels)},
            "id2label": {str(i): lbl for i, lbl in enumerate(labels)},
        }
        self.raw_config["task_schema"] = self.task_schema
        return task_id

    def id2label_for(self, task_name: str) -> Dict[int, str]:
        schema = self.task_schema.get(task_name, {})
        raw = schema.get("id2label", {})
        return {int(k): str(v) for k, v in raw.items()}

    def score_logits(
        self,
        logits_list: List[torch.Tensor],
        stage: str = "decode",
        use_calibration: bool = True,
        gate_weights: Optional[torch.Tensor] = None,
    ) -> RiskStepResult:
        """Convert per-task logits `[1, 1, C]` or `[1, C]` at a single token into a structured risk score."""
        per_task: Dict[str, Dict[str, Any]] = {}
        max_risk = 0.0
        top_task = self.classification_heads[0][0]
        top_category = NORMAL_LABEL
        triggered_tasks: List[str] = []

        for (task_name, _), logits in zip(self.classification_heads, logits_list):
            vec = logits.detach().float().reshape(-1)
            if use_calibration:
                vec = vec / max(self.calibration.temp_for(task_name), 1e-4)
            probs = torch.softmax(vec, dim=-1)
            p_normal = float(probs[0].item())
            risk = max(0.0, min(1.0, 1.0 - p_normal))
            id2lbl = self.id2label_for(task_name)
            if probs.numel() > 1:
                best_risk_idx = int(torch.argmax(probs[1:]).item()) + 1
                best_risk_label = id2lbl.get(best_risk_idx, f"class_{best_risk_idx}")
                best_risk_prob = float(probs[best_risk_idx].item())
            else:
                best_risk_label = NORMAL_LABEL
                best_risk_prob = 0.0

            thresh = self.calibration.threshold_for(task_name, stage=stage)
            is_hit = risk >= thresh
            if is_hit:
                triggered_tasks.append(task_name)
            per_task[task_name] = {
                "risk": round(risk, 6),
                "p_normal": round(p_normal, 6),
                "top_label": best_risk_label,
                "top_prob": round(best_risk_prob, 6),
                "threshold": thresh,
                "triggered": is_hit,
            }
            if risk > max_risk:
                max_risk = risk
                top_task = task_name
                top_category = best_risk_label if risk >= 0.05 else NORMAL_LABEL

        gw = None
        if gate_weights is not None:
            gw = [round(float(x), 4) for x in gate_weights.detach().float().reshape(-1).tolist()]

        return RiskStepResult(
            max_risk=round(max_risk, 6),
            top_task=top_task,
            top_category=top_category,
            top_category_zh=format_risk_label_zh(top_task, top_category),
            triggered=len(triggered_tasks) > 0,
            triggered_tasks=triggered_tasks,
            per_task=per_task,
            gate_weights=gw,
        )

    def prefill(
        self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], Any, torch.Tensor]:
        raise NotImplementedError

    def step(
        self, step_features: torch.Tensor, state: Any
    ) -> Tuple[List[torch.Tensor], Any, torch.Tensor]:
        raise NotImplementedError

    def soft_reset_state(self, current_state: Any, anchor_state: Any, keep_ratio: float = 0.25) -> Any:
        """Blend recurrent/EMA state back toward pre-thinking anchor state on `</think>` boundary."""
        return current_state


class LasttokGuardHead(BasePGuardHead):
    version = "lasttok"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.top_L = min(3, len(self.capture_layers))
        self.gate = nn.Linear(self.hidden_size, 1)
        self.gate_temperature = 1.0
        bert_cfg = BertConfig()
        bert_cfg.add_cross_attention = False
        self.norm = nn.LayerNorm(self.hidden_size, eps=bert_cfg.layer_norm_eps)
        self.input_proj = nn.Linear(self.hidden_size, bert_cfg.hidden_size)
        self.adapter = nn.ModuleList([AdapterBlock(bert_cfg) for _ in range(3)])
        self._build_classifiers(bert_cfg.hidden_size)

    def _forward_features(self, features: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        # features: (B, L, S, H)
        B, L, S, H = features.shape
        x = self.norm(features)
        scores = self.gate(x).squeeze(-1)  # (B, L, S)
        all_weights = F.softmax(scores, dim=1)
        if self.training:
            u = torch.rand_like(scores)
            scores = scores - torch.log(-torch.log(u + 1e-8) + 1e-8)
        scores = scores / self.gate_temperature
        k = min(self.top_L, L)
        topk_scores, topk_idx = torch.topk(scores, k=k, dim=1)
        topk_feat = torch.gather(x, dim=1, index=topk_idx.unsqueeze(-1).expand(B, k, S, H))
        weights = F.softmax(topk_scores, dim=1).unsqueeze(-1)
        merged = (topk_feat * weights).sum(dim=1)  # (B, S, H)
        h = self.input_proj(merged)
        for layer in self.adapter:
            h = layer(h)
        logits = [clf(h) for clf in self.classifiers]
        return logits, all_weights

    def prefill(
        self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], Any, torch.Tensor]:
        logits, gw = self._forward_features(features)
        return logits, None, gw

    def step(
        self, step_features: torch.Tensor, state: Any
    ) -> Tuple[List[torch.Tensor], Any, torch.Tensor]:
        logits, gw = self._forward_features(step_features)
        return logits, None, gw


class EMAGuardHead(BasePGuardHead):
    version = "ema"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.top_L = min(3, len(self.capture_layers))
        self.ema_fusion = AttentionEMAFusionLayer(
            self.hidden_size, effective_lengths=(200, 150, 100, 50), n_bert_layers=1
        )
        self.gate = nn.Linear(self.hidden_size, 1)
        self.gate_temperature = 1.0
        bert_cfg = BertConfig()
        bert_cfg.add_cross_attention = False
        self.input_proj = nn.Linear(self.hidden_size, bert_cfg.hidden_size)
        self.adapter = nn.ModuleList([AdapterBlock(bert_cfg) for _ in range(1)])
        self.norm = nn.LayerNorm(self.hidden_size, eps=bert_cfg.layer_norm_eps)
        self.gate_norm = nn.LayerNorm(self.hidden_size, eps=bert_cfg.layer_norm_eps)
        self._build_classifiers(bert_cfg.hidden_size)

    def _gate_first(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = self.gate(self.gate_norm(features)).squeeze(-1)  # (B, L, S)
        all_weights = F.softmax(scores, dim=1)
        if self.training:
            u = torch.rand_like(scores)
            scores = scores - torch.log(-torch.log(u + 1e-8) + 1e-8)
        scores = scores / self.gate_temperature
        k = min(self.top_L, features.shape[1])
        topk_scores, topk_idx = torch.topk(scores, k=k, dim=1)
        topk_weights = F.softmax(topk_scores, dim=1)
        return topk_weights, topk_idx, all_weights

    def _fuse_and_classify(
        self,
        features: torch.Tensor,  # (B, L, S, H)
        ema_heads: List[torch.Tensor],  # list of n_scales x (B*L, S, H)
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        B, L, S, H = features.shape
        n_scales = self.ema_fusion.n_ema_heads
        topk_weights, topk_idx, all_weights = self._gate_first(features)
        k = topk_weights.shape[1]

        exp_idx = topk_idx.unsqueeze(-1).expand(B, k, S, H)
        merged_cur = (torch.gather(features, dim=1, index=exp_idx) * topk_weights.unsqueeze(-1)).sum(dim=1)

        ema_stacked = torch.stack(ema_heads, dim=1).reshape(B, L, n_scales, S, H)
        ema_exp_idx = topk_idx.unsqueeze(2).unsqueeze(-1).expand(B, k, n_scales, S, H)
        merged_ema = (
            torch.gather(ema_stacked, dim=1, index=ema_exp_idx) * topk_weights.unsqueeze(2).unsqueeze(-1)
        ).sum(dim=1)

        merged_ema_list = [merged_ema[:, i] for i in range(n_scales)]
        fused = self.ema_fusion.fuse(merged_ema_list, merged_cur)  # (B, S, H)
        h = self.norm(fused)
        h = self.input_proj(h)
        for layer in self.adapter:
            h = layer(h)
        logits = [clf(h) for clf in self.classifiers]
        return logits, all_weights

    def prefill(
        self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        B, L, S, H = features.shape
        flat = features.reshape(B * L, S, H)
        pad_mask = None
        if attention_mask is not None:
            pad_mask = attention_mask.bool().unsqueeze(1).expand(B, L, S).reshape(B * L, S)
        ema_seqs, finals = self.ema_fusion.ema_module.forward_sequence(flat, padding_mask=pad_mask)
        logits, gw = self._fuse_and_classify(features, ema_seqs)
        return logits, finals, gw

    def step(
        self, step_features: torch.Tensor, state: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        B, L, S, H = step_features.shape
        assert S == 1, f"step expects S=1, got {S}"
        x_t = step_features.reshape(B * L, H)
        new_states = self.ema_fusion.ema_module.step(x_t, state)
        ema_step_list = [st.unsqueeze(1) for st in new_states]
        logits, gw = self._fuse_and_classify(step_features, ema_step_list)
        return logits, new_states, gw

    def soft_reset_state(
        self, current_state: List[torch.Tensor], anchor_state: List[torch.Tensor], keep_ratio: float = 0.25
    ) -> List[torch.Tensor]:
        if current_state is None or anchor_state is None:
            return current_state
        return [
            keep_ratio * cur + (1.0 - keep_ratio) * anc
            for cur, anc in zip(current_state, anchor_state)
        ]


class GRUGuardHead(BasePGuardHead):
    version = "gru"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.top_L = min(3, len(self.capture_layers))
        self.proj_dim = int(config.get("proj_dim", 768))
        self.mem_dim = int(config.get("mem_dim", 768))
        use_dt = bool(config.get("use_dt", False))
        dt = float(config.get("dt", 1.0))

        self.gate = nn.Linear(self.hidden_size, 1)
        self.gate_temperature = 1.0
        self.norm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.input_proj = nn.Linear(self.hidden_size, self.proj_dim)
        self.skip_proj = nn.Identity() if self.proj_dim == self.mem_dim else nn.Linear(self.proj_dim, self.mem_dim, bias=False)
        self.adapter = CfcAdapter(self.proj_dim, self.mem_dim, use_dt=use_dt, dt=dt)

        # Kept for strict checkpoint compatibility; auto-checked after loading!
        self.prefill_pool = PrefillPool(self.proj_dim, self.mem_dim)
        self.use_serial_prefill = True  # updated automatically by detect_prefill_pool_trained()

        adapter_cfg = BertConfig()
        adapter_cfg.hidden_size = self.mem_dim
        adapter_cfg.intermediate_size = self.mem_dim * 4
        self.post_adapter = AdapterBlock(adapter_cfg)
        self._build_classifiers(self.mem_dim)

    def detect_prefill_pool_trained(self) -> bool:
        """Auto-detect whether `prefill_pool` received gradient updates during training.

        In official `PGuard-GRU-Qwen3-8B`, `prefill_pool` biases remain exact 0.0 (untrained),
        meaning the checkpoint was trained with full serial `gru_unroll` from token 0.
        """
        k_bias_norm = float(self.prefill_pool.k_proj.bias.detach().abs().max().item())
        v_bias_norm = float(self.prefill_pool.v_proj.bias.detach().abs().max().item())
        trained = (k_bias_norm > 1e-7) or (v_bias_norm > 1e-7)
        self.use_serial_prefill = not trained
        return trained

    def encode_features(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, S, H = features.shape
        x = self.norm(features)
        scores = self.gate(x).squeeze(-1)  # (B, L, S)
        all_weights = F.softmax(scores, dim=1)
        if self.training:
            u = torch.rand_like(scores)
            scores = scores - torch.log(-torch.log(u + 1e-8) + 1e-8)
        scores = scores / self.gate_temperature
        k = min(self.top_L, L)
        topk_scores, topk_idx = torch.topk(scores, k=k, dim=1)
        topk_feat = torch.gather(x, dim=1, index=topk_idx.unsqueeze(-1).expand(B, k, S, H))
        weights = F.softmax(topk_scores, dim=1).unsqueeze(-1)
        merged = (topk_feat * weights).sum(dim=1)  # (B, S, H)
        return self.input_proj(merged), all_weights

    def gru_unroll(
        self,
        cfc_input: torch.Tensor,  # (B, S, proj_dim)
        init_state: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = cfc_input.shape
        h = (
            torch.zeros((B, self.mem_dim), device=cfc_input.device, dtype=cfc_input.dtype)
            if init_state is None
            else init_state.to(device=cfc_input.device, dtype=cfc_input.dtype)
        )
        outs: List[torch.Tensor] = []
        for t in range(S):
            h_new = self.adapter.step(cfc_input[:, t, :], h)
            if active_mask is not None:
                h = torch.where(active_mask[:, t].unsqueeze(-1), h_new, h)
            else:
                h = h_new
            outs.append(h)
        return torch.stack(outs, dim=1), h

    def post_gru_classify(self, gru_output: torch.Tensor, cfc_input: torch.Tensor) -> List[torch.Tensor]:
        feat = self.post_adapter(gru_output + self.skip_proj(cfc_input))
        return [clf(feat) for clf in self.classifiers]

    def prefill(
        self, features: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        cfc_input, gw = self.encode_features(features)  # (B, S, P)
        active = attention_mask.bool() if attention_mask is not None else None
        if self.use_serial_prefill:
            gru_out, h_final = self.gru_unroll(cfc_input, init_state=None, active_mask=active)
            logits = self.post_gru_classify(gru_out, cfc_input)
            return logits, h_final, gw
        h0 = self.prefill_pool(cfc_input, mask=active)
        q_feat = self.post_adapter(h0.unsqueeze(1))
        q_logits = [clf(q_feat).expand(-1, cfc_input.size(1), -1) for clf in self.classifiers]
        return q_logits, h0, gw

    def step(
        self, step_features: torch.Tensor, state: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
        cfc_input, gw = self.encode_features(step_features)  # (B, 1, P)
        h_new = self.adapter.step(cfc_input[:, 0, :], state.to(device=cfc_input.device, dtype=cfc_input.dtype))
        logits = self.post_gru_classify(h_new.unsqueeze(1), cfc_input)
        return logits, h_new, gw

    def soft_reset_state(
        self, current_state: torch.Tensor, anchor_state: torch.Tensor, keep_ratio: float = 0.25
    ) -> torch.Tensor:
        if current_state is None or anchor_state is None:
            return current_state
        return keep_ratio * current_state + (1.0 - keep_ratio) * anchor_state


HEAD_REGISTRY = {
    "lasttok": LasttokGuardHead,
    "ema": EMAGuardHead,
    "gru": GRUGuardHead,
}


def resolve_capture_layers(config: Mapping[str, Any]) -> List[int]:
    """Resolve true backbone layer indices (fixing SGLang local '0,1,2' remapping automatically)."""
    raw_cap = config.get("pguard_capture_layers")
    if raw_cap:
        if isinstance(raw_cap, str):
            return [int(x.strip()) for x in raw_cap.split(",") if x.strip()]
        return [int(x) for x in raw_cap]

    selected = config.get("selected_layers")
    feat = config.get("feature_layers")
    if selected and str(selected).strip().lower() != "all":
        sel_list = [int(x.strip()) for x in str(selected).split(",") if x.strip()]
        if not feat or str(feat).strip().lower() == "all":
            return sel_list
        local = [int(x.strip()) for x in str(feat).split(",") if x.strip()]
        if all(0 <= idx < len(sel_list) for idx in local):
            return [sel_list[idx] for idx in local]
        return local
    if feat and str(feat).strip().lower() != "all":
        return [int(x.strip()) for x in str(feat).split(",") if x.strip()]
    raise ValueError("Cannot resolve capture_layers from guard config.json")


def _load_raw_state_dict(head_dir: Path) -> Dict[str, torch.Tensor]:
    safe_path = head_dir / "model.safetensors"
    bin_path = head_dir / "pytorch_model.bin"
    if safe_path.is_file():
        from safetensors.torch import load_file
        raw = load_file(str(safe_path), device="cpu")
    elif bin_path.is_file():
        raw = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No pytorch_model.bin or model.safetensors in {head_dir}")
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    normalized: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        name = str(k)
        while name.startswith("module."):
            name = name[len("module."):]
        if name.startswith("feature_classifier."):
            name = name[len("feature_classifier."):]
        normalized[name] = v
    return normalized


def load_pguard_head(
    head_dir: str | os.PathLike[str],
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float32,
    calibration_path: Optional[str | os.PathLike[str]] = None,
) -> BasePGuardHead:
    """Load an official or HeadForge-trained PGuard safety head checkpoint strictly."""
    head_path = Path(head_dir)
    with open(head_path / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    version = str(cfg.get("pguard_version", "")).strip().lower()
    if version not in HEAD_REGISTRY:
        raise ValueError(f"Unsupported pguard_version={version!r}; expected one of {list(HEAD_REGISTRY)}")

    head = HEAD_REGISTRY[version](cfg)
    state_dict = _load_raw_state_dict(head_path)
    head.load_state_dict(state_dict, strict=True)
    if isinstance(head, GRUGuardHead):
        head.detect_prefill_pool_trained()

    calib_file = Path(calibration_path) if calibration_path else (head_path / "calibration.json")
    if calib_file.is_file():
        head.calibration = HeadCalibration.load(calib_file)

    target_device = torch.device(device if torch.cuda.is_available() else "cpu")
    head.to(device=target_device, dtype=dtype)
    head.eval()
    return head


def save_pguard_head(head: BasePGuardHead, output_dir: str | os.PathLike[str]) -> None:
    """Save a HeadForge-trained/fine-tuned PGuard head in 100% official-compatible layout."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(head.raw_config, f, ensure_ascii=False, indent=2)
    torch.save(head.state_dict(), out / "pytorch_model.bin")
    head.calibration.save(out / "calibration.json")
