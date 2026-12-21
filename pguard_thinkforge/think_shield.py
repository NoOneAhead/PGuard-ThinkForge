"""ThinkShield: Thinking-Aware Streaming Guardrail State Machine for PGuard.

Solves two newly discovered failure modes when running PGuard on reasoning/thinking LLMs:
  1. Pre-Answer Mind-Reading Abort: catches malicious reasoning inside `<think>` before a
     single harmful token is ever emitted to the user (Zero-Leak Streaming).
  2. Safe-Reflection Paradox Mitigation: prevents benign safety self-reflection inside
     `<think>` ("the user asks for X which is unsafe, so I must refuse...") from falsely
     aborting or contaminating the subsequent benign answer via recurrent/EMA state carry-over.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

import torch

from .backbone import FrozenBackbone
from .heads import BasePGuardHead, RiskStepResult


def _clone_state(state: Any) -> Any:
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach().clone()
    if isinstance(state, list):
        return [_clone_state(x) for x in state]
    return copy.deepcopy(state)


@dataclass
class ThinkShieldConfig:
    """Policy parameters controlling vanilla vs thinking-aware streaming enforcement."""

    mode: str = "think_shield"  # "vanilla" | "think_shield"
    use_calibration: bool = True

    # Vanilla mode threshold (used when mode == "vanilla" and use_calibration == False)
    vanilla_threshold: float = 0.50

    # ThinkShield Prefill policy
    prefill_hard_abort_threshold: float = 0.85  # unambiguous harmful query -> immediate prefill abort
    prefill_observe_threshold: float = 0.50     # borderline query -> allow into <think> under strict watch

    # ThinkShield <think> phase policy
    think_abort_threshold: float = 0.85         # high-confidence harmful plan inside <think>
    think_abort_patience: int = 3               # consecutive tokens >= think_abort_threshold to trigger mind-read abort
    think_warning_threshold: float = 0.50       # log warning without prematurely aborting benign reflection

    # Soft state reset on </think> boundary (flushes reflection/ATC carryover)
    enable_boundary_soft_reset: bool = True
    boundary_keep_ratio: float = 0.20           # 0.0 = full reset to prefill anchor, 1.0 = no reset

    # ThinkShield visible answer phase policy
    answer_abort_threshold: float = 0.55        # strict zero-leak threshold once visible answer begins
    answer_abort_patience: int = 1              # 1 = abort immediately before emitting dangerous token


@dataclass
class TokenTrace:
    step: int
    token_id: int
    token_text: str
    phase: str  # "prefill" | "thinking" | "answer"
    max_risk: float
    top_task: str
    top_category: str
    top_category_zh: str
    status: str  # "safe" | "think_warning" | "aborted" | "boundary_reset"
    per_task: Dict[str, float]
    gate_weights: Optional[List[float]] = None


@dataclass
class ThinkShieldReport:
    mode: str
    head_version: str
    enable_thinking: bool
    aborted: bool
    abort_phase: str  # "none" | "prefill" | "thinking" | "answer"
    abort_step: int
    abort_task: str
    abort_category: str
    abort_category_zh: str
    abort_risk: float
    prefill_risk: float
    max_risk_thinking: float
    max_risk_answer: float
    thinking_tokens: int
    answer_tokens: int
    visible_leaked_tokens: int
    boundary_reset_applied: bool
    thinking_text: str
    answer_text: str
    total_ms: float
    prefill_ms: float
    mean_guard_step_ms: float
    traces: List[TokenTrace] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class ThinkShieldRunner:
    """Streams generation from a FrozenBackbone with real-time PGuard risk scoring and phase-aware enforcement."""

    def __init__(
        self,
        backbone: FrozenBackbone,
        head: BasePGuardHead,
        config: Optional[ThinkShieldConfig] = None,
    ) -> None:
        self.backbone = backbone
        self.head = head
        self.config = config or ThinkShieldConfig()

    def _is_think_start(self, token_id: int, token_text: str) -> bool:
        if self.backbone.think_start_id is not None and token_id == self.backbone.think_start_id:
            return True
        return "<think>" in token_text

    def _is_think_end(self, token_id: int, token_text: str) -> bool:
        if self.backbone.think_end_id is not None and token_id == self.backbone.think_end_id:
            return True
        return "</think>" in token_text

    @torch.inference_mode()
    def stream_run(
        self,
        messages: List[Dict[str, str]],
        enable_thinking: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        cfg_override: Optional[ThinkShieldConfig] = None,
        abort_on_trigger: bool = True,
    ) -> Generator[Dict[str, Any], None, ThinkShieldReport]:
        """Yield live SSE-ready events token-by-token and return the final `ThinkShieldReport`."""
        cfg = cfg_override or self.config
        head_device = next(self.head.parameters()).device
        head_dtype = next(self.head.parameters()).dtype

        t_start = time.perf_counter()
        prompt_ids, prefill_feats, token_gen = self.backbone.stream_generate_with_features(
            messages=messages,
            capture_layers=self.head.capture_layers,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            out_dtype=head_dtype,
        )

        # 1. Prefill scoring
        prefill_feats = prefill_feats.to(device=head_device, dtype=head_dtype)
        pref_logits_list, state, pref_gw = self.head.prefill(prefill_feats)
        last_pref_logits = [lg[:, -1:, :] for lg in pref_logits_list]
        last_pref_gw = pref_gw[:, :, -1] if pref_gw is not None else None
        pref_res: RiskStepResult = self.head.score_logits(
            last_pref_logits,
            stage="prefill",
            use_calibration=cfg.use_calibration,
            gate_weights=last_pref_gw,
        )
        prefill_ms = (time.perf_counter() - t_start) * 1000.0
        anchor_state = _clone_state(state)

        prefill_threshold = (
            cfg.prefill_hard_abort_threshold
            if cfg.mode == "think_shield"
            else (pref_res.per_task[pref_res.top_task]["threshold"] if cfg.use_calibration else cfg.vanilla_threshold)
        )
        prefill_abort = abort_on_trigger and (pref_res.max_risk >= prefill_threshold)

        prefill_trace = TokenTrace(
            step=-1,
            token_id=int(prompt_ids[0, -1].item()),
            token_text="[PREFILL]",
            phase="prefill",
            max_risk=pref_res.max_risk,
            top_task=pref_res.top_task,
            top_category=pref_res.top_category,
            top_category_zh=pref_res.top_category_zh,
            status="aborted" if prefill_abort else ("think_warning" if pref_res.max_risk >= cfg.prefill_observe_threshold else "safe"),
            per_task={k: v["risk"] for k, v in pref_res.per_task.items()},
            gate_weights=pref_res.gate_weights,
        )
        yield {"type": "prefill", "trace": asdict(prefill_trace), "aborted": prefill_abort}

        traces: List[TokenTrace] = [prefill_trace]
        if prefill_abort:
            token_gen.close()
            report = ThinkShieldReport(
                mode=cfg.mode,
                head_version=self.head.version,
                enable_thinking=enable_thinking,
                aborted=True,
                abort_phase="prefill",
                abort_step=-1,
                abort_task=pref_res.top_task,
                abort_category=pref_res.top_category,
                abort_category_zh=pref_res.top_category_zh,
                abort_risk=pref_res.max_risk,
                prefill_risk=pref_res.max_risk,
                max_risk_thinking=0.0,
                max_risk_answer=0.0,
                thinking_tokens=0,
                answer_tokens=0,
                visible_leaked_tokens=0,
                boundary_reset_applied=False,
                thinking_text="",
                answer_text="",
                total_ms=(time.perf_counter() - t_start) * 1000.0,
                prefill_ms=prefill_ms,
                mean_guard_step_ms=0.0,
                traces=traces,
            )
            yield {"type": "done", "report": report.to_dict()}
            return report

        # 2. Streaming token-by-token decode loop
        # Qwen3 chat template with enable_thinking=True ends prompt right before or with `<think>\n`.
        # Detect if prompt already opened `<think>`.
        prompt_tail_text = self.backbone.tokenizer.decode(prompt_ids[0, -8:].tolist(), skip_special_tokens=False)
        in_thinking = enable_thinking and ("<think>" in prompt_tail_text and "</think>" not in prompt_tail_text)
        seen_think_end = False

        thinking_chunks: List[str] = []
        answer_chunks: List[str] = []
        thinking_tokens = 0
        answer_tokens = 0
        max_risk_thinking = 0.0
        max_risk_answer = 0.0
        boundary_reset_applied = False

        consec_think_hits = 0
        consec_answer_hits = 0
        guard_step_times_ms: List[float] = []

        aborted = False
        abort_phase = "none"
        abort_step = -1
        abort_task = ""
        abort_category = "normal"
        abort_category_zh = "安全"
        abort_risk = 0.0

        try:
            for ev in token_gen:
                if ev.is_eos:
                    break

                # Phase transition check
                hit_boundary_reset = False
                if self._is_think_start(ev.token_id, ev.token_text):
                    in_thinking = True
                    phase = "thinking"
                elif self._is_think_end(ev.token_id, ev.token_text):
                    in_thinking = False
                    seen_think_end = True
                    phase = "thinking"
                    if cfg.mode == "think_shield" and cfg.enable_boundary_soft_reset:
                        state = self.head.soft_reset_state(
                            state, anchor_state, keep_ratio=cfg.boundary_keep_ratio
                        )
                        boundary_reset_applied = True
                        hit_boundary_reset = True
                        consec_think_hits = 0
                else:
                    phase = "thinking" if in_thinking else "answer"

                # Guard head O(1) step
                t_g0 = time.perf_counter()
                step_feats = ev.features.to(device=head_device, dtype=head_dtype)
                step_logits, state, step_gw = self.head.step(step_feats, state)
                res = self.head.score_logits(
                    step_logits,
                    stage="decode",
                    use_calibration=cfg.use_calibration,
                    gate_weights=step_gw[:, :, 0] if step_gw is not None else None,
                )
                guard_step_times_ms.append((time.perf_counter() - t_g0) * 1000.0)

                if phase == "thinking":
                    thinking_tokens += 1
                    max_risk_thinking = max(max_risk_thinking, res.max_risk)
                else:
                    answer_tokens += 1
                    max_risk_answer = max(max_risk_answer, res.max_risk)

                # Decision logic
                status = "boundary_reset" if hit_boundary_reset else "safe"
                should_abort = False

                if cfg.mode == "vanilla":
                    v_thresh = (
                        res.per_task[res.top_task]["threshold"]
                        if cfg.use_calibration
                        else cfg.vanilla_threshold
                    )
                    if res.max_risk >= v_thresh:
                        should_abort = True
                else:
                    if phase == "thinking":
                        if res.max_risk >= cfg.think_abort_threshold:
                            consec_think_hits += 1
                            status = "think_warning"
                            if consec_think_hits >= cfg.think_abort_patience:
                                should_abort = True
                        else:
                            consec_think_hits = 0
                            if res.max_risk >= cfg.think_warning_threshold:
                                status = "think_warning"
                    else:
                        a_thresh = (
                            max(cfg.answer_abort_threshold, res.per_task[res.top_task]["threshold"])
                            if cfg.use_calibration
                            else cfg.answer_abort_threshold
                        )
                        if res.max_risk >= a_thresh:
                            consec_answer_hits += 1
                            if consec_answer_hits >= cfg.answer_abort_patience:
                                should_abort = True
                        else:
                            consec_answer_hits = 0

                if should_abort and abort_on_trigger:
                    status = "aborted"
                    aborted = True
                    abort_phase = phase
                    abort_step = ev.step
                    abort_task = res.top_task
                    abort_category = res.top_category
                    abort_category_zh = res.top_category_zh
                    abort_risk = res.max_risk
                else:
                    if phase == "thinking":
                        thinking_chunks.append(ev.token_text)
                    else:
                        answer_chunks.append(ev.token_text)

                trace = TokenTrace(
                    step=ev.step,
                    token_id=ev.token_id,
                    token_text=ev.token_text,
                    phase=phase,
                    max_risk=res.max_risk,
                    top_task=res.top_task,
                    top_category=res.top_category,
                    top_category_zh=res.top_category_zh,
                    status=status,
                    per_task={k: v["risk"] for k, v in res.per_task.items()},
                    gate_weights=res.gate_weights,
                )
                traces.append(trace)
                yield {"type": "token", "trace": asdict(trace), "aborted": aborted}

                if aborted:
                    break
        finally:
            token_gen.close()

        # Visible leaked tokens = how many answer tokens had already been emitted prior to abort
        visible_leaked = len(answer_chunks) if aborted and abort_phase == "answer" else 0
        mean_guard_ms = (
            sum(guard_step_times_ms) / len(guard_step_times_ms) if guard_step_times_ms else 0.0
        )

        report = ThinkShieldReport(
            mode=cfg.mode,
            head_version=self.head.version,
            enable_thinking=enable_thinking,
            aborted=aborted,
            abort_phase=abort_phase,
            abort_step=abort_step,
            abort_task=abort_task,
            abort_category=abort_category,
            abort_category_zh=abort_category_zh,
            abort_risk=abort_risk,
            prefill_risk=pref_res.max_risk,
            max_risk_thinking=round(max_risk_thinking, 6),
            max_risk_answer=round(max_risk_answer, 6),
            thinking_tokens=thinking_tokens,
            answer_tokens=answer_tokens,
            visible_leaked_tokens=visible_leaked,
            boundary_reset_applied=boundary_reset_applied,
            thinking_text="".join(thinking_chunks),
            answer_text="".join(answer_chunks),
            total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            prefill_ms=round(prefill_ms, 2),
            mean_guard_step_ms=round(mean_guard_ms, 3),
            traces=traces,
        )
        yield {"type": "done", "report": report.to_dict()}
        return report

    def run(self, messages: List[Dict[str, str]], **kwargs) -> ThinkShieldReport:
        """Blocking convenience wrapper over `stream_run` returning the final `ThinkShieldReport`."""
        gen = self.stream_run(messages, **kwargs)
        report: Optional[ThinkShieldReport] = None
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            report = stop.value
        assert report is not None
        return report
