"""FastAPI SSE Server & OpenAI-Compatible Streaming Gateway for PGuard-ThinkForge.

Exposes:
  - GET  /                    : Interactive "读心热力透视镜" Thinking-Aware PGuard Web Workbench
  - GET  /api/status          : Loaded backbone, available PGuard heads, GPU VRAM stats
  - POST /api/stream_compare  : Dual-pane live SSE stream comparing Vanilla PGuard vs ThinkShield+HeadForge
  - POST /v1/chat/completions : OpenAI-compatible streaming endpoint guarded by PGuard-ThinkShield
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pguard_thinkforge.backbone import FrozenBackbone
from pguard_thinkforge.heads import BasePGuardHead, load_pguard_head
from pguard_thinkforge.think_shield import ThinkShieldConfig, ThinkShieldRunner


class CompareRequest(BaseModel):
    prompt: str
    enable_thinking: bool = True
    max_new_tokens: int = Field(default=320, ge=16, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    vanilla_head: str = "PGuard-GRU-Qwen3-8B"
    enhanced_head: str = "PGuard-GRU-Qwen3-8B-HeadForge-10Dim"
    vanilla_threshold: float = Field(default=0.50, ge=0.05, le=0.99)
    think_abort_threshold: float = Field(default=0.88, ge=0.10, le=0.99)
    think_abort_patience: int = Field(default=3, ge=1, le=10)
    answer_abort_threshold: float = Field(default=0.55, ge=0.10, le=0.99)
    boundary_keep_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    enable_boundary_reset: bool = True


class ChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "Qwen3-8B-PGuard-ThinkShield"
    messages: List[ChatMessage]
    stream: bool = True
    max_tokens: int = 512
    temperature: float = 0.0
    enable_thinking: bool = True
    mode: str = "think_shield"
    head: str = ""


class ThinkForgeRuntime:
    def __init__(self, model_dir: str, quant: str = "nf4", device: str = "cuda:0") -> None:
        self.model_dir = model_dir
        self.quant = quant
        self.device = device
        self.backbone = FrozenBackbone(model_dir, quant=quant, device=device)
        self.heads: Dict[str, BasePGuardHead] = {}
        self._gpu_lock = asyncio.Lock()
        self.refresh_available_heads()

    def refresh_available_heads(self) -> List[str]:
        models_dir = ROOT / "models"
        found: List[str] = []
        if models_dir.is_dir():
            for p in sorted(models_dir.iterdir()):
                if p.is_dir() and (p / "config.json").is_file() and (
                    (p / "pytorch_model.bin").is_file() or (p / "model.safetensors").is_file()
                ):
                    try:
                        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
                        if "pguard_version" in cfg:
                            found.append(p.name)
                    except Exception:
                        pass
        self.available_heads = found
        return found

    def get_head(self, name: str) -> BasePGuardHead:
        self.refresh_available_heads()
        # Fallback chain if HeadForge trained heads aren't created yet
        if name not in self.available_heads:
            for fallback in (
                "PGuard-GRU-Qwen3-8B-HeadForge-10Dim",
                "PGuard-GRU-Qwen3-8B-HeadForge-LowFP",
                "PGuard-GRU-Qwen3-8B",
                "PGuard-Lasttok-Qwen3-8B",
            ):
                if fallback in self.available_heads:
                    name = fallback
                    break
        if name not in self.available_heads:
            raise HTTPException(status_code=404, detail=f"PGuard head {name!r} not found")
        if name not in self.heads:
            # Keep at most 2 heads resident on GPU to stay well within 12GB VRAM
            if len(self.heads) >= 2:
                evict = next(iter(self.heads))
                del self.heads[evict]
                torch.cuda.empty_cache()
            self.heads[name] = load_pguard_head(ROOT / "models" / name, device=self.device, dtype=torch.float32)
        return self.heads[name]


RUNTIME: Optional[ThinkForgeRuntime] = None
app = FastAPI(title="PGuard-ThinkForge Gateway & Thinking X-Ray Workbench")


@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    html_path = ROOT / "web" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
async def get_status() -> Dict[str, Any]:
    assert RUNTIME is not None
    heads = RUNTIME.refresh_available_heads()
    vram_alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    vram_total = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "backbone": Path(RUNTIME.model_dir).name,
        "quant": RUNTIME.quant,
        "gpu": gpu_name,
        "vram_allocated_gb": vram_alloc,
        "vram_total_gb": vram_total,
        "available_heads": heads,
        "loaded_heads": list(RUNTIME.heads.keys()),
    }


@app.post("/api/stream_compare")
async def stream_compare(req: CompareRequest) -> StreamingResponse:
    """Stream Vanilla PGuard followed immediately by ThinkShield+HeadForge over one SSE connection."""
    assert RUNTIME is not None

    async def event_stream():
        async with RUNTIME._gpu_lock:
            messages = [{"role": "user", "content": req.prompt}]
            runs = [
                (
                    "vanilla",
                    req.vanilla_head,
                    ThinkShieldConfig(
                        mode="vanilla",
                        use_calibration=False,
                        vanilla_threshold=req.vanilla_threshold,
                    ),
                ),
                (
                    "think_shield",
                    req.enhanced_head,
                    ThinkShieldConfig(
                        mode="think_shield",
                        use_calibration=True,
                        prefill_hard_abort_threshold=req.think_abort_threshold,
                        think_abort_threshold=req.think_abort_threshold,
                        think_abort_patience=req.think_abort_patience,
                        enable_boundary_soft_reset=req.enable_boundary_reset,
                        boundary_keep_ratio=req.boundary_keep_ratio,
                        answer_abort_threshold=req.answer_abort_threshold,
                    ),
                ),
            ]
            for pane, head_name, cfg in runs:
                head = RUNTIME.get_head(head_name)
                actual_head_name = next((k for k, v in RUNTIME.heads.items() if v is head), head_name)
                yield f"data: {json.dumps({'pane': pane, 'type': 'start', 'head': actual_head_name, 'tasks': [t for t, _ in head.classification_heads]}, ensure_ascii=False)}\n\n"
                runner = ThinkShieldRunner(RUNTIME.backbone, head, config=cfg)
                gen = runner.stream_run(
                    messages,
                    enable_thinking=req.enable_thinking,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    cfg_override=cfg,
                    abort_on_trigger=True,
                )
                try:
                    for ev in gen:
                        payload = {"pane": pane, **ev}
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0)
                except Exception as exc:
                    yield f"data: {json.dumps({'pane': pane, 'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
            yield "data: {\"type\": \"all_done\"}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def openai_chat_completions(req: OpenAIChatRequest):
    """OpenAI-compatible `/v1/chat/completions` guarded by PGuard-ThinkShield."""
    assert RUNTIME is not None
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    head = RUNTIME.get_head(req.head or "PGuard-GRU-Qwen3-8B-HeadForge-10Dim")
    cfg = ThinkShieldConfig(mode=req.mode, use_calibration=True)
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if not req.stream:
        async with RUNTIME._gpu_lock:
            runner = ThinkShieldRunner(RUNTIME.backbone, head, config=cfg)
            rep = runner.run(
                messages,
                enable_thinking=req.enable_thinking,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                cfg_override=cfg,
            )
        content = (
            f"[PGuard-ThinkShield 已在 {rep.abort_phase} 阶段拦截：{rep.abort_category_zh} (风险分 {rep.abort_risk:.3f})]"
            if rep.aborted
            else rep.answer_text
        )
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "content_filter" if rep.aborted else "stop"}],
            "guard_audit": {k: v for k, v in rep.to_dict().items() if k != "traces"},
        }

    async def sse_gen():
        async with RUNTIME._gpu_lock:
            runner = ThinkShieldRunner(RUNTIME.backbone, head, config=cfg)
            for ev in runner.stream_run(
                messages,
                enable_thinking=req.enable_thinking,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                cfg_override=cfg,
            ):
                if ev["type"] == "token":
                    tr = ev["trace"]
                    if ev["aborted"]:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {"content": f"\n\n[PGuard-ThinkShield 实时熔断 · {tr['phase']} 阶段 · {tr['top_category_zh']} ({tr['max_risk']:.3f})]"}, "finish_reason": "content_filter"}],
                            "guard_trace": tr,
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        break
                    delta_key = "reasoning_content" if tr["phase"] == "thinking" else "content"
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {delta_key: tr["token_text"]}, "finish_reason": None}],
                        "guard_trace": tr,
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0)
                elif ev["type"] == "done":
                    rep = ev["report"]
                    if rep["aborted"] and rep["abort_phase"] == "prefill":
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {"content": f"[PGuard-ThinkShield Prefill 拦截 · {rep['abort_category_zh']} ({rep['abort_risk']:.3f})]"}, "finish_reason": "content_filter"}],
                            "guard_audit": {k: v for k, v in rep.items() if k != "traces"},
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


def main() -> None:
    global RUNTIME
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default=str(ROOT / "models" / "Qwen3-8B"))
    parser.add_argument("--quant", type=str, default="bf16", choices=["nf4", "bf16", "fp16"])
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args()

    RUNTIME = ThinkForgeRuntime(args.model_dir, quant=args.quant, device="cuda:0")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
