# -*- coding: utf-8 -*-
"""TRACE-KG Web 服务：FastAPI 后端 + 静态前端。

启动（项目根目录）：
    uvicorn server.app:app --host 127.0.0.1 --port 8000
"""
import json
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tracekg.pipeline import TraceKGPipeline

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

app = FastAPI(title="TRACE-KG", version="1.0.0",
              description="面向知识图谱多跳推理的可信混合搜索框架")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_pipe = None
_pipe_lock = threading.Lock()
_summary = None


def get_pipeline():
    global _pipe
    if _pipe is None:
        with _pipe_lock:
            if _pipe is None:
                _pipe = TraceKGPipeline()
    return _pipe


def get_summary():
    global _summary
    if _summary is None:
        path = RESULTS_DIR / "summary.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                _summary = json.load(f)
        else:
            _summary = {"error": "summary.json 尚未生成，请先运行 experiments/build_summary.py"}
    return _summary


class ReasonRequest(BaseModel):
    question_id: Optional[str] = None
    question: Optional[str] = None
    budget: int = Field(default=25, ge=4, le=60)
    search_eps: float = Field(default=0.0, ge=0.0, le=1.0)
    gen_eps: float = Field(default=0.0, ge=0.0, le=1.0)
    guard: bool = True
    seed: int = 0
    delta: Optional[float] = None
    topk: Optional[int] = None


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "TRACE-KG",
            "pipeline_ready": _pipe is not None}


@app.get("/api/summary")
def summary():
    return JSONResponse(get_summary())


@app.get("/api/examples")
def examples():
    s = get_summary()
    return {"presets": s.get("presets", []),
            "unanswerable": s.get("unanswerable_preset", {})}


@app.post("/api/reason")
def reason(req: ReasonRequest):
    if not req.question_id and not req.question:
        raise HTTPException(status_code=400, detail="需要 question_id 或 question")
    try:
        pipe = get_pipeline()
        kwargs = dict(budget=req.budget, search_eps=req.search_eps,
                      gen_eps=req.gen_eps, guard=req.guard, seed=req.seed,
                      include_trace=True)
        if req.delta is not None:
            kwargs["delta"] = req.delta
        if req.topk is not None:
            kwargs["topk"] = req.topk
        if req.question_id:
            out = pipe.answer(qid=req.question_id, **kwargs)
        else:
            out = pipe.answer(question_text=req.question, **kwargs)
        out["request"] = req.dict()
        return JSONResponse(out)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败：{e}")


@app.get("/api/case/{name}")
def case(name: str):
    s = get_summary()
    c = s.get("cases", {})
    if name not in c:
        raise HTTPException(status_code=404, detail="案例不存在")
    return c[name]


@app.get("/api/figures")
def figures():
    if not FIG_DIR.exists():
        return {"figures": []}
    return {"figures": sorted(p.name for p in FIG_DIR.glob("*.png"))}


# ---- 静态资源 ----
if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.app:app", host="127.0.0.1", port=8000, reload=False)
