"""FastAPI entry point; model initialization happens only during app startup."""
import argparse
import logging
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from sam3_tool import Settings, DEFAULT_CONCEPTS, configure_runtime, resolve_path, InvalidImageError, InferenceOOMError
configure_runtime()

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool
LOGGER = logging.getLogger(__name__)

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_path: str = Field(min_length=1, description="Absolute image path on the server")
    concepts: list[str] | None = Field(default=None, min_length=1)
    image_type: Literal["pre", "post"] | None = None
    confidence_threshold: float | None = Field(default=None, ge=0, le=1)
    min_mask_area: int | None = Field(default=None, ge=0, strict=True)
    save_visualization: bool = True

    @field_validator("concepts")
    @classmethod
    def validate_concepts(cls, value):
        if value is None:
            return value
        names = [s.strip() for s in value]
        if any(not s for s in names):
            raise ValueError("concepts must contain nonempty strings")
        return list(dict.fromkeys(names))

class MaskResult(BaseModel):
    box: list[float] = Field(min_length=4, max_length=4)
    score: float
    mask: str

class ConceptResult(BaseModel):
    num_masks: int = Field(ge=0)
    masks: list[MaskResult]

class PredictionResponse(BaseModel):
    image: str
    image_type: Literal["pre", "post"] | None = None
    image_size: list[int] = Field(min_length=2, max_length=2)
    concepts: dict[str, ConceptResult]
    total_masks: int
    visualization_path: str | None
    processing_time: float


def create_app(settings=None, predictor_factory=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        factory = predictor_factory
        if factory is None:
            from sam3_tool.scripts.predictor import SAM3Predictor
            factory = SAM3Predictor
        predictor = await run_in_threadpool(factory, settings)
        app.state.predictor = predictor
        try:
            yield
        finally:
            await run_in_threadpool(predictor.close)
            app.state.predictor = None

    app = FastAPI(title="SAM3 concept segmentation", version="1.0.0", lifespan=lifespan)

    def get_predictor(request):
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None or not predictor.ready:
            raise HTTPException(status_code=503, detail="Model is not ready")
        return predictor

    @app.get("/health")
    def health(request: Request):
        return get_predictor(request).health()

    @app.get("/concepts")
    def concepts():
        return {"concepts": list(DEFAULT_CONCEPTS)}

    @app.post("/predict", response_model=PredictionResponse)
    @app.post("/segment_by_path", response_model=PredictionResponse)
    def predict(body: PredictionRequest, request: Request):
        predictor = get_predictor(request)
        try:
            return predictor.predict(**body.model_dump())
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (InvalidImageError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InferenceOOMError as exc:
            LOGGER.exception("SAM3 ran out of memory")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("SAM3 prediction failed")
            raise HTTPException(status_code=500, detail="Inference failed; see server log") from exc

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve SAM3 concept segmentation")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--checkpoint", "--model-path", dest="checkpoint")
    parser.add_argument("--bpe-path")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    settings = replace(Settings(), device=args.device, **{
        name: resolve_path(getattr(args, name))
        for name in ("checkpoint", "bpe_path") if getattr(args, name) is not None
    })
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1)

if __name__ == "__main__":
    main()
