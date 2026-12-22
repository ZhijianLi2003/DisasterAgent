"""FastAPI service: load one model per process and reuse it for all requests."""

import argparse
import logging
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

# Direct execution works from any directory; no dependency on the parent training package.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from DTR_tool import Settings, configure_runtime

configure_runtime()

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from DTR_tool import class_catalog
from DTR_tool.scripts.predictor import DTRPredictor, InferenceOOMError, InvalidImageError

LOGGER = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    pre_image_path: str = Field(min_length=1, description="Absolute path to the pre-disaster image on this server")
    post_image_path: str = Field(min_length=1, description="Absolute path to the post-disaster image on this server")


class ClassInfo(BaseModel):
    class_index: int
    disaster_type: str


class PredictionResponse(ClassInfo):
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    image_size: int
    num_classes: int
    amp: bool


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A bad checkpoint or DINO path fails startup rather than serving random predictions.
        predictor = await run_in_threadpool(DTRPredictor, settings)
        app.state.predictor = predictor
        try:
            yield
        finally:
            await run_in_threadpool(predictor.close)
            app.state.predictor = None

    app = FastAPI(
        title="DTRNetV2 disaster type recognition",
        version="0.2.0",
        description="Classify a pre/post image pair into one of ten disaster types.",
        lifespan=lifespan,
    )

    def get_predictor(request: Request) -> DTRPredictor:
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None or not predictor.ready:
            raise HTTPException(status_code=503, detail="Model is not ready")
        return predictor

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        return get_predictor(request).health()

    @app.get("/classes", response_model=list[ClassInfo])
    def classes():
        return class_catalog()

    @app.post("/predict", response_model=PredictionResponse)
    def predict(body: PredictionRequest, request: Request):
        predictor = get_predictor(request)
        try:
            return predictor.predict(body.pre_image_path, body.post_image_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidImageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InferenceOOMError as exc:
            LOGGER.exception("DTR inference ran out of GPU memory")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("DTR inference failed")
            raise HTTPException(status_code=500, detail="Inference failed; see the service log") from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve DTRNetV2 with FastAPI")
    parser.add_argument("--dino-model-path", "--dino_model_path", dest="dino_model_path")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    settings = replace(Settings.from_env(), **{
        key: getattr(args, key)
        for key in ("dino_model_path", "checkpoint", "device", "amp")
        if getattr(args, key) is not None
    })
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn
    # Multiple workers would each allocate a full model on the GPU.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
