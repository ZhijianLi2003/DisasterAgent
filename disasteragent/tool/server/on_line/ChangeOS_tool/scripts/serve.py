"""FastAPI service for single-pair building damage assessment."""
import argparse
import logging
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ChangeOS_tool import Settings, class_catalog, configure_runtime

configure_runtime(Settings.from_config().cache_root)

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from ChangeOS_tool.scripts.predictor import ChangeOSPredictor, InferenceOOMError, InvalidImageError

LOGGER = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    pre_image_path: str = Field(min_length=1, description="Absolute pre-disaster image path on the server")
    post_image_path: str = Field(min_length=1, description="Absolute post-disaster image path on the server")


class Building(BaseModel):
    id: int = Field(ge=1)
    damage_level: int = Field(ge=1, le=4)
    mask: str


class PredictionResponse(BaseModel):
    pre_image: str
    post_image: str
    image_size: tuple[int, int]
    num_buildings: int = Field(ge=0)
    buildings: list[Building]


def create_app(settings=None):
    settings = settings or Settings.from_config()

    @asynccontextmanager
    async def lifespan(app):
        predictor = await run_in_threadpool(ChangeOSPredictor, settings)
        app.state.predictor = predictor
        try:
            yield
        finally:
            await run_in_threadpool(predictor.close)
            app.state.predictor = None

    app = FastAPI(title="ChangeOS building damage assessment", version="0.1.0", lifespan=lifespan)

    def get_predictor(request):
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None or not predictor.ready:
            raise HTTPException(status_code=503, detail="Model is not ready")
        return predictor

    @app.get("/health")
    def health(request: Request):
        return get_predictor(request).health()

    @app.get("/classes")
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
            LOGGER.exception("ChangeOS inference ran out of memory")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("ChangeOS inference failed")
            raise HTTPException(status_code=500, detail="Inference failed; see service log") from exc

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve ChangeOS building assessment")
    parser.add_argument("--checkpoint", help="Local TorchScript weight file")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--input-size", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    settings = replace(Settings.from_config(), **{
        name: getattr(args, name)
        for name in ("checkpoint", "device", "input_size")
        if getattr(args, name) is not None
    })
    settings.validate()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
