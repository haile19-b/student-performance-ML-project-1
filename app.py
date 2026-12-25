from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn

from src.logger import logging
from src.pipeline.predict_pipeline import (
    CustomData,
    PredictionResponse,
    PredictPipeline,
)


class StudentPerformanceApp:
    """Class-based FastAPI application serving HTML prediction UI and JSON API."""

    def __init__(
        self,
        predict_pipeline: PredictPipeline | None = None,
        templates_dir: str = "templates",
    ):
        self.predict_pipeline = predict_pipeline or PredictPipeline()
        self.templates = Jinja2Templates(directory=templates_dir)
        self.app = FastAPI(
            title="Student Exam Performance Predictor",
            version="0.1.0",
            lifespan=self._lifespan,
        )
        self._register_routes()

    @asynccontextmanager
    async def _lifespan(self, _app: FastAPI):
        if os.path.exists(self.predict_pipeline.config.model_path):
            self.predict_pipeline.load_model()
        yield

    def _register_routes(self) -> None:
        self.app.add_api_route("/", self.index, methods=["GET"], response_class=HTMLResponse)
        self.app.add_api_route(
            "/predictdata",
            self.predict_form,
            methods=["GET"],
            response_class=HTMLResponse,
        )
        self.app.add_api_route(
            "/predictdata",
            self.predict_datapoint,
            methods=["POST"],
            response_class=HTMLResponse,
        )
        self.app.add_api_route(
            "/api/predict",
            self.predict_api,
            methods=["POST"],
            response_model=PredictionResponse,
        )
        self.app.add_api_route("/health", self.health_check, methods=["GET"])

    async def index(self, request: Request):
        return self.templates.TemplateResponse(
            request=request,
            name="index.html",
        )

    async def predict_form(self, request: Request):
        return self.templates.TemplateResponse(
            request=request,
            name="home.html",
            context={"results": None},
        )

    async def predict_datapoint(
        self,
        request: Request,
        gender: str = Form(..., min_length=1),
        ethnicity: str = Form(..., min_length=1),
        parental_level_of_education: str = Form(..., min_length=1),
        lunch: str = Form(..., min_length=1),
        test_preparation_course: str = Form(..., min_length=1),
        reading_score: float = Form(..., ge=0.0, le=100.0),
        writing_score: float = Form(..., ge=0.0, le=100.0),
    ):
        try:
            data = CustomData(
                gender=gender,
                race_ethnicity=ethnicity,
                parental_level_of_education=parental_level_of_education,
                lunch=lunch,
                test_preparation_course=test_preparation_course,
                reading_score=reading_score,
                writing_score=writing_score,
            )
            prediction = self.predict_pipeline.predict_one(data)
            return self.templates.TemplateResponse(
                request=request,
                name="home.html",
                context={"results": round(prediction, 2)},
            )
        except Exception as exc:
            logging.exception("Prediction request failed: %s", exc)
            raise HTTPException(status_code=500, detail="Prediction failed") from exc

    async def predict_api(self, payload: CustomData) -> PredictionResponse:
        try:
            prediction = self.predict_pipeline.predict_one(payload)
            return PredictionResponse(predicted_math_score=round(prediction, 2))
        except Exception as exc:
            logging.exception("API prediction request failed: %s", exc)
            raise HTTPException(status_code=500, detail="Prediction failed") from exc

    async def health_check(self) -> dict[str, str]:
        return {"status": "ok"}


app = StudentPerformanceApp().app


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
