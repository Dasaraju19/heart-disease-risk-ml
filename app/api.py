"""REST API for the heart disease risk model.

Run locally:
    uvicorn app.api:app --reload
Then open http://127.0.0.1:8000/docs for the interactive docs.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ml import dataset_config as cfg

from .predictor import InvalidPatient, Predictor

R = cfg.NUMERIC_RANGES


class Patient(BaseModel):
    """The 10 inputs. Leave optional ones out (or null) if they were not recorded."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "age": 62, "sex": 1, "chest_pain_type": 4,
        "resting_blood_pressure": 150, "serum_cholesterol_mg_per_dl": None,
        "fasting_blood_sugar_gt_120_mg_per_dl": 0, "resting_ekg_results": 2,
        "max_heart_rate_achieved": 118, "exercise_induced_angina": 1,
        "oldpeak_eq_st_depression": 2.4,
    }})

    age: float = Field(ge=R["age"][0], le=R["age"][1], description="Years")
    sex: Literal[0, 1] = Field(description="0 = female, 1 = male")
    chest_pain_type: Literal[1, 2, 3, 4] = Field(
        description="1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic")
    resting_blood_pressure: float | None = Field(
        None, ge=R["resting_blood_pressure"][0], le=R["resting_blood_pressure"][1],
        description="mm Hg")
    serum_cholesterol_mg_per_dl: float | None = Field(
        None, ge=R["serum_cholesterol_mg_per_dl"][0], le=R["serum_cholesterol_mg_per_dl"][1])
    fasting_blood_sugar_gt_120_mg_per_dl: Literal[0, 1] | None = None
    resting_ekg_results: Literal[0, 1, 2] | None = Field(
        None, description="0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy")
    max_heart_rate_achieved: float | None = Field(
        None, ge=R["max_heart_rate_achieved"][0], le=R["max_heart_rate_achieved"][1])
    exercise_induced_angina: Literal[0, 1] | None = None
    oldpeak_eq_st_depression: float | None = Field(
        None, ge=R["oldpeak_eq_st_depression"][0], le=R["oldpeak_eq_st_depression"][1],
        description="ST depression induced by exercise, mm")


Site = Literal["cleveland", "hungary", "switzerland", "va_long_beach", "new"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    site: Site = Field("new", description="Which hospital's screening threshold to use")
    patient: Patient


class Contribution(BaseModel):
    feature: str
    label: str
    value: float | int | None
    contribution: float = Field(description="Log-odds; positive raises risk")
    direction: str


class PredictResponse(BaseModel):
    probability: float
    threshold: float
    site: str
    decision: Literal["refer", "below_threshold"]
    risk_band: Literal["low", "elevated", "high"]
    imputed: dict[str, float]
    base_log_odds: float
    explanation: list[Contribution]
    warnings: list[str]


def create_app(predictor: Predictor | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor or Predictor.load()
        yield

    api = FastAPI(
        title="Heart Disease Risk API",
        version="2.0",
        description=("Multi-hospital heart disease risk model (Logistic Regression, "
                     "918 patients, 4 hospitals). Research prototype, not a diagnostic device."),
        lifespan=lifespan,
    )

    def get(request: Request) -> Predictor:
        return request.app.state.predictor

    @api.get("/health")
    def health(request: Request) -> dict:
        p = get(request)
        return {"status": "ok", "model_loaded": p is not None,
                "model_version": p.metadata["model_version"]}

    @api.get("/model-info")
    def model_info(request: Request) -> dict:
        return get(request).model_info()

    @api.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> dict:
        patient = body.patient.model_dump(exclude_none=True)
        try:
            return get(request).predict(patient, site=body.site).to_dict()
        except InvalidPatient as e:
            raise HTTPException(status_code=422, detail=e.errors) from e

    return api


app = create_app()
