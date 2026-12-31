import json

from fastapi import (
    APIRouter,
    HTTPException
)

from app.core.paths import REPORTS_DIR

router = APIRouter()


@router.get("/pcg")
def get_pcg_report():

    report_path = (
        REPORTS_DIR
        / "pcg_metrics.json"
    )

    if not report_path.exists():

        raise HTTPException(
            status_code=404,
            detail="PCG report not found"
        )

    with open(report_path) as f:

        return json.load(f)


@router.get("/ecg")
def get_ecg_report():

    report_path = (
        REPORTS_DIR
        / "ecg_metrics.json"
    )

    if not report_path.exists():

        raise HTTPException(
            status_code=404,
            detail="ECG report not found"
        )

    with open(report_path) as f:

        return json.load(f)