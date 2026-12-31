from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import (
    pcg,
    ecg,
    reports,
    health
)

app = FastAPI(
    title="CardioSignal Studio API",
    version="1.0.0"
)

# =====================================================
# CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5001",
        "http://localhost:8081",
        "http://localhost:3000",
        "http://localhost:6000",
        "http://localhost",
        "http://localhost:80",
        "http://frontend",
        "http://frontend:80",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# ROUTES
# =====================================================
@app.get("/")
def root():

    return {
        "message": "Backend Running"
    }

app.include_router(
    health.router,
    prefix="/health",
    tags=["Health"]
)

app.include_router(
    pcg.router,
    prefix="/predict/pcg",
    tags=["PCG"]
)

app.include_router(
    ecg.router,
    prefix="/predict/ecg",
    tags=["ECG"]
)

app.include_router(
    reports.router,
    prefix="/reports",
    tags=["Reports"]
)
