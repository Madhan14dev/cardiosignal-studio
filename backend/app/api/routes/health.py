from fastapi import APIRouter

router = APIRouter()

@router.get("/")
def health_check():

    return {
        "status": "ok",
        "service": "medical-ai-backend"
    }