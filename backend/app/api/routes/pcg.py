import uuid
import shutil

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from app.services.pcg_service import PCGService

from app.core.paths import TEMP_DIR

router = APIRouter()

service = PCGService()


@router.post("/")
async def predict_pcg(
    file: UploadFile = File(...)
):

    if not file.filename.endswith(".wav"):

        raise HTTPException(
            status_code=400,
            detail="Only WAV files supported"
        )

    filename = f"{uuid.uuid4().hex}.wav"

    temp_path = TEMP_DIR / filename

    with open(temp_path, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )

    try:

        result = service.predict(
            str(temp_path)
        )

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if temp_path.exists():
            temp_path.unlink()