import uuid
import shutil
import numpy as np

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from app.services.ecg_service import ECGService

from app.services.visualization import (
    generate_ecg_plotly_json
)

from app.core.paths import TEMP_DIR

router = APIRouter()

service = ECGService()


@router.post("/")
async def predict_ecg(
    file: UploadFile = File(...)
):

    # ==========================================
    # VALIDATE FILE TYPE
    # ==========================================

    if not (
        file.filename.endswith(".npy")
        or file.filename.endswith(".tar")
    ):

        raise HTTPException(
            status_code=400,
            detail="Only NPY or TAR ECG files supported"
        )

    # ==========================================
    # DETERMINE SUFFIX
    # ==========================================

    suffix = (
        ".tar"
        if file.filename.endswith(".tar")
        else ".npy"
    )

    print("FILE:", file.filename)

    print("SUFFIX:", suffix)

    # ==========================================
    # TEMP FILE
    # ==========================================

    filename = (
        f"{uuid.uuid4().hex}{suffix}"
    )

    temp_path = TEMP_DIR / filename

    with open(temp_path, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )

    try:

        # ======================================
        # TAR FLOW
        # ======================================

        if suffix == ".tar":

            print("RUNNING TAR FLOW")

            result = (
                service.segment_from_tar(
                    str(temp_path)
                )
            )

            print(f"TAR Result keys: {result.keys()}")
            print(f"Has plot_json: {'plot_json' in result}")
            print(f"Has regions: {'regions' in result}")

            return result

        # ======================================
        # NPY FLOW
        # ======================================

        print("RUNNING NPY FLOW")

        ecg = np.load(temp_path)

        print(f"Loaded ECG shape: {ecg.shape}")

        result = service.segment(ecg)

        print(f"Service result keys: {result.keys()}")

        plot_json = generate_ecg_plotly_json(
            ecg,
            np.array(
                result["segmentation_mask"]
            )
        )

        result["plot_json"] = plot_json

        print(f"Final result keys: {result.keys()}")
        print(f"plot_json type: {type(result['plot_json'])}")
        print(f"plot_json length: {len(result['plot_json'])}")

        return result

    except Exception as e:

        print(f"Error during segmentation: {str(e)}")
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if temp_path.exists():

            temp_path.unlink()