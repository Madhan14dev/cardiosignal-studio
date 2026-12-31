from pydantic import BaseModel


class ECGResponse(BaseModel):

    segmentation_mask: list

    detected_regions: list

    plot_json: str