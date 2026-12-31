from pydantic import BaseModel


class PCGResponse(BaseModel):

    prediction: str

    confidence: float

    probabilities: dict

    inference_time_ms: float