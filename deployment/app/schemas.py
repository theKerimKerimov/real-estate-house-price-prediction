from pydantic import BaseModel, Field


class PropertyItem(BaseModel):
    """Raw property record matching the original CSV column format."""

    status: str | None = Field(None, examples=["Active", "for sale"])
    private_pool: str | None = Field(None, alias="private pool", examples=["yes"])
    propertyType: str | None = Field(None, examples=["Single Family Home"])
    baths: str | None = Field(None, examples=["3.5", "3 Baths"])
    homeFacts: str | None = Field(
        None,
        examples=[
            "{'atAGlanceFacts': [{'factValue': '2019', 'factLabel': 'Year built'}, "
            "{'factValue': '5828 sqft', 'factLabel': 'lotsize'}]}"
        ],
    )
    fireplace: str | None = Field(None, examples=["Gas Logs", "yes"])
    schools: str | None = Field(
        None,
        examples=["[{'rating': ['4', '7'], 'data': {}}]"],
    )
    sqft: str | None = Field(None, examples=["2900", "1,947 sqft"])
    beds: str | None = Field(None, examples=["4", "3 Beds"])
    state: str | None = Field(None, examples=["TX", "CA"])
    stories: str | None = Field(None, examples=["2.0"])
    PrivatePool: str | None = Field(None, examples=["yes"])

    model_config = {"populate_by_name": True}


class BatchRequest(BaseModel):
    items: list[PropertyItem] = Field(..., min_length=1)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "items": [
                        {
                            "status": "Active",
                            "propertyType": "Single Family Home",
                            "sqft": "2500",
                            "beds": "4",
                            "baths": "3",
                            "stories": "2",
                            "state": "TX",
                            "fireplace": "Gas Logs",
                            "private pool": None,
                            "PrivatePool": "yes",
                            "homeFacts": "{'atAGlanceFacts': [{'factValue': '2005', 'factLabel': 'Year built'}, {'factValue': '8000 sqft', 'factLabel': 'lotsize'}, {'factValue': 'Forced Air', 'factLabel': 'Heating'}, {'factValue': 'Central', 'factLabel': 'Cooling'}, {'factValue': 'Attached Garage', 'factLabel': 'Parking'}]}",
                            "schools": "[{'rating': ['7', '8', '6'], 'data': {'Distance': ['1.2mi', '2.5mi', '3.0mi']}}]",
                        }
                    ]
                }
            ]
        }
    }


class PredictionResult(BaseModel):
    predicted_price: float = Field(..., description="Predicted price in USD")
    predicted_log_price: float = Field(..., description="Predicted log1p(price)")


class BatchResponse(BaseModel):
    predictions: list[PredictionResult]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    max_batch_size: int
