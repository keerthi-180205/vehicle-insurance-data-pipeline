from typing import Literal

from pandas import DataFrame
from pydantic import BaseModel, Field, field_validator

from src.utils.feature_utils import encode_features

YesNo = Literal["Yes", "No"]
VEHICLE_AGE_IN_DATASET = {"< 1 Year": "< 1 Year", "1 - 2 Years": "1-2 Year", "> 2 Years": "> 2 Years"}


class PredictionInput(BaseModel):
    """
    One customer to score, as sent by the web form or the JSON API.

    The web form does not ask for Gender, Driving_License and Vintage because they
    barely affect the prediction, so these three have default values.
    """
    Age: int = Field(ge=18, le=100)
    Region_Code: float = Field(ge=0, allow_inf_nan=False)
    Previously_Insured: YesNo
    Annual_Premium: float = Field(ge=0, allow_inf_nan=False)
    Policy_Sales_Channel: float = Field(ge=0, allow_inf_nan=False)
    Vehicle_Age: Literal["< 1 Year", "1 - 2 Years", "> 2 Years"]
    Vehicle_Damage: YesNo
    Gender: Literal["Male", "Female"] = "Male"
    Driving_License: YesNo = "Yes"
    Vintage: int = Field(default=150, ge=0)

    @field_validator("Previously_Insured", "Vehicle_Damage", "Driving_License", mode="before")
    @classmethod
    def accept_one_and_zero(cls, value):
        return {"1": "Yes", "0": "No"}.get(str(value), value)

    def to_dataframe(self) -> DataFrame:
        """
        Returns the input as a single row, encoded exactly like the training data.
        """
        row = {
            "Gender": self.Gender,
            "Age": self.Age,
            "Driving_License": int(self.Driving_License == "Yes"),
            "Region_Code": self.Region_Code,
            "Previously_Insured": int(self.Previously_Insured == "Yes"),
            "Vehicle_Age": VEHICLE_AGE_IN_DATASET[self.Vehicle_Age],
            "Vehicle_Damage": self.Vehicle_Damage,
            "Annual_Premium": self.Annual_Premium,
            "Policy_Sales_Channel": self.Policy_Sales_Channel,
            "Vintage": self.Vintage,
        }
        return encode_features(DataFrame([row]))
