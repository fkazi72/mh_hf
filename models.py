from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(..., min_length=1)
    customer_message: str = Field(..., min_length=1)
    current_queue: str = Field(..., min_length=1)
    history: List[str] = Field(default_factory=list)


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: Optional[str] = Field(default=None)
    reassign_queue: Optional[str] = Field(default=None)
    add_tag: Optional[str] = Field(default=None)
    close_ticket: bool = Field(default=False)

    @field_validator("reply", "reassign_queue", "add_tag", mode="before")
    @classmethod
    def _strip_optional_strings(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("Action text fields must be strings or null.")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Action text fields cannot be empty strings.")
        return stripped


class Reward(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float = Field(default=0.0, ge=0.0, le=1.0)
