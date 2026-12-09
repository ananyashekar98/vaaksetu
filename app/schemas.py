from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TranscriptionCreate(BaseModel):
    title: str = Field(default="Untitled", max_length=200)
    text: str = Field(min_length=1)
    language: str = Field(default="auto", max_length=32)
    source: str = Field(default="live", max_length=16)
    duration_sec: float = Field(default=0.0, ge=0)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be blank")
        return v

    @field_validator("title")
    @classmethod
    def _title_default(cls, v: str) -> str:
        return v.strip() or "Untitled"


class TranscriptionUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    text: str | None = Field(default=None, min_length=1)
    language: str | None = Field(default=None, max_length=32)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not v:
            raise ValueError("text must not be blank")
        return v


class TranscriptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    text: str
    language: str
    source: str
    duration_sec: float
    word_count: int
    created_at: datetime
    updated_at: datetime


class Page(BaseModel):
    items: list[TranscriptionOut]
    total: int
    page: int
    page_size: int
