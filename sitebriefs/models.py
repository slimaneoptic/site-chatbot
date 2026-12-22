from typing import Literal
from pydantic import BaseModel, Field

Category = Literal["sells", "sells_to", "notable"]


class Fact(BaseModel):
    category: Category
    fact: str
    sentence: str
    url: str
    reworded: bool = False   # kept on the second try, in the sentence's own words


class Dropped(BaseModel):
    category: str
    fact: str
    reason: str
    sentence: str | None = None


class Brief(BaseModel):
    company: str
    website: str
    status: Literal["ok", "skipped"]
    skip_reason: str | None = None
    used_browser: list[str] = Field(default_factory=list)
    pages: list[str] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    dropped: list[Dropped] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
