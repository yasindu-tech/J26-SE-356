"""Shapes on the wire for the combined screening result (models/fusion/src/evidence_rule.py).

Screening and triage only: the three results are "No referral needed", "Retest in 2 to 3
months" and "Refer to a specialist". No field says "diagnosis".
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_core import PydanticCustomError

Module = Literal["mri", "voice", "tapping", "gait"]


class ModuleScore(BaseModel):
    """One module's result for this patient (docs/fusion/score-and-strength-table-contract.md, Part A)."""

    module: Module
    usable: bool
    score: float | None = Field(default=None, ge=0, le=1)  # higher = more Parkinson's-like
    reason: str | None = Field(default=None, max_length=500)  # required when not usable
    model_version: str | None = Field(default=None, max_length=200)
    sub_model: str | None = Field(default=None, max_length=50)


class CombineRequest(BaseModel):
    tests: list[ModuleScore] = Field(max_length=4)
    # How common Parkinson's is among the people this clinic screens, e.g. 0.02 for 2 in 100.
    starting_chance: float = Field(gt=0, lt=1)

    @field_validator("tests")
    @classmethod
    def one_per_module(cls, tests: list[ModuleScore]) -> list[ModuleScore]:
        modules = [t.module for t in tests]
        if len(modules) != len(set(modules)):
            raise PydanticCustomError("one_per_module", "One result per module")
        for t in tests:
            if t.usable and t.score is None:
                raise PydanticCustomError(
                    "score_missing", "{module}: a usable result needs a score", {"module": t.module}
                )
        return tests


class Contribution(BaseModel):
    module: Module
    sub_model: str | None
    score: float
    band: str
    strength: float
    strength_low: float
    strength_high: float
    direction: str


class Skipped(BaseModel):
    module: Module
    reason: str


class TableUsed(BaseModel):
    module: Module
    sub_model: str | None
    model_version: str


class IgnoredTable(BaseModel):
    file: str
    reason: str


class CombinedResult(BaseModel):
    rule_version: str
    starting_chance: float
    final_chance: float | None
    range_95: list[float] | None
    range_if_missing_done: list[float] | None = None
    decision: Literal["no_referral", "retest", "refer"] | None
    decision_text: str
    contributions: list[Contribution] = []
    skipped: list[Skipped] = []
    range_crosses_a_line: bool = False
    suggest_next: list[str] = []
    notes: list[str] = []
    # The final chance for the same results at clinics where 1, 2 or 5 in 100 have Parkinson's.
    chance_at_prevalence: dict[str, float] | None = None
    lines: list[float] | None = None  # [low, high], or None while the team has not set them
    tables: list[TableUsed] = []
    ignored_tables: list[IgnoredTable] = []
