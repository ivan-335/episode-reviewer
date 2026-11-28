from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["Character consistency", "Continuity", "Visual defect", "Audio", "Story"]
Severity = Literal["critical", "minor"]


class Shot(BaseModel):
    idx: int
    start: float
    end: float
    keyframes: dict[str, str]  # first | mid | last -> jpg path (full res)


class Candidate(BaseModel):
    """A suspected issue from a detector. Timecode comes from the detector, never from a VLM."""

    t: float
    category: Category
    subtype: str
    detector: str
    score: float = Field(ge=0, le=1)
    claim: str  # what the detector thinks is wrong, fed to the verifier
    images: list[str] = []  # evidence image paths
    numbers: dict[str, float] = {}
    shots: list[int] = []
    skip_vlm: bool = False  # signal strong & objective enough to bypass the VLM verifier


class Issue(BaseModel):
    id: str
    timecode: float
    category: Category
    subtype: str
    description: str
    severity: Severity
    confidence: float
    detector: str
    evidence: str | None = None  # file name inside the job/evidence dir
