"""Domain vocabulary shared by every module.

Kept as plain enums / pydantic models so the SQLite store, the CLI and the exporters
agree on the exact same strings.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Mode(str, Enum):
    EXPLORATION = "exploration"
    FORMAL = "formal"


class EvidenceStatus(str, Enum):
    UNVERIFIED = "unverified"  # extracted, locator not yet checked
    AUTO_VERIFIED = "auto_verified"  # value + snippet found at the stored locator by the verifier
    HUMAN_CONFIRMED = "human_confirmed"  # a reviewer confirmed it
    REJECTED = "rejected"  # verifier or reviewer rejected it
    STALE = "stale"  # source document changed since extraction


class Rating(str, Enum):
    MET = "met"
    PARTLY = "partly"
    NOT_MET = "not_met"
    NOT_REPORTED = "not_reported"  # relevant sections were read; the paper does not say
    NOT_ASSESSABLE = "not_assessable"  # source not available / relevant sections not parsed


class Decision(str, Enum):
    INCLUDE = "include"
    EXCLUDE = "exclude"
    UNCLEAR = "unclear"


class ScreeningStage(str, Enum):
    TITLE_ABSTRACT = "title_abstract"
    FULL_TEXT = "full_text"


class GapStatus(str, Enum):
    CANDIDATE = "candidate"
    SUPPORTED = "supported_by_literature"
    EMPIRICALLY_VALIDATED = "empirically_validated"
    ANSWERED = "already_answered"
    REJECTED = "rejected"


class Comparability(str, Enum):
    DIRECT = "direct"  # same dataset+version, split level, eval unit, metric def, threshold
    CONDITIONAL = "conditional"  # comparable once a stated condition is accepted
    NARRATIVE = "narrative_only"  # different task/unit/metric: compare in prose only


class PubType(str, Enum):
    PREPRINT = "preprint"
    JOURNAL = "journal"
    CONFERENCE = "conference"
    OTHER = "other"


# 12-aspect appraisal checklist for ML papers (REFORMS-derived, deck slide "checklist").
# key -> (title, sections where the answer normally lives, the question asked of the paper)
APPRAISAL_ASPECTS: list[tuple[str, str, tuple[str, ...], str]] = [
    ("claim_scope", "Claim and scope", ("abstract", "introduction", "conclusion"),
     "Is the main claim stated precisely, with task, population of documents and conditions?"),
    ("data_provenance", "Data provenance and version", ("data", "method", "experiments"),
     "Are dataset sources, collection dates and version identifiers reported?"),
    ("split_unit", "Split level and unit of analysis", ("data", "experiments", "method"),
     "At which unit was the train/test split made (base document, variant, author, time)?"),
    ("leakage", "Leakage controls", ("data", "experiments", "method"),
     "Are near-duplicates, derived variants and preprocessing fitted on train only controlled?"),
    ("independent_test", "Independent test set", ("experiments", "results"),
     "Is there a test set from an independent source (cross-dataset / out-of-distribution)?"),
    ("baseline_fairness", "Baseline fairness", ("experiments", "results"),
     "Are baselines tuned with the same budget, data and protocol as the proposed method?"),
    ("metric_threshold", "Metric definition and threshold", ("experiments", "results", "method"),
     "Are metrics defined (averaging, positive class) and decision thresholds reported?"),
    ("uncertainty", "Uncertainty: seeds, intervals", ("results", "experiments"),
     "Are results reported over several seeds/folds with variance, CIs or significance tests?"),
    ("ablations", "Ablations: what drives the gain", ("results", "experiments", "discussion"),
     "Do ablations isolate which component produces the improvement?"),
    ("robustness", "Robustness and distribution shift", ("results", "experiments", "discussion"),
     "Is performance tested under shift, adaptive attacks or perturbations?"),
    ("artifacts", "Code, data and weights available", ("abstract", "introduction", "conclusion", "other"),
     "Are code, data and model weights released with a working link?"),
    ("generalisability", "Generalisability and stated limits", ("discussion", "conclusion", "limitations"),
     "Are limitations and the boundary of generalisation stated explicitly?"),
]
ASPECT_KEYS = [a[0] for a in APPRAISAL_ASPECTS]
# Aspects that feed the ML "result passport" / comparability check.
PASSPORT_ASPECTS = {"split_unit", "leakage", "independent_test", "baseline_fairness", "metric_threshold"}


class ResultPassport(BaseModel):
    """Conditions under which a reported number holds. Two numbers are only directly
    comparable when their passports agree on every comparability-relevant field."""

    task: str | None = None  # e.g. "binary_classification", "pairwise_ranking"
    dataset: str | None = None
    dataset_version: str | None = None
    split: str | None = None  # e.g. "test", "val", "held-out"
    split_level: str | None = None  # unit the split was made on, e.g. "base_document", "variant"
    eval_unit: str | None = None  # e.g. "document", "page", "chunk", "pair"
    test_independence: str | None = None  # "internal" | "cross_dataset" | "ood"
    metric: str | None = None  # canonical metric name, e.g. "f1"
    metric_definition: str | None = None  # e.g. "macro", "micro", "positive-class"
    threshold: str | None = None
    model: str | None = None  # row header / system name

    def missing(self) -> list[str]:
        keys = ["task", "dataset", "split_level", "eval_unit", "metric", "test_independence"]
        return [k for k in keys if not getattr(self, k)]


class Protocol(BaseModel):
    title: str
    research_questions: list[str] = Field(min_length=1)
    inclusion_criteria: list[str] = Field(default_factory=list)
    exclusion_criteria: list[str] = Field(default_factory=list)
    search_terms: list[list[str]] = Field(
        default_factory=list,
        description="Concept blocks: OR inside a block, AND between blocks.",
    )
    sources: list[str] = Field(default_factory=lambda: ["openalex", "semantic_scholar", "arxiv"])
    year_from: int | None = None
    year_to: int | None = None
    domain: str | None = None
    project_resources: dict[str, Any] = Field(
        default_factory=dict,
        description="What the team has: datasets, gpu_gb, etc. Used for project-potential and feasibility.",
    )
    registration: str | None = None  # e.g. OSF URL

    @field_validator("research_questions")
    @classmethod
    def _non_empty_rqs(cls, v: list[str]) -> list[str]:
        out = [q.strip() for q in v if q and q.strip()]
        if not out:
            raise ValueError("at least one non-empty research question is required")
        return out


class GapClaim(BaseModel):
    """A testable gap claim, PICO-style for ML evaluation."""

    population: str  # e.g. "benign scientific PDFs discussing prompt injection"
    condition: str  # evaluation condition, e.g. "PDF collection from independent sources"
    comparator: str  # e.g. "existing PDF prompt-injection detectors"
    outcome: str  # e.g. "false-positive rate"

    def text(self) -> str:
        return (f"{self.outcome} of {self.comparator} on {self.population} "
                f"under {self.condition}")
