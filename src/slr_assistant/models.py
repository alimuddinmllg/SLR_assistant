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


# 12-aspect peer-review checklist for ML papers (the review team's list, REFORMS-informed).
# key -> (title, sections where the answer normally lives, the question asked of the paper)
APPRAISAL_ASPECTS: list[tuple[str, str, tuple[str, ...], str]] = [
    ("research_novelty", "Research novelty", ("abstract", "introduction", "related_work", "conclusion"),
     "Is the contribution stated precisely, and is it new relative to the closest prior work?"),
    ("literature_review", "Literature review", ("related_work", "introduction"),
     "Does the paper position itself against the relevant, recent prior work, including competing approaches?"),
    ("methodological_validity", "Methodological validity", ("method", "data", "experiments"),
     "Does the method and evaluation actually test the stated claim, under the stated conditions?"),
    ("data_leakage", "Data leakage", ("data", "experiments", "method"),
     "Is the train/test split made at the right unit, with near-duplicates and derived variants kept apart?"),
    ("dataset_bias", "Dataset bias", ("data", "method", "experiments", "limitations"),
     "Are data sources, collection, labelling and class balance described, and are known biases addressed?"),
    ("baseline_selection", "Baseline selection", ("experiments", "results", "related_work"),
     "Are the baselines strong, current and tuned with the same budget, data and protocol?"),
    ("experimental_design", "Experimental design", ("experiments", "data", "method"),
     "Are splits, held-out and independent test data, and the experimental protocol defined before testing?"),
    ("ablation_studies", "Ablation studies", ("results", "experiments", "discussion"),
     "Do ablations isolate which component produces the improvement?"),
    ("statistical_significance", "Statistical significance", ("results", "experiments"),
     "Are results reported over several seeds or folds, with variance, intervals or significance tests?"),
    ("reproducibility", "Reproducibility", ("abstract", "introduction", "experiments", "conclusion", "other"),
     "Are code, data, model weights and settings available so others can rerun the work?"),
    ("evaluation_metrics", "Evaluation metrics", ("experiments", "results", "method"),
     "Are the metrics suited to the task and defined (averaging, positive class, threshold)?"),
    ("generalisability", "Generalisability", ("results", "discussion", "conclusion", "limitations"),
     "Does performance hold on other data, under shift or attack, and are the limits stated?"),
]
ASPECT_KEYS = [a[0] for a in APPRAISAL_ASPECTS]

# Which extracted facts (evidence fields) inform each aspect. Facts keep their own names: they are what the
# extractor finds in the text; aspects are the reviewer's questions built on them.
ASPECT_FACTS: dict[str, tuple[str, ...]] = {
    "research_novelty": ("claim_scope", "novelty_claim"),
    "literature_review": ("related_work",),
    "methodological_validity": ("split_unit", "independent_test", "metric_threshold"),
    "data_leakage": ("split_unit", "leakage"),
    "dataset_bias": ("data_provenance", "dataset_bias"),
    "baseline_selection": ("baseline_fairness",),
    "experimental_design": ("split_unit", "independent_test"),
    "ablation_studies": ("ablations",),
    "statistical_significance": ("uncertainty",),
    "reproducibility": ("artifacts",),
    "evaluation_metrics": ("metric_threshold",),
    "generalisability": ("independent_test", "robustness", "generalisability"),
}
# Aspects a machine can only flag, never settle: the auto rating is capped at "partly".
JUDGEMENT_ASPECTS = {"research_novelty", "literature_review", "methodological_validity"}
FACT_FIELDS = sorted({f for fs in ASPECT_FACTS.values() for f in fs})

# Questions a human reviewer should investigate independently (not answered by the paper's own claims).
CRITICAL_QUESTIONS: dict[str, tuple[str, ...]] = {
    "research_novelty": (
        "Search for the closest prior work yourself: does it already do this on the same task and data?",
        "Is the claimed contribution new in method, in setting, or only in the combination of known parts?",
        "Would the main result still be interesting if the proposed component were replaced by a simple baseline?",
    ),
    "literature_review": (
        "Which well-known competing approaches or recent papers (last 2 years) are missing from the related work?",
        "Are prior results described accurately, or are they set up to look weaker than they are?",
        "Is the gap the paper claims to fill real, or already covered by work it does not cite?",
    ),
    "methodological_validity": (
        "Does the experiment measure what the claim is about (task, population, operating conditions)?",
        "Could a simpler explanation (data artefact, label shortcut, tuning advantage) produce the same result?",
        "Are any design choices made after seeing test results (feature, threshold or model selection on test data)?",
    ),
    "data_leakage": (
        "At what unit was the split made, and can near-duplicates, templates or variants of one source cross it?",
        "Were preprocessing, vocabularies, normalisation or feature selection fitted on training data only?",
        "Is there temporal leakage: training data newer than, or overlapping in time with, the test data?",
        "For pretrained or LLM-based models: could the test set be in the pretraining data?",
    ),
    "dataset_bias": (
        "Who or what produced the data and labels, and which groups, sources, languages or domains are missing?",
        "Is the class balance realistic for deployment, and is performance reported per class or subgroup?",
        "How were labels obtained and checked (annotator agreement, noise), and could labels leak the answer?",
    ),
    "baseline_selection": (
        "Are the strongest current baselines included, not only older or weak ones?",
        "Were baselines re-run with the same data, preprocessing and tuning budget, or copied from other papers?",
        "Is there a trivial baseline (majority class, keyword rule, logistic regression) to show the task is not easy?",
    ),
    "experimental_design": (
        "Were the validation and test sets fixed before experiments, and is the test set used only once?",
        "Is there an independent test set from another source or time period?",
        "Are the number of runs, hyperparameter search space and stopping rules reported for every model?",
    ),
    "ablation_studies": (
        "Does each claimed component have an ablation showing its own effect?",
        "Do the ablations change one factor at a time, with the rest of the pipeline fixed?",
        "Is the gain still there when model size, data size or compute is matched?",
    ),
    "statistical_significance": (
        "Are results averaged over several seeds or folds, with standard deviation or confidence intervals?",
        "Is the improvement larger than the run-to-run variation, and was a significance test applied?",
        "With many comparisons, is there a correction for multiple testing or a pre-stated primary metric?",
    ),
    "reproducibility": (
        "Do the code, data and weights links work, and do they match the version used in the paper?",
        "Are all hyperparameters, prompts, random seeds, hardware and software versions reported?",
        "Could you rerun the main table from the released material without contacting the authors?",
    ),
    "evaluation_metrics": (
        "Is the main metric right for the task and class balance (for example PR-AUC or F1 rather than accuracy)?",
        "Are averaging (macro/micro), positive class and decision threshold stated, and was the threshold chosen on "
        "validation data?",
        "Are metrics from different tasks or datasets compared as if they meant the same thing?",
    ),
    "generalisability": (
        "Does performance hold on data from another source, domain, language or time period?",
        "Is the model tested under distribution shift, adversarial or adaptive inputs?",
        "Are the limits of the claim stated, and do the conclusions stay within them?",
    ),
}

# Old aspect keys (before v1.1) -> new keys, used to migrate stored ratings.
LEGACY_ASPECTS = {
    "claim_scope": "research_novelty", "data_provenance": "dataset_bias", "leakage": "data_leakage",
    "split_unit": "experimental_design", "baseline_fairness": "baseline_selection",
    "metric_threshold": "evaluation_metrics", "uncertainty": "statistical_significance",
    "ablations": "ablation_studies", "artifacts": "reproducibility", "robustness": "generalisability",
    "independent_test": "methodological_validity",
}
# Aspects that feed the ML "result passport" / comparability check.
PASSPORT_ASPECTS = {"data_leakage", "experimental_design", "baseline_selection", "evaluation_metrics"}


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
