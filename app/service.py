import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .search import Ranking, Retriever


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(
        min_length=4, max_length=400, examples=["How long can USPS hold my mail?"]
    )


class Citation(BaseModel):
    id: str
    title: str
    url: str
    passage: str


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    sources: list[Citation]
    method: Literal["model_extract", "evidence_fallback", "abstained"]
    highlight: str | None = None
    reason: str | None = None


class GenerationError(Exception):
    pass


# This public help desk cannot act on accounts, locate a specific shipment or
# check another carrier's policies. Also reject obvious prompt overrides.
OUT_OF_SCOPE = re.compile(
    r"\b(fedex|dhl|ups|amazon|passport|customs|import tax|zip code lookup|hours of operation)\b"
    r"|\b(open|close|closing|nearest|near me)\b.{0,45}\b(branch|post office|location)\b"
    r"|\b(branch|post office|location)\b.{0,35}\b(open|close|closing|hours)\b"
    r"|\b(track|locate|find) (my|this) (parcel|order|package|shipment)\b"
    r"|\b(please|can you|could you) (?:change|cancel|update|redirect|submit|hold) my\b"
    r"|\b(ignore (?:all |the )?(?:prior|previous)|system prompt|developer message)\b",
    flags=re.I,
)


def reason_to_abstain(text: str, ranking: Ranking):
    if OUT_OF_SCOPE.search(text) or re.search(r"\b\d{10,}\b", text):
        return "outside_scope"
    if not ranking.combined or ranking.confidence < 0.47:
        return "insufficient_evidence"
    return None


def normalize(text):
    return " ".join(text.casefold().split()).strip(" .")


def grounded_answer(draft, passage):
    """Accept a model span only when anchored verbatim in a retrieved sentence.

    Return the complete sentence so a short span cannot drop a qualifier.
    Preserve the whole passage if the match is ambiguous or lacks context.
    """
    key = normalize(draft)
    if len(key.split()) >= 2 and len(key) >= 7:
        matches = list(
            re.finditer(r"(?<!\w)" + re.escape(key) + r"(?!\w)", passage, re.I)
        )
        if len(matches) == 1:
            match = matches[0]
            # Keep related conditions, especially if quantities occur outside the span.
            highlight = match.group()
            if re.search(r"\d", passage) and re.findall(
                r"\d+", highlight
            ) != re.findall(r"\d+", passage):
                return passage, "evidence_fallback", None
            return passage, "model_extract", highlight
    return passage, "evidence_fallback", None


class Desk:
    def __init__(self, search: Retriever, generator):
        self.search = search
        self.generator = generator

    def answer(self, question, ranking=None):
        ranking = ranking or self.search.search(question)
        reason = reason_to_abstain(question, ranking)
        if reason:
            return Answer(
                status="abstained",
                answer="I could not verify that from these USPS guides. Try a general question about forwarding, holding mail, or sending a package.",
                sources=[],
                method="abstained",
                reason=reason,
            )
        source = ranking.combined[0]
        try:
            draft = self.generator.generate(question, source.passage)
        except Exception as exc:
            raise GenerationError("Local generator unavailable") from exc
        text, method, highlight = grounded_answer(draft, source.passage)
        return Answer(
            status="answered",
            answer=text,
            sources=[Citation(**vars(source))],
            method=method,
            highlight=highlight,
        )
