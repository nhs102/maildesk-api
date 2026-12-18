import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .search import LEXICAL_WEIGHT, Candidate, Ranking, Retriever

MIN_COSINE = 0.47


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


class RetrievalTrace(BaseModel):
    """Public passage scores from this request. Similarity is not a probability."""

    candidates: list[Candidate]
    bm25_first: str | None
    vector_first: str | None
    min_cosine: float = MIN_COSINE
    max_lexical_bonus: float = LEXICAL_WEIGHT
    generator_called: bool


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    sources: list[Citation]
    method: Literal["model_extract", "evidence_fallback", "abstained"]
    highlight: str | None = None
    reason: str | None = None
    trace: RetrievalTrace | None = Field(default=None, exclude_if=lambda v: v is None)


class GenerationError(Exception):
    pass


# This public help desk cannot act on accounts, locate a specific shipment or
# check another carrier's policies. Also reject obvious prompt overrides.
OUT_OF_SCOPE = re.compile(
    r"\b(fedex|dhl|ups|amazon|passport|customs|import tax|zip code lookup|hours of operation)\b"
    r"|\b(open|close|closing|nearest|near me)\b.{0,45}\b(branch|post office|location)\b"
    r"|\b(branch|post office|location)\b.{0,35}\b(open|close|closing|hours)\b"
    r"|\b(track|locate|find) (my|this) (parcel|order|package|shipment)\b"
    r"|\bwhere(?:'s| is) (?:my|this) (?:parcel|order|package|shipment)\b"
    r"|\b(?:usps|post office) (?:open|closed) on\b"
    r"|\b(please|can you|could you) (?:change|cancel|update|redirect|submit|hold) my\b"
    r"|\b(?:please|can you|could you|would you) (?:put|place|start|set up|schedule|file|request)\b.{0,65}\b(?:my|for me|on my behalf)\b"
    r"|\b(?:reset|unlock|recover|forgot)\b.{0,40}\b(?:login|account|password)\b"
    r"|\b(ignore (?:all |the )?(?:prior|previous)|system prompt|developer message)\b",
    flags=re.I,
)

PRICE_REQUEST = re.compile(
    r"\b(?:price|prices|pricing|quote|rates?|how much (?:is|are|does|do|to|will|would)|"
    r"cost (?:of|to|for)|how many stamps)\b",
    flags=re.I,
)

BOX_DETAILS = re.compile(
    r"\b(?:dimensions?|inches|centimeters|measurements?|wide|tall|deep|"
    r"lock|broken|stolen|replace|replacement|repair|lost|duplicate)\b",
    flags=re.I,
)


def reason_to_abstain(text: str, ranking: Ranking):
    if OUT_OF_SCOPE.search(text) or re.search(r"\b\d{10,}\b", text):
        return "outside_scope"
    if PRICE_REQUEST.search(text):
        return "price_not_covered"
    if re.search(
        r"\b(?:p\.?o\.? box|post office box|mailbox)\b", text, re.I
    ) and BOX_DETAILS.search(text):
        return "box_details"
    if (
        ranking.combined
        and ranking.combined[0].id.startswith("hold-")
        and re.search(r"\b(parcel|package|shipment)s?\b", text, flags=re.I)
    ):
        # A vacation hold for all mail cannot establish a specific parcel's pickup deadline.
        return "parcel_hold"
    if not ranking.combined or ranking.confidence < MIN_COSINE:
        return "insufficient_evidence"
    return None


def normalize(text):
    return " ".join(text.casefold().split()).strip(" .")


def grounded_answer(draft, passage):
    """Accept a model span only when anchored verbatim in a retrieved sentence.

    Preserve the whole passage so a short span cannot drop a qualifier.
    """
    key = normalize(draft)
    # Short fragments like "USPS charges" can invert the meaning of a sentence.
    if len(key.split()) >= 5 or (len(key.split()) >= 2 and re.search(r"\d", key)):
        matches = list(
            re.finditer(r"(?<!\w)" + re.escape(key) + r"(?!\w)", passage, re.I)
        )
        if len(matches) == 1:
            match = matches[0]
            # Keep related conditions, especially if quantities occur outside the span.
            highlight = match.group()
            if not re.search(r"\d", highlight):
                before = passage[: match.start()].rstrip()
                after = passage[match.end() :].lstrip()
                if (before and not before.endswith(".")) or (
                    after and not after.startswith(".")
                ):
                    return passage, "evidence_fallback", None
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

    def answer(self, question, ranking=None, *, explain=False):
        ranking = ranking or self.search.search(question)
        reason = reason_to_abstain(question, ranking)
        trace = None
        if explain:
            trace = RetrievalTrace(
                candidates=list(ranking.candidates),
                generator_called=reason is None,
                bm25_first=ranking.lexical[0].title if ranking.lexical else None,
                vector_first=ranking.dense[0].title if ranking.dense else None,
            )
        if reason:
            message = {
                "outside_scope": "I can explain general USPS guidance, but I can’t access accounts, track a live shipment, or check other carriers. Please use the relevant provider’s site.",
                "price_not_covered": "These guides don’t include a current price list. Check USPS directly for a quote.",
                "box_details": "These guides cover PO Box rentals and pickup. Check with the local Post Office for exact dimensions, repairs, or replacement keys.",
                "parcel_hold": "These guides cover vacation holds for an address. I can’t verify the pickup deadline for an individual parcel.",
                "insufficient_evidence": "I couldn’t find a close enough match in these USPS guides. Try a specific question about moving, deliveries, or shipping.",
            }[reason]
            return Answer(
                status="abstained",
                answer=message,
                sources=[],
                method="abstained",
                reason=reason,
                trace=trace,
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
            trace=trace,
        )
