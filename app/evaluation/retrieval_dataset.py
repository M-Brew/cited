"""Questions about the sample documents in data/documents, with the passages that answer them.

Chunk ids are random UUIDs that change whenever a document is re-ingested, so a
case names its relevant chunks by document and by a phrase they contain. The
evaluation runner looks the chunks up when it runs. tests/test_retrieval_dataset.py
checks that every phrase still sits inside a single chunk of its document.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RelevantPassage:
    source_name: str  # file name, as stored in documents.source_name
    text: str         # exact phrase from the chunk; whitespace differences are ignored


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    relevant: tuple[RelevantPassage, ...]
    kind: str  # what the case exercises, for reading the results


EVALUATION_CASES = [
    EvaluationCase(
        question="What is the cancellation fee?",
        kind="fact found in several documents",
        relevant=(
            RelevantPassage("refund-and-cancellation-policy.md", "incur a cancellation fee equal to 15%"),
            RelevantPassage("faq.md", "pay a fee of 15% of the remaining unpaid contract value"),
            RelevantPassage("support-runbook.txt", "The annual cancellation fee is 15%"),
        ),
    ),
    EvaluationCase(
        question="What does PAY-408 mean?",
        kind="exact code (keyword search)",
        relevant=(
            RelevantPassage("api-error-codes.md", "PAY-408 means the payment method was declined with a soft decline"),
            RelevantPassage("faq.md", "PAY-408 is a soft decline from the card issuer"),
            RelevantPassage("billing-and-payments-guide.txt", "PAY-408 means a soft decline"),
        ),
    ),
    EvaluationCase(
        question="What service credit applies when monthly uptime is 98.5%?",
        kind="number inside a range",
        relevant=(
            RelevantPassage("service-level-agreement.txt", "Uptime from 98.0% up to but not including 99.0%: 25% credit"),
        ),
    ),
    EvaluationCase(
        question="What happens to my data after I cancel my subscription?",
        kind="paraphrase (vector search)",
        relevant=(
            RelevantPassage("data-retention-and-privacy.md", "the account enters a 30-day grace period"),
            RelevantPassage("faq.md", "The account enters a 30-day grace period and becomes read-only"),
        ),
    ),
    EvaluationCase(
        question="When will API v1 stop working?",
        kind="paraphrase of 'sunset'",
        relevant=(
            RelevantPassage("release-notes-2026.md", "API v1 is deprecated and will be sunset on 31 December 2026"),
            RelevantPassage("release-notes-2026.md", "API v1: deprecated in June 2026, sunset on 31 December 2026"),
        ),
    ),
    EvaluationCase(
        question="How long are backups kept?",
        kind="fact in Markdown and PDF",
        relevant=(
            RelevantPassage("data-retention-and-privacy.md", "Backups are kept for 35 days on a rolling basis"),
            RelevantPassage("data-retention-and-privacy.md", "Backups are retained for 35 days"),
            RelevantPassage("security-and-compliance.pdf", "and retained for 35 days"),
        ),
    ),
    EvaluationCase(
        question="Which TLS version do public endpoints require?",
        kind="PDF page",
        relevant=(
            RelevantPassage("security-and-compliance.pdf", "public endpoints require TLS 1.3"),
        ),
    ),
    EvaluationCase(
        question="Which company processes payments for Bluebird?",
        kind="PDF page, indirect wording",
        relevant=(
            RelevantPassage("security-and-compliance.pdf", "Stripe for payment processing"),
        ),
    ),
]
