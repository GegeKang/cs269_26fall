"""Teacher AI Functions: closed output types that return a label plus reasoning.

The reasoning field is training-only (it feeds setups 2 and 3); at run time the
compiled student produces just the label.
"""
from typing import Literal

from pydantic import BaseModel, Field

from ai_functions import ai_function
from stream.triage_rules import TRIAGE_RULES
from teacher.bedrock import make_model


class SpamVerdict(BaseModel):
    reasoning: str = Field(description="The key clues that decide the label, in 1-2 sentences (at most 40 words).")
    label: Literal["spam", "not_spam"]


class TriageVerdict(BaseModel):
    reasoning: str = Field(description="Which numbered rule applies and why (sender role, request, deadline, incident), in 1-2 sentences (at most 40 words).")
    label: Literal["urgent", "action_needed", "fyi", "ignore"]


def check_reasoning(v) -> None:
    assert len(v.reasoning.split()) >= 10, "Explain which clues in the email led to the label (at least 10 words)."


def check_triage_reasoning(v) -> None:
    check_reasoning(v)
    assert "rule" in v.reasoning.lower(), "Name the numbered rule that decides the label."


_COMMON = dict(max_attempts=3, coordinator_tools_enabled=False)


def make_teacher_functions(temperature: float = 0.0):
    """Build the two teacher functions (temperature > 0 is used for vote sampling)."""
    model = make_model(temperature=temperature, max_tokens=600)

    @ai_function(model=model, post_conditions=[check_reasoning], **_COMMON)
    def classify_spam(email: str) -> SpamVerdict:
        """
        Decide whether the email below is spam (unsolicited bulk or scam email) or not_spam
        (a normal personal or business email). Do not write any analysis outside the output: answer directly with the
        structured output, giving the clues in the reasoning field first and then the label.
        <email>
        {email}
        </email>
        """

    @ai_function(model=model, post_conditions=[check_triage_reasoning], **_COMMON)
    def triage_email(email: str) -> TriageVerdict:
        """
        You triage a busy employee's inbox. Assign exactly one label to the email below using these rules.
        {TRIAGE_RULES}

        Deadlines count from the day the email was sent. Do not write any analysis outside the output: answer directly with
        the structured output, naming the rule that applies in the reasoning field first and then the label.
        <email>
        {email}
        </email>
        """

    return {"spam": classify_spam, "triage": triage_email}


class SpamLabel(BaseModel):
    label: Literal["spam", "not_spam"]


class TriageLabel(BaseModel):
    label: Literal["urgent", "action_needed", "fyi", "ignore"]


def make_label_only_functions():
    """Same prompts without the reasoning field. Used on a small subset only, to measure what a
    labels-only teacher call costs (setup 1 does not need rationales, so its teacher is cheaper)."""
    model = make_model(temperature=0.0, max_tokens=600)
    # Without a reasoning field the model otherwise writes its analysis as free text before the tool call
    # (billed, then discarded), so the labels-only teacher is told to call the output tool immediately.
    lo = dict(_COMMON, system_prompt="Respond only by calling the output tool, immediately. Never write any text before or after the tool call.")

    @ai_function(model=model, **lo)
    def classify_spam_label(email: str) -> SpamLabel:
        """
        Decide whether the email below is spam (unsolicited bulk or scam email) or not_spam
        (a normal personal or business email). Answer directly with the structured output.
        <email>
        {email}
        </email>
        """

    @ai_function(model=model, **lo)
    def triage_email_label(email: str) -> TriageLabel:
        """
        You triage a busy employee's inbox. Assign exactly one label to the email below using these rules.
        {TRIAGE_RULES}

        Deadlines count from the day the email was sent. Answer directly with the structured output.
        <email>
        {email}
        </email>
        """

    return {"spam": classify_spam_label, "triage": triage_email_label}
