"""Email-triage task: attribute sampler and the ground-truth rule function.

Each synthetic email is generated from a structured spec (sender role, request,
deadline, incident, ...). Ground truth comes from `triage_label(spec)`, so we
know the exact right answer for every email. The same rules, in words, are given
to the teacher LLM (TRIAGE_RULES) and later to the verifier.
"""
import random

TRIAGE_RULES = """\
Labels: urgent, action_needed, fyi, ignore. Apply the rules in order; the first rule that matches decides the label.
1. If the email reports a production outage or a security incident (breach, compromised account, leaked credentials), the label is urgent, whoever sent it.
2. If the sender is a client and the email has a deadline due today, tomorrow, or within two days, the label is urgent.
3. If the sender is the recipient's manager and the email has a deadline due today, the label is urgent.
4. Otherwise, if the email personally asks the recipient to do a work task (reply, review, approve, send, fix, attend) or has any deadline, the label is action_needed. Generic marketing calls to action ("buy now", "register today") do not count as asking the recipient to do a task.
5. Otherwise, if the email is a newsletter, marketing email or automated notification, the label is ignore.
6. Otherwise, the label is fyi."""

ROLES = ("client", "manager", "coworker", "vendor", "newsletter", "automated")
ROLE_WEIGHTS = (0.22, 0.15, 0.22, 0.13, 0.14, 0.14)
DEADLINE_PHRASES = {
    0: "by end of day today",
    1: "by tomorrow",
    2: "within the next two days",
    3: "within three days",
    5: "within five days",
    7: "within a week",
}

FIRST = ["Dana", "Priya", "Marcus", "Elena", "Tom", "Aisha", "Kenji", "Laura", "Omar", "Sofia", "Ben", "Mei", "Carlos", "Hannah", "Ravi", "Julia"]
LAST = ["Lee", "Patel", "Nguyen", "Garcia", "Smith", "Okafor", "Tanaka", "Rossi", "Haddad", "Kim", "Brown", "Schmidt"]
COMPANIES = ["Acme Corp", "Northwind Health", "Bluefin Logistics", "Helios Energy", "Orbit Retail", "Granite Bank", "Lumen Media", "Cedar Insurance"]
VENDORS = ["CloudNest Hosting", "PrintPro Supplies", "SecureBadge", "DataPipe Analytics", "OfficeHub Furniture"]
NEWSLETTERS = ["TechWeekly", "DevOps Digest", "SaaS Deals", "The Product Letter", "CodeCamp Events"]
SYSTEMS = ["PagerAlert monitoring", "Jenkins CI", "Jira", "Expense Portal", "Calendar", "GitHub"]
TEAMS = ["platform", "data", "design", "sales", "support", "finance"]

TOPICS = {
    "client": ["contract renewal", "invoice question", "feature request", "integration problem", "quarterly review", "data export", "onboarding new users"],
    "manager": ["performance review", "project status", "team offsite", "budget planning", "hiring plan", "roadmap update", "vacation coverage"],
    "coworker": ["code review", "shared slide deck", "lunch plans", "design doc feedback", "bug triage", "release notes", "test environment"],
    "vendor": ["license renewal", "shipment delay", "price change", "support ticket", "service maintenance window"],
    "newsletter": ["industry news roundup", "product discount", "webinar announcement", "conference early-bird tickets", "tips and tricks"],
    "automated": ["build finished", "calendar reminder", "expense approved", "ticket assigned update", "weekly usage report", "error-rate alert"],
}


def sample_spec(rng: random.Random, spec_id: int) -> dict:
    """Sample one email spec. Correlations keep the emails realistic."""
    role = rng.choices(ROLES, ROLE_WEIGHTS)[0]
    incident = None
    if role in ("client", "coworker", "automated", "manager", "vendor") and rng.random() < 0.12:
        incident = rng.choice(["outage", "security"])
    if role in ("newsletter", "automated"):
        has_request = rng.random() < 0.18  # e.g. "renew your subscription", "approve this expense"
    else:
        has_request = rng.random() < 0.75
    deadline_days = rng.choice(list(DEADLINE_PHRASES)) if has_request and rng.random() < 0.7 else None
    # Distractor: urgent-sounding words in emails that are not actually urgent
    false_urgency = role in ("newsletter", "vendor", "coworker") and incident is None and rng.random() < 0.3
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    sender = {
        "client": f"{name} (client, {rng.choice(COMPANIES)})",
        "manager": f"{name} (your manager)",
        "coworker": f"{name} (coworker, {rng.choice(TEAMS)} team)",
        "vendor": f"{name} (vendor, {rng.choice(VENDORS)})",
        "newsletter": f"{rng.choice(NEWSLETTERS)} (newsletter)",
        "automated": f"{rng.choice(SYSTEMS)} (automated notification)",
    }[role]
    spec = {
        "id": spec_id,
        "role": role,
        "sender": sender,
        "topic": rng.choice(TOPICS[role]),
        "incident": incident,
        "has_request": has_request,
        "deadline_days": deadline_days,
        "deadline_phrase": DEADLINE_PHRASES.get(deadline_days),
        "false_urgency": false_urgency,
    }
    spec["label"] = triage_label(spec)
    return spec


def triage_label(spec: dict) -> str:
    """Ground truth: the rules in TRIAGE_RULES, in code (first match wins)."""
    d = spec["deadline_days"]
    if spec["incident"] in ("outage", "security"):
        return "urgent"
    if spec["role"] == "client" and d is not None and d <= 2:
        return "urgent"
    if spec["role"] == "manager" and d == 0:
        return "urgent"
    if spec["has_request"] or d is not None:
        return "action_needed"
    if spec["role"] in ("newsletter", "automated"):
        return "ignore"
    return "fyi"


def render_email(spec: dict, subject: str, body: str) -> str:
    """The text every model sees: a fixed header (sender role is explicit) plus LLM-written content."""
    return f"From: {spec['sender']}\nSubject: {subject}\n\n{body}"
