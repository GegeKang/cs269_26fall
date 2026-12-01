"""Small JSONL helpers and the shared Bedrock spend tracker."""
import json
import threading
from pathlib import Path

from common.config import DATA_DIR, SPEND_CAP_USD

_spend_lock = threading.Lock()
SPEND_FILE = DATA_DIR / "spend.json"


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


class SpendCapExceeded(RuntimeError):
    pass


def total_spend() -> float:
    if not SPEND_FILE.exists():
        return 0.0
    return json.loads(SPEND_FILE.read_text())["total_usd"]


def record_spend(usd: float, purpose: str) -> float:
    """Add `usd` to the persistent spend ledger; raise once the cap is passed."""
    with _spend_lock:
        ledger = json.loads(SPEND_FILE.read_text()) if SPEND_FILE.exists() else {"total_usd": 0.0, "by_purpose": {}}
        ledger["total_usd"] += usd
        ledger["by_purpose"][purpose] = ledger["by_purpose"].get(purpose, 0.0) + usd
        SPEND_FILE.write_text(json.dumps(ledger, indent=2))
        return ledger["total_usd"]


def check_budget() -> None:
    if total_spend() >= SPEND_CAP_USD:
        raise SpendCapExceeded(f"Bedrock spend ${total_spend():.2f} reached cap ${SPEND_CAP_USD}")
