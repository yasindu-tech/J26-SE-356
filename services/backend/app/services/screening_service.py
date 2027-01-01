"""The combined screening result: one patient's module scores, multiplied through each module's
strength table (models/fusion/src/evidence_rule.py).

Nothing is stored: the desktop sends the scores it already has, gets the result back, and only
an audit entry records that a result was worked out (which modules, no scores, no names).
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ScreeningUnavailableError
from app.models.audit_log import AuditLogEntry
from app.models.clinician import Clinician
from app.schemas.screening import CombinedResult, CombineRequest
from app.workers.screening_runner import ScreeningRunner


def referral_lines(settings: Settings) -> list[float] | None:
    """Both lines, in order, or None: one line alone never gives a decision."""
    low, high = settings.referral_line_low, settings.referral_line_high
    if low is None or high is None:
        return None
    if not 0 < low < high < 1:
        raise ScreeningUnavailableError(
            "The referral lines in the backend settings are not valid (need 0 < low < high < 1)"
        )
    return [low, high]


def table_paths(settings: Settings) -> list[str]:
    root = settings.fusion_tables_root
    return sorted(str(p) for p in root.glob(settings.fusion_table_pattern) if p.is_file())


def combine(
    db: Session,
    clinician: Clinician,
    request: CombineRequest,
    runner: ScreeningRunner,
    settings: Settings,
) -> CombinedResult:
    lines = referral_lines(settings)
    answer = runner.run(
        {
            "tests": [t.model_dump() for t in request.tests],
            "starting_chance": request.starting_chance,
            "lines": lines,
            "table_paths": table_paths(settings),
        }
    )
    result = CombinedResult.model_validate(
        answer["result"]
        | {
            "chance_at_prevalence": answer.get("chance_at_prevalence"),
            "lines": lines,
            "tables": answer.get("tables", []),
            "ignored_tables": answer.get("ignored_tables", []),
        }
    )
    used = ",".join(c.module for c in result.contributions) or "none"
    db.add(AuditLogEntry(clinician_id=clinician.id, action="screening_combine", detail=used))
    db.commit()
    return result
