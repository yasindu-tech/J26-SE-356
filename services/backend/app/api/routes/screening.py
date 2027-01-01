from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_clinician, get_screening_runner
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.models.clinician import Clinician
from app.schemas.errors import ErrorResponse
from app.schemas.screening import CombinedResult, CombineRequest
from app.services import screening_service
from app.workers.screening_runner import ScreeningRunner

router = APIRouter(prefix="/screening", tags=["screening"])


@router.post(
    "/combine",
    response_model=CombinedResult,
    status_code=status.HTTP_200_OK,
    summary="Combine one patient's test results into one screening result",
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def combine(
    request: CombineRequest,
    clinician: Clinician = Depends(get_current_clinician),
    db: Session = Depends(get_db),
    runner: ScreeningRunner = Depends(get_screening_runner),
    settings: Settings = Depends(get_settings),
) -> CombinedResult:
    return screening_service.combine(db, clinician, request, runner, settings)
