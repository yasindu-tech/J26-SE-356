"""Runs models/fusion/src/combine_cli.py for one patient: JSON in on stdin, JSON out on stdout.

It takes well under a second, so the request waits for it. The process gets only module scores
(no images, recordings or names) and the paths of the strength tables.
"""

from __future__ import annotations

import json
import subprocess
from typing import Protocol

from app.core.config import REPO_ROOT, Settings
from app.core.errors import ScreeningRefusedError, ScreeningUnavailableError


class ScreeningRunner(Protocol):
    def run(self, request: dict) -> dict: ...


class SubprocessScreeningRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(self, request: dict) -> dict:
        s = self.settings
        try:
            done = subprocess.run(
                [s.fusion_python, str(s.fusion_script)],
                input=json.dumps(request),
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=s.fusion_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ScreeningUnavailableError("Combining the results timed out") from None
        except OSError:
            raise ScreeningUnavailableError("The combining step could not start") from None
        try:
            answer = json.loads(done.stdout)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise ScreeningUnavailableError(
                "The combining step could not run: check that models/fusion and numpy are installed"
            )
        if done.returncode == 2 and isinstance(answer.get("error"), str):
            raise ScreeningRefusedError(answer["error"])
        if done.returncode != 0 or "result" not in answer:
            raise ScreeningUnavailableError("The combining step wrote an unexpected answer")
        return answer
