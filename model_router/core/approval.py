"""Human-in-the-loop controls and media safety.

* Approval checkpoints pause a workflow until a human decides.
* Irreversible actions (publishing, deleting or overwriting source media)
  are never performed without an explicit, named authorisation.
* Output paths are checked so source recordings are never overwritten.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable


class Checkpoint(str, Enum):
    SHORTS_SEGMENTS = "shorts_segments"
    SCRIPT = "script"
    EDIT_DECISIONS = "edit_decisions"
    THUMBNAIL = "thumbnail"
    FINAL_EXPORT = "final_export"
    PUBLISH_METADATA = "publish_metadata"
    CODE_CHANGE = "code_change"
    DEPLOY = "deploy"


class Risk(str, Enum):
    LOW = "low"        # may run automatically when the policy allows
    HIGH = "high"      # always needs a human


class ProtectedAction(str, Enum):
    PUBLISH = "publish"
    DELETE_SOURCE = "delete_source"
    OVERWRITE_SOURCE = "overwrite_source"


@dataclass
class ApprovalRequest:
    checkpoint: str
    step_id: str
    summary: str
    payload: dict
    risk: Risk = Risk.HIGH


@dataclass
class ApprovalDecision:
    approved: bool
    by: str
    note: str = ""
    changes: dict = field(default_factory=dict)   # human edits to the payload


Approver = Callable[[ApprovalRequest], ApprovalDecision | None]


class PendingApproval(Exception):
    def __init__(self, request: ApprovalRequest):
        super().__init__(f"waiting for approval at {request.checkpoint} ({request.step_id})")
        self.request = request


class Rejected(Exception):
    pass


class NotAuthorized(PermissionError):
    pass


@dataclass
class ApprovalGate:
    """Routes approval requests to a human callback.

    ``approver`` returns a decision, or ``None`` when the human has not decided
    yet (the workflow then stops with ``PendingApproval`` and can resume later).
    Without an approver every high-risk checkpoint pauses.
    """
    approver: Approver | None = None
    auto_approve_low_risk: bool = True
    log: list[tuple[ApprovalRequest, ApprovalDecision]] = field(default_factory=list)

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        if req.risk is Risk.LOW and self.auto_approve_low_risk:
            decision = ApprovalDecision(True, "auto", "low-risk step auto-approved by policy")
        else:
            decision = self.approver(req) if self.approver else None
            if decision is None:
                raise PendingApproval(req)
        self.log.append((req, decision))
        if not decision.approved:
            raise Rejected(f"{req.checkpoint} rejected by {decision.by}: {decision.note}")
        return decision


@dataclass(frozen=True)
class Authorization:
    action: ProtectedAction
    target: str
    granted_by: str


@dataclass
class ActionGuard:
    authorizations: list[Authorization] = field(default_factory=list)

    def require(self, action: ProtectedAction, target: str) -> None:
        for a in self.authorizations:
            if a.action is action and a.target in (target, "*") and a.granted_by:
                return
        raise NotAuthorized(f"{action.value} on {target!r} needs explicit authorization")


def safe_output_path(source: str | os.PathLike, output: str | os.PathLike,
                     overwrite: bool = False) -> Path:
    """Validate an output path for a render. Never the source, never a silent overwrite."""
    src, out = Path(source).resolve(), Path(output).resolve()
    if src == out:
        raise NotAuthorized("output path is the source recording; source media is never overwritten")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass overwrite=True to replace a previous render")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out
