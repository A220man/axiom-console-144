"""Model definitions for MCP (Massively Concurrent Processing) run artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional


class ArtifactStage(Enum):
    """Stages in the processing pipeline, in order."""
    RAW = auto()
    SCORED = auto()
    FILTERED = auto()
    ENRICHED = auto()
    SUMMARY = auto()


class RunState(Enum):
    """Possible states of a run."""
    ACTIVE = auto()
    COMPLETED = auto()
    FAILED = auto()


@dataclass
class Artifact:
    """Represents a single artifact at a given stage."""
    stage: ArtifactStage
    path: Path
    data: Optional[bytes] = None
    checksum: str = ""

    def exists(self) -> bool:
        return self.path.exists()

    def read_text(self) -> str:
        return self.path.read_text()

    def write_text(self, text: str) -> None:
        self.path.write_text(text)


@dataclass
class RunMetadata:
    """Metadata for a processing run."""
    run_id: str
    created: str
    modified: str
    state: RunState = RunState.ACTIVE
    # Maps stage -> Artifact path; the latest valid stage is determined by
    # the highest stage whose artifact exists and whose downstream artifacts
    # have not been invalidated.
    artifacts: dict[ArtifactStage, Artifact] = field(default_factory=dict)


def latest_stage(artifacts: dict[ArtifactStage, bool]) -> Optional[ArtifactStage]:
    """Determine the latest stage based on artifact existence.

    Args:
        artifacts: dict mapping ArtifactStage to whether the artifact exists.

    Returns:
        The highest ArtifactStage whose artifact exists, or None if none exist.
    """
    for stage in reversed(list(ArtifactStage)):
        if artifacts.get(stage, False):
            return stage
    return None


# Default artifact filenames per stage
ARTIFACT_FILENAMES: dict[ArtifactStage, str] = {
    ArtifactStage.RAW: "raw_items.json",
    ArtifactStage.SCORED: "scored_items.json",
    ArtifactStage.FILTERED: "filtered_items.json",
    ArtifactStage.ENRICHED: "enriched_items.json",
    ArtifactStage.SUMMARY: "summary.json",
}
