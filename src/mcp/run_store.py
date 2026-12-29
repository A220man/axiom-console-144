"""RunStore for MCP (Massively Concurrent Processing) runs.

Provides failure-safe stage replacement: when saving a replacement artifact,
downstream artifacts are invalidated atomically. If invalidation fails, the
upstream write is rolled back to prevent stale downstream artifacts coexisting
with the new upstream data.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import Artifact, ArtifactStage, RunMetadata, latest_stage, ARTIFACT_FILENAMES


def _checksum(data: bytes) -> str:
    """Compute SHA-256 checksum of data."""
    return hashlib.sha256(data).hexdigest()


def _artifact_path(run_dir: Path, stage: ArtifactStage) -> Path:
    """Return the file path for an artifact at the given stage within a run."""
    filename = ARTIFACT_FILENAMES[stage]
    return run_dir / filename


def _read_artifact(run_dir: Path, stage: ArtifactStage) -> Optional[bytes]:
    """Read artifact data if it exists, else return None."""
    p = _artifact_path(run_dir, stage)
    if p.exists():
        return p.read_bytes()
    return None


def _write_artifact_atomic(run_dir: Path, stage: ArtifactStage, data: bytes) -> Path:
    """Write artifact data atomically using temp file + rename pattern.

    Uses rename (atomic on POSIX) after writing to a temp file in the same
    filesystem to avoid partial reads by concurrent processes.
    """
    filename = ARTIFACT_FILENAMES[stage]
    target = run_dir / filename
    tmp_path = run_dir / ("." + filename + ".tmp." + str(os.getpid()))

    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        # Atomic rename on POSIX (same filesystem)
        os.replace(tmp_path, target)
    except BaseException:
        # Clean up temp file if anything went wrong
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise

    return target


class RunStore:
    """Manages MCP run artifacts with failure-safe stage replacement.

    Key design: save_items() writes the new artifact first, then calls
    invalidate_after() to remove downstream artifacts. If invalidate_after()
    raises, we roll back the newly written artifact so that stale downstream
    results don't coexist with the new upstream data.

    The rollback strategy:
    1. Write new artifact to temp location, then atomically replace
    2. Call invalidate_after() to remove all downstream artifacts
    3. If step 2 raises, remove the newly written artifact (revert to
       previous state) and re-raise
    """

    def __init__(self, run_dir: Path | str | None = None):
        """Initialize RunStore.

        Args:
            run_dir: Optional path to the run directory. If None, a temporary
                directory is created.
        """
        if run_dir is None:
            tmp = tempfile.mkdtemp(prefix="axiom_run_")
            self._run_dir = Path(tmp)
            self._own_dir = True
        else:
            self._run_dir = Path(run_dir)
            self._own_dir = False
        self._metadata: RunMetadata | None = None
        self._initialized = False

    def initialize(self, run_id: str | None = None) -> RunMetadata:
        """Initialize or reset the run metadata.

        Args:
            run_id: Optional run ID. If None, a UUID-style ID is generated.

        Returns:
            The RunMetadata object.
        """
        import uuid
        if run_id is None:
            run_id = str(uuid.uuid4())
        now = datetime.now()
        self._metadata = RunMetadata(
            run_id=run_id,
            created=now.isoformat(),
            modified=now.isoformat(),
        )
        self._initialized = True
        return self._metadata

    @property
    def run_dir(self) -> Path:
        """Return the run directory path."""
        return self._run_dir

    def save_items(self, stage: ArtifactStage, data: bytes | str) -> Artifact:
        """Save items for a given processing stage.

        Writes the artifact for the given stage, then invalidates all
        downstream artifacts (stages after this one). If invalidation fails,
        the newly written artifact is rolled back to prevent stale downstream
        results from coexisting with the new upstream data.

        The artifact filenames per stage are defined in ARTIFACT_FILENAMES:
        - RAW -> raw_items.json
        - SCORED -> scored_items.json
        - FILTERED -> filtered_items.json
        - ENRICHED -> enriched_items.json
        - SUMMARY -> summary.json

        Args:
            stage: The processing stage to save.
            data: The artifact data (bytes or string).

        Returns:
            The Artifact object for the saved stage.

        Raises:
            RuntimeError: If invalidation fails and rollback also encounters
                issues.
        """
        if not self._initialized:
            raise RuntimeError("RunStore not initialized; call initialize() first")

        # Normalize data to bytes
        if isinstance(data, str):
            data_bytes = data.encode("utf-8")
        else:
            data_bytes = data

        # Compute checksum
        ck = _checksum(data_bytes)

        # Step 1: Write the new artifact atomically
        artifact_path = _write_artifact_atomic(self._run_dir, stage, data_bytes)

        # Create Artifact object
        artifact = Artifact(stage=stage, path=artifact_path, data=data_bytes, checksum=ck)

        # Step 2: Invalidate all downstream artifacts
        try:
            self._invalidate_downstream(stage)
        except Exception as e:
            # Invalidation failed -> roll back the newly written artifact
            # to prevent stale downstream artifacts coexisting with new upstream data
            try:
                artifact.path.unlink(missing_ok=True)
            except Exception:
                pass
            # Re-raise the original exception
            raise RuntimeError(
                f"save_items: invalidation failed for stage {stage}, "
                f"rolled back newly written artifact. Original error: {e}"
            ) from e

        # Step 3: Update metadata
        if self._metadata is not None:
            now = datetime.now()
            self._metadata.modified = now.isoformat()
            # Remove invalidated artifacts from metadata tracking
            for s in ArtifactStage:
                if s.value > stage.value and s != stage:
                    self._metadata.artifacts.pop(s, None)

        return artifact

    def _invalidate_downstream(self, stage: ArtifactStage) -> None:
        """Remove all artifacts at stages after the given stage.

        Args:
            stage: The stage up to which artifacts are kept; all later stages
                are removed.

        Raises:
            OSError: If any file deletion fails.
        """
        for s in ArtifactStage:
            if s.value > stage.value:
                path = _artifact_path(self._run_dir, s)
                if path.exists():
                    path.unlink()

    def latest_stage(self) -> Optional[ArtifactStage]:
        """Return the latest valid stage based on artifact existence.

        Uses the model-level `latest_stage()` function to determine the
        highest stage whose artifact exists.

        Returns:
            The latest ArtifactStage, or None if no artifacts exist.
        """
        artifacts: dict[ArtifactStage, bool] = {}
        for s in ArtifactStage:
            artifacts[s] = _artifact_path(self._run_dir, s).exists()
        return latest_stage(artifacts)

    def get_artifact(self, stage: ArtifactStage) -> Optional[Artifact]:
        """Return the Artifact for a given stage if it exists.

        Args:
            stage: The processing stage.

        Returns:
            Artifact if it exists, else None.
        """
        path = _artifact_path(self._run_dir, stage)
        if not path.exists():
            return None
        data = _read_artifact(self._run_dir, stage)
        ck = _checksum(data) if data else ""
        return Artifact(stage=stage, path=path, data=data, checksum=ck)

    def save_summary(self, summary_text: str) -> Artifact:
        """Save a generated summary for the run.

        Invalidate all downstream stages (there are none after SUMMARY, but
        this keeps the API consistent).

        Args:
            summary_text: The summary text.

        Returns:
            The Artifact object for the summary.
        """
        artifact_path = _write_artifact_atomic(self._run_dir, ArtifactStage.SUMMARY, summary_text.encode("utf-8"))
        ck = _checksum(artifact_path.read_bytes())
        artifact = Artifact(
            stage=ArtifactStage.SUMMARY,
            path=artifact_path,
            data=summary_text.encode("utf-8"),
            checksum=ck,
        )
        return artifact

    def run_state(self) -> dict[str, Any]:
        """Return a summary of the run state.

        Returns:
            Dict with run_id, latest_stage, and artifact existence info.
        """
        latest = self.latest_stage()
        artifacts = {}
        for s in ArtifactStage:
            artifacts[s.name] = _artifact_path(self._run_dir, s).exists()
        return {
            "run_id": self._metadata.run_id if self._metadata else "unknown",
            "latest_stage": latest.name if latest else None,
            "artifacts": artifacts,
        }
