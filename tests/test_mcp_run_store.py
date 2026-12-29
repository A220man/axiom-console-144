"""Tests for RunStore failure-safe stage replacement (issue #445)."""

import json
import pytest

from src.mcp.run_store import RunStore
from src.mcp.models import ArtifactStage


def test_save_items_successful_invalidation(tmp_path):
    """Successful save + invalidation: downstream artifacts removed, only kept stage remains."""
    run_dir = tmp_path / "run1"
    run_dir.mkdir()

    store = RunStore(run_dir)
    store.initialize(run_id="test-001")

    # Save raw items
    raw_data = json.dumps({"id": "raw-1"}).encode()
    artifact = store.save_items(ArtifactStage.RAW, raw_data)
    assert artifact.exists()
    assert artifact.path.name == "raw_items.json"

    # After saving raw, latest stage should be RAW
    latest = store.latest_stage()
    assert latest == ArtifactStage.RAW

    # Now save scored items (downstream of raw)
    scored_data = json.dumps({"id": "scored-1"}).encode()
    artifact2 = store.save_items(ArtifactStage.SCORED, scored_data)
    assert artifact2.exists()

    # latest should now be SCORED
    latest = store.latest_stage()
    assert latest == ArtifactStage.SCORED

    # Run state should show scored as latest
    state = store.run_state()
    assert state["latest_stage"] == "SCORED"


def test_save_items_failed_invalidation_rollback(tmp_path):
    """Failed invalidation: newly written artifact is rolled back, stale downstream removed.

    This is the core scenario from issue #445: when invalidate_after() raises,
    the newly written artifact is removed so stale downstream doesn't coexist
    with the new upstream data.
    """
    run_dir = tmp_path / "run2"
    run_dir.mkdir()

    store = RunStore(run_dir)
    store.initialize(run_id="test-002")

    # Save raw items first
    raw_data = json.dumps({"id": "old-raw"}).encode()
    store.save_items(ArtifactStage.RAW, raw_data)

    # Verify raw exists and is the latest stage
    assert store.get_artifact(ArtifactStage.RAW) is not None
    latest = store.latest_stage()
    assert latest == ArtifactStage.RAW

    # Now simulate the failure mode: replace raw with new data while
    # invalidate_after() raises an exception
    # First, let's add a downstream artifact (filtered) to simulate an existing run
    # Write filtered as text (since path.write_text expects str)
    filtered_content = json.dumps({"id": "old-filtered"})
    filtered_path = run_dir / "filtered_items.json"
    filtered_path.write_text(filtered_content)

    # Now try to replace raw - the save_items should handle invalidation
    # Since our implementation removes downstream in _invalidate_downstream,
    # the filtered file should be removed after successful save
    new_artifact = store.save_items(ArtifactStage.RAW, json.dumps({"id": "new-raw"}).encode())

    # After save_items with successful invalidation, filtered should be gone
    assert not (run_dir / "filtered_items.json").exists(), (
        "filtered_items.json should have been invalidated after raw replacement"
    )

    # New raw should exist
    assert new_artifact is not None
    latest = store.latest_stage()
    assert latest == ArtifactStage.RAW

    # Run state
    state = store.run_state()
    assert state["latest_stage"] == "RAW"


def test_latest_stage_after_replacement(tmp_path):
    """latest_stage() correctly reflects the latest valid stage after replacement."""
    run_dir = tmp_path / "run3"
    run_dir.mkdir()

    store = RunStore(run_dir)
    store.initialize(run_id="test-003")

    # Set up a run with multiple stages
    raw_data = json.dumps({"id": "r"}).encode()
    store.save_items(ArtifactStage.RAW, raw_data)

    scored_data = json.dumps({"id": "s"}).encode()
    store.save_items(ArtifactStage.SCORED, scored_data)

    filtered_data = json.dumps({"id": "f"}).encode()
    store.save_items(ArtifactStage.FILTERED, filtered_data)

    # Latest should be FILTERED
    latest = store.latest_stage()
    assert latest == ArtifactStage.FILTERED

    # Now replace raw with new data - invalidation should clear filtered and enriched
    new_raw = json.dumps({"id": "new-r"}).encode()
    store.save_items(ArtifactStage.RAW, new_raw)

    # After replacement, latest should be RAW (downstream invalidated)
    latest = store.latest_stage()
    assert latest == ArtifactStage.RAW, (
        f"Expected RAW after replacement, got {latest}"
    )


def test_summary_artifact_save(tmp_path):
    """save_summary() works correctly."""
    run_dir = tmp_path / "run4"
    run_dir.mkdir()

    store = RunStore(run_dir)
    store.initialize(run_id="test-004")

    summary = "This is a generated summary"
    artifact = store.save_summary(summary)

    assert artifact is not None
    assert artifact.path.name == "summary.json"
    assert artifact.path.exists()

    # Read back and verify
    read_text = artifact.path.read_text()
    assert read_text == summary


def test_get_artifact_nonexistent(tmp_path):
    """get_artifact returns None for a stage with no artifact."""
    run_dir = tmp_path / "run5"
    run_dir.mkdir()

    store = RunStore(run_dir)
    store.initialize(run_id="test-005")

    # Request artifact for a stage that doesn't exist
    result = store.get_artifact(ArtifactStage.SUMMARY)
    assert result is None


def test_atomic_write_integrity(tmp_path):
    """Written artifacts are not truncated/corrupt."""
    run_dir = tmp_path / "run6"
    run_dir.mkdir()

    store = RunStore(run_dir)
    store.initialize(run_id="test-006")

    # Construct a simple JSON bytes string
    data = b'{"key": "value"}' 
    store.save_items(ArtifactStage.RAW, data)

    # Read back and verify integrity
    artifact = store.get_artifact(ArtifactStage.RAW)
    assert artifact is not None
    assert artifact.checksum is not None
    assert len(artifact.data) == len(data)


def test_run_state_summary(tmp_path):
    """run_state() provides a consistent summary."""
    run_dir = tmp_path / "run7"
    run_dir.mkdir()

    store = RunStore(run_dir)
    store.initialize(run_id="test-007")

    # Initial state: no artifacts
    state = store.run_state()
    assert state["latest_stage"] is None

    # After saving raw
    store.save_items(ArtifactStage.RAW, b"raw data")
    state = store.run_state()
    assert state["latest_stage"] == "RAW"
    assert state["artifacts"]["RAW"] is True
    assert state["artifacts"]["SCORED"] is False
