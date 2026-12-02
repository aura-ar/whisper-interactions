import json
from dataclasses import dataclass
from pathlib import Path

from contextual_bandit import (
    NUDGE_TYPES,
    SANDWICH_GOALS,
    SANDWICH_RANKING,
    ContextualCombinatorialThompsonSampling,
    participant_state_directory,
)


@dataclass(frozen=True)
class ParticipantSession:
    state_dir: Path
    experimental_id: str
    policy: ContextualCombinatorialThompsonSampling
    context: dict


def load_participant_state(participant, metadata, base_dir):
    experimental_id = (
        metadata.get("experimental_id")
        or metadata.get("participant_id")
        or participant.identity
    )
    state_dir = participant_state_directory(experimental_id, base_dir)

    context = metadata if isinstance(metadata, dict) else {}
    latest_path = state_dir / "latest_context.json"
    if latest_path.exists():
        try:
            saved = json.loads(latest_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                context = saved.get("next_session_context", saved)
        except (json.JSONDecodeError, OSError):
            pass

    previous_choice = context.get("previous_choice")
    if previous_choice not in SANDWICH_GOALS:
        previous_choice = None

    previous_rank_change = context.get("previous_rank_change")
    max_change = len(SANDWICH_RANKING) - 1
    if (
        isinstance(previous_rank_change, bool)
        or not isinstance(previous_rank_change, int)
        or not -max_change <= previous_rank_change <= max_change
    ):
        previous_rank_change = None

    improvement_target = context.get("most_recent_improvement_target")
    if improvement_target not in SANDWICH_GOALS:
        improvement_target = None

    improvement_nudge = context.get("most_recent_improvement_nudge")
    if improvement_nudge not in NUDGE_TYPES:
        improvement_nudge = None

    normalized_context = {
        "previous_choice": previous_choice,
        "previous_rank_change": previous_rank_change,
        "most_recent_improvement_target": improvement_target,
        "most_recent_improvement_nudge": improvement_nudge,
    }

    policy = ContextualCombinatorialThompsonSampling(
        state_path=state_dir / "bandit_state.json"
    )
    return ParticipantSession(
        state_dir=state_dir,
        experimental_id=str(experimental_id),
        policy=policy,
        context=normalized_context,
    )


def save_session_summary(
    session_state,
    participant_identity,
    timestamp,
    summary,
    summary_path,
):
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    snapshot = {
        "experimental_id": session_state.experimental_id,
        "participant_identity": participant_identity,
        "session_timestamp": timestamp,
        "starting_context": summary["starting_context"],
        "next_session_context": summary["next_session_context"],
    }

    context_dir = session_state.state_dir / "contexts"
    context_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = context_dir / f"context_{timestamp}.json"
    snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    (session_state.state_dir / "latest_context.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8"
    )
    return snapshot_path
