import json
import threading
from dataclasses import dataclass
from pathlib import Path

from contextual_bandit import (
    NUDGE_TYPES,
    SANDWICH_GOALS,
    SANDWICH_RANKING,
    ContextualCombinatorialThompsonSampling,
    participant_state_directory,
)


_SHARED_POLICIES = {}
_SHARED_POLICIES_LOCK = threading.Lock()


def load_shared_policy(state_path: Path) -> ContextualCombinatorialThompsonSampling:
    """Return the worker-wide bandit shared by all participant sessions."""

    state_path = state_path.resolve()
    with _SHARED_POLICIES_LOCK:
        policy = _SHARED_POLICIES.get(state_path)
        if policy is None:
            policy = ContextualCombinatorialThompsonSampling(
                state_path=state_path
            )
            _SHARED_POLICIES[state_path] = policy
    return policy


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
        or metadata.get("pp_number")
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

    session_count = context.get("session_count")
    if isinstance(session_count, bool) or not isinstance(session_count, int):
        session_count = 0
    elif session_count < 0:
        session_count = 0

    participant_name = context.get("participant_name")
    if not isinstance(participant_name, str) or not participant_name.strip():
        participant_name = None
    else:
        participant_name = participant_name.strip()

    hobby = context.get("hobby")
    if not isinstance(hobby, str) or not hobby.strip():
        hobby = None
    else:
        hobby = hobby.strip()

    weekend_plans = context.get("weekend_plans")
    if not isinstance(weekend_plans, str) or not weekend_plans.strip():
        weekend_plans = None
    else:
        weekend_plans = weekend_plans.strip()

    normalized_context = {
        "previous_choice": previous_choice,
        "previous_rank_change": previous_rank_change,
        "most_recent_improvement_target": improvement_target,
        "most_recent_improvement_nudge": improvement_nudge,
        "session_count": session_count,
        "participant_name": participant_name,
        "hobby": hobby,
        "weekend_plans": weekend_plans,
    }

    policy = load_shared_policy(
        base_dir.parent / ".ccb_shared_bandit_state.json"
    )
    return ParticipantSession(
        state_dir=state_dir,
        experimental_id=str(experimental_id),
        policy=policy,
        context=normalized_context,
    )


def save_session_summary(
    session_state,
    timestamp,
    summary,
    summary_path,
):
    next_session_context = dict(summary["next_session_context"])
    next_session_context["session_count"] = (
        session_state.context["session_count"] + 1
    )
    summary["next_session_context"] = next_session_context
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    latest_context = {
        "session_timestamp": timestamp,
        "next_session_context": summary["next_session_context"],
    }
    latest_context_path = session_state.state_dir / "latest_context.json"
    latest_context_path.write_text(
        json.dumps(latest_context, indent=2), encoding="utf-8"
    )
    return latest_context_path


def save_session_profile(
    session_state, timestamp, summary_path, latest_context_path, profile
):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    latest_context = json.loads(latest_context_path.read_text(encoding="utf-8"))
    for field in ("participant_name", "hobby", "weekend_plans"):
        if profile[field] is not None:
            summary["next_session_context"][field] = profile[field]
            latest_context["next_session_context"][field] = profile[field]

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if latest_context.get("session_timestamp") == timestamp:
        latest_context_path.write_text(
            json.dumps(latest_context, indent=2), encoding="utf-8"
        )
