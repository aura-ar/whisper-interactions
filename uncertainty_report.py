"""Report current action uncertainty from the shared persisted bandit."""

from pathlib import Path

from contextual_bandit import (
    BanditAction,
    ContextualCombinatorialThompsonSampling,
)


PROJECT_DIR = Path(__file__).resolve().parent
SHARED_STATE_PATH = PROJECT_DIR / ".ccb_shared_bandit_state.json"


def build_current_report(state_path: Path = SHARED_STATE_PATH) -> str:
    policy = ContextualCombinatorialThompsonSampling(
        state_path=state_path
    )
    context = {
        "attempt": 1,
        "initial_choice": None,
        "previous_choice": None,
        "attempt_history": (),
    }

    lines = [
        "Shared bandit model",
        f"Model observations: {policy.observation_count}",
        (
            "Model status: trained"
            if policy.observation_count
            else "Model status: prior only (no recorded outcomes)"
        ),
        "Evaluation context: no participant choice (baseline)",
        "Current posterior reward estimates (95% credible intervals):",
    ]
    candidates = (
        BanditAction(nudge_type, sandwich_goal)
        for nudge_type in policy.nudge_types
        for sandwich_goal in policy.sandwich_goals
    )
    for action in candidates:
        mean, lower, upper = policy.posterior_reward_interval(context, action)
        lines.append(
            f"{action.nudge_type} -> {action.sandwich_goal} | mean {mean:+.2f} "
            f"| 95% [{lower:+.2f}, {upper:+.2f}]"
        )
    return "\n".join(lines)


def main() -> int:
    print(build_current_report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())