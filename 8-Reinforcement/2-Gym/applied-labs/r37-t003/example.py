"""Finite-state reward trace comparing step-by-step simulation with closed-form evaluation.

Simulation notice: Implements a bounded three-state chain (states 0, 1, 2)
with terminal state 2 and a 5-step episode cap using Python standard library only.
It does not invoke OpenAI Gym / Gymnasium, physics engines, or trained RL agents.
"""

from __future__ import annotations

from dataclasses import dataclass

START_STATE = 0
TERMINAL_STATE = 2
MAX_STEPS = 5
VALID_ACTIONS = frozenset({"left", "right"})


@dataclass(frozen=True)
class StepRecord:
    """Single transition in a finite-state reward trace."""

    step: int
    state_before: int
    action: str
    state_after: int
    reward: int
    done: bool


@dataclass(frozen=True)
class EpisodeSummary:
    """Outcome of running a finite-state episode."""

    final_state: int
    total_reward: int
    steps_taken: int
    terminated: bool
    capped: bool
    trace: tuple[StepRecord, ...]


def simulate_episode(
    actions: list[str] | tuple[str, ...],
    start_state: int = START_STATE,
    max_steps: int = MAX_STEPS,
) -> EpisodeSummary:
    """Approach 1: Direct step-by-step state-machine rollout with reward trace."""
    if start_state not in (0, 1, 2):
        raise ValueError(f"start_state must be 0, 1, or 2; got {start_state}")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive; got {max_steps}")

    state = start_state
    total_reward = 0
    trace: list[StepRecord] = []

    if state == TERMINAL_STATE:
        return EpisodeSummary(
            final_state=state,
            total_reward=0,
            steps_taken=0,
            terminated=True,
            capped=False,
            trace=(),
        )

    for action in actions:
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected 'left' or 'right'")
        if len(trace) >= max_steps:
            break

        next_state = max(0, state - 1) if action == "left" else min(TERMINAL_STATE, state + 1)
        entered_terminal = next_state == TERMINAL_STATE and state != TERMINAL_STATE
        reward = 1 if entered_terminal else 0
        done = next_state == TERMINAL_STATE

        trace.append(
            StepRecord(
                step=len(trace) + 1,
                state_before=state,
                action=action,
                state_after=next_state,
                reward=reward,
                done=done,
            )
        )
        state = next_state
        total_reward += reward

        if done:
            break

    terminated = state == TERMINAL_STATE
    capped = (not terminated) and (len(trace) == max_steps)
    return EpisodeSummary(
        final_state=state,
        total_reward=total_reward,
        steps_taken=len(trace),
        terminated=terminated,
        capped=capped,
        trace=tuple(trace),
    )


def independent_net_displacement_eval(
    actions: list[str] | tuple[str, ...],
    start_state: int = START_STATE,
    max_steps: int = MAX_STEPS,
) -> tuple[int, int, int, bool]:
    """Approach 2: Simpler independent calculation tracking clamped position within step cap.

    Returns (final_state, total_reward, steps_taken, terminated) without building
    per-step transition objects, scanning truncated actions up to max_steps.
    """
    if start_state not in (0, 1, 2):
        raise ValueError(f"start_state must be 0, 1, or 2; got {start_state}")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive; got {max_steps}")
    for action in actions:
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected 'left' or 'right'")

    if start_state == TERMINAL_STATE:
        return (TERMINAL_STATE, 0, 0, True)

    pos = start_state
    steps = 0
    for action in actions[:max_steps]:
        steps += 1
        pos = 0 if (action == "left" and pos == 0) else (pos - 1 if action == "left" else pos + 1)
        if pos == TERMINAL_STATE:
            return (TERMINAL_STATE, 1, steps, True)

    return (pos, 0, steps, False)


EXPECTED_OUTCOME_TABLE: dict[tuple[str, ...], tuple[int, int, int, bool]] = {
    ("right", "right"): (2, 1, 2, True),
    ("left", "left", "left", "left", "left"): (0, 0, 5, False),
    ("right", "left", "right", "right"): (2, 1, 4, True),
    ("right", "left", "right", "left", "right", "right"): (1, 0, 5, False),
}


if __name__ == "__main__":
    for seq in EXPECTED_OUTCOME_TABLE:
        sim = simulate_episode(seq)
        ind = independent_net_displacement_eval(seq)
        print(
            f"actions={list(seq)} -> sim=(state={sim.final_state}, reward={sim.total_reward}, "
            f"steps={sim.steps_taken}, done={sim.terminated}) | independent={ind}"
        )
