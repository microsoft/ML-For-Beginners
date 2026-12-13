# R37-T003: Finite-State Reward Trace — Compare Two Approaches

> **Simulation Notice:** This example is a deterministic finite-state chain simulation using Python 3 standard library only. It does **not** use OpenAI Gym / Gymnasium, CartPole physics, external APIs, GPUs, or trained RL models.

## Connection to `8-Reinforcement/2-Gym` ("CartPole Skating")
In `8-Reinforcement/2-Gym/README.md`, an agent interacts with an environment step by step, receiving observations, rewards, and `done` signals until reaching a terminal condition or step limit. This lab isolates that exact loop on a minimal 3-state chain (`0 -> 1 -> 2`) so state transitions, sparse terminal reward (`+1` only when entering state `2`), and the `5`-step episode cap can be verified deterministically.

## Two Approaches Compared on Identical Inputs
1. **Direct Step-by-Step Rollout (`simulate_episode`):** Tracks every transition (`StepRecord` with `step`, `state_before`, `action`, `state_after`, `reward`, `done`), clamps state `0` on `"left"`, stops immediately upon entering terminal state `2`, and enforces `MAX_STEPS = 5`.
2. **Independent Clamped-Position Evaluator & Expected Table (`independent_net_displacement_eval` & `EXPECTED_OUTCOME_TABLE`):** Computes `(final_state, total_reward, steps_taken, terminated)` directly over `actions[:5]` without allocating per-step trace records, cross-checked against an explicit expected-outcome table.

| Action Sequence | Final State | Total Reward | Steps Taken | Terminated |
| :--- | :---: | :---: | :---: | :---: |
| `["right", "right"]` | `2` | `1` | `2` | `True` |
| `["left", "left", "left", "left", "left"]` | `0` | `0` | `5` | `False` (step cap) |
| `["right", "left", "right", "right"]` | `2` | `1` | `4` | `True` |
| `["right", "left", "right", "left", "right", "right"]` | `1` | `0` | `5` | `False` (step cap) |

## Where Simplifications Stop
- Continuous CartPole physics (`cart position`, `cart velocity`, `pole angle`, `angular velocity`), stochastic policies, Q-tables, and neural policy optimization are intentionally omitted.

## Run & Verify
- Run example: `python3 8-Reinforcement/2-Gym/applied-labs/r37-t003/example.py`
- Run unit tests: `python3 -m unittest discover -s 8-Reinforcement/2-Gym/applied-labs/r37-t003 -p "test_*.py" -v`
