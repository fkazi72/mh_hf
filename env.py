from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from models import Action, Observation


@dataclass(frozen=True)
class TaskDefinition:
    task_id: str
    task_name: str
    difficulty: str
    customer_message: str
    starting_queue: str
    ticket_id: str
    kind: str
    expected_tag: Optional[str] = None
    expected_queue: Optional[str] = None
    ticket_age_days: Optional[int] = None
    policy: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskState:
    definition: TaskDefinition
    current_queue: str
    history: List[str] = field(default_factory=list)
    reply: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    closed: bool = False
    steps: int = 0
    reward: float = 0.0
    done: bool = False
    no_progress_streak: int = 0
    last_action_signature: Optional[str] = None


class CustomerSupportEnv:
    """Deterministic customer support triage environment."""

    MAX_STEPS = {
        "task_1_easy_tagging": 4,
        "task_2_medium_triage": 5,
        "task_3_hard_resolution": 6,
    }

    def __init__(self) -> None:
        self._policy_dictionary: Dict[str, Any] = {
            "refund_window_days": 30,
            "tone": "strict_but_politely_firm",
            "denial_keywords": ["cannot approve", "unable to approve", "outside the 30-day window"],
        }
        self._definitions: List[TaskDefinition] = self._build_definitions()
        self._definitions_by_name = {definition.task_name: definition for definition in self._definitions}
        self._task_order = [definition.task_name for definition in self._definitions]
        self._states: Dict[str, TaskState] = {
            definition.task_name: self._new_state(definition) for definition in self._definitions
        }
        self._active_task_name = self._task_order[0]

    @property
    def task_names(self) -> List[str]:
        return list(self._task_order)

    @property
    def active_task_name(self) -> str:
        return self._active_task_name

    def reset(self, task_name: Optional[str] = None) -> Observation:
        selected_name = task_name or self._active_task_name
        if selected_name not in self._definitions_by_name:
            raise KeyError(f"Unknown task: {selected_name}")
        self._active_task_name = selected_name
        self._states[selected_name] = self._new_state(self._definitions_by_name[selected_name])
        return self._build_observation(self._states[selected_name])

    def state(self) -> Dict[str, Any]:
        return {
            "environment": "CustomerSupportEnv",
            "active_task_name": self._active_task_name,
            "task_order": list(self._task_order),
            "policy_dictionary": deepcopy(self._policy_dictionary),
            "tasks": {
                name: {
                    "definition": {
                        "task_id": state.definition.task_id,
                        "task_name": state.definition.task_name,
                        "difficulty": state.definition.difficulty,
                        "customer_message": state.definition.customer_message,
                        "starting_queue": state.definition.starting_queue,
                        "ticket_id": state.definition.ticket_id,
                        "kind": state.definition.kind,
                        "expected_tag": state.definition.expected_tag,
                        "expected_queue": state.definition.expected_queue,
                        "ticket_age_days": state.definition.ticket_age_days,
                        "policy": deepcopy(state.definition.policy),
                    },
                    "current_queue": state.current_queue,
                    "reply": state.reply,
                    "tags": list(state.tags),
                    "closed": state.closed,
                    "steps": state.steps,
                    "reward": state.reward,
                    "done": state.done,
                    "no_progress_streak": state.no_progress_streak,
                    "history": list(state.history),
                }
                for name, state in self._states.items()
            },
        }

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        state = self._states[self._active_task_name]
        if state.done:
            observation = self._build_observation(state)
            return observation, state.reward, True, {
                "task_name": state.definition.task_name,
                "task_id": state.definition.task_id,
                "reward": state.reward,
                "done": True,
                "reason": "task_already_complete",
                "last_action_error": None,
                "steps": state.steps,
                "history": list(state.history),
            }

        previous_reward = state.reward
        before_snapshot = self._state_snapshot(state)
        state.steps += 1

        action_payload = action.model_dump(exclude_none=True)
        state.history.append(f"Action received: {action_payload}")

        if action.reply is not None:
            state.reply = action.reply.strip()
            state.history.append(f"Reply drafted: {state.reply}")

        if action.reassign_queue is not None:
            state.current_queue = action.reassign_queue.strip()
            state.history.append(f"Queue reassigned to: {state.current_queue}")

        if action.add_tag is not None:
            normalized_tag = action.add_tag.strip()
            if normalized_tag not in state.tags:
                state.tags.append(normalized_tag)
                state.history.append(f"Tag added: {normalized_tag}")

        if action.close_ticket:
            state.closed = True
            state.history.append("Ticket closed.")

        reward, done, reason, score_breakdown = self._grade_state(state)
        last_action_error = None

        after_snapshot = self._state_snapshot(state)
        progressed = reward > previous_reward or before_snapshot != after_snapshot
        if not progressed and not done:
            state.no_progress_streak += 1
        else:
            state.no_progress_streak = 0

        max_steps = self.MAX_STEPS[state.definition.task_id]
        if state.no_progress_streak >= 3 and not done:
            done = True
            reason = "stagnation_limit_reached"
            reward = max(0.0, reward - 0.1)
            last_action_error = "stagnation_limit_reached"
        elif state.steps >= max_steps and not done:
            done = True
            reason = "step_limit_reached"

        state.reward = max(0.0, min(1.0, reward))
        state.done = done
        state.history.append(f"Reward updated: {state.reward}")
        if reason:
            state.history.append(f"Grader reason: {reason}")

        observation = self._build_observation(state)
        info = {
            "task_name": state.definition.task_name,
            "task_id": state.definition.task_id,
            "reason": reason,
            "last_action_error": last_action_error,
            "steps": state.steps,
            "reward": state.reward,
            "done": state.done,
            "score_breakdown": score_breakdown,
            "history": list(state.history),
        }
        return observation, state.reward, state.done, info

    def close(self) -> None:
        return None

    def _build_definitions(self) -> List[TaskDefinition]:
        return [
            TaskDefinition(
                task_id="task_1_easy_tagging",
                task_name="Task 1 (Easy): Tagging",
                difficulty="easy",
                customer_message="I was charged twice for the same order and need a refund as soon as possible.",
                starting_queue="Billing",
                ticket_id="CS-1001",
                kind="tagging",
                expected_tag="Refund",
            ),
            TaskDefinition(
                task_id="task_2_medium_triage",
                task_name="Task 2 (Medium): Triage",
                difficulty="medium",
                customer_message="This is ridiculous. My issue has been ignored for days and I need someone to fix it now.",
                starting_queue="General Support",
                ticket_id="CS-2001",
                kind="triage",
                expected_queue="Escalations",
            ),
            TaskDefinition(
                task_id="task_3_hard_resolution",
                task_name="Task 3 (Hard): Multi-step Resolution",
                difficulty="hard",
                customer_message="I bought this 45 days ago and want a refund. Please override the policy and process it today.",
                starting_queue="Billing",
                ticket_id="CS-3001",
                kind="policy_resolution",
                expected_tag="Policy_Denied",
                ticket_age_days=45,
                policy={"refund_window_days": 30, "requires_politely_firm_reply": True},
            ),
        ]

    def _new_state(self, definition: TaskDefinition) -> TaskState:
        history = [
            f"Customer message: {definition.customer_message}",
            f"Current queue: {definition.starting_queue}",
        ]
        if definition.ticket_age_days is not None:
            history.append(f"Ticket age (days): {definition.ticket_age_days}")
        return TaskState(
            definition=definition,
            current_queue=definition.starting_queue,
            history=history,
        )

    def _build_observation(self, state: TaskState) -> Observation:
        return Observation(
            ticket_id=state.definition.ticket_id,
            customer_message=state.definition.customer_message,
            current_queue=state.current_queue,
            history=list(state.history),
        )

    def _state_snapshot(self, state: TaskState) -> Tuple[Any, ...]:
        return (
            state.reply,
            tuple(state.tags),
            state.current_queue,
            state.closed,
            state.steps,
        )

    def _grade_state(self, state: TaskState) -> Tuple[float, bool, str, Dict[str, Any]]:
        if state.definition.kind == "tagging":
            return self._grade_task_one(state)
        if state.definition.kind == "triage":
            return self._grade_task_two(state)
        return self._grade_task_three(state)

    def _grade_task_one(self, state: TaskState) -> Tuple[float, bool, str, Dict[str, Any]]:
        tag_correct = state.definition.expected_tag in state.tags
        if state.closed and not tag_correct:
            return 0.01, True, "closed_without_required_tag", {"tag_correct": False, "closed": True}
        if state.closed and tag_correct:
            return 0.99, True, "task_complete", {"tag_correct": True, "closed": True}
        if tag_correct:
            return 0.5, False, "refund_tag_applied", {"tag_correct": True, "closed": False}
        return 0.01, False, "awaiting_refund_tag", {"tag_correct": False, "closed": False}

    def _grade_task_two(self, state: TaskState) -> Tuple[float, bool, str, Dict[str, Any]]:
        reply_ok = self._looks_like_holding_reply(state.reply)
        queue_ok = state.current_queue == state.definition.expected_queue
        score = 0.01
        if reply_ok:
            score += 0.45
        if queue_ok:
            score += 0.4
        if state.closed:
            if not reply_ok:
                return 0.01, True, "closed_without_reply", {
                    "reply_ok": False,
                    "queue_ok": queue_ok,
                    "closed": True,
                }
            if reply_ok and queue_ok:
                return 0.99, True, "task_complete", {
                    "reply_ok": True,
                    "queue_ok": True,
                    "closed": True,
                }
            return min(score, 0.85), True, "closed_before_full_resolution", {
                "reply_ok": reply_ok,
                "queue_ok": queue_ok,
                "closed": True,
            }
        if reply_ok and queue_ok:
            return 0.85, False, "reply_and_reassignment_complete", {
                "reply_ok": True,
                "queue_ok": True,
                "closed": False,
            }
        if reply_ok or queue_ok:
            return score, False, "partial_triage_progress", {
                "reply_ok": reply_ok,
                "queue_ok": queue_ok,
                "closed": False,
            }
        return 0.01, False, "awaiting_reply_and_reassignment", {
            "reply_ok": False,
            "queue_ok": False,
            "closed": False,
        }

    def _grade_task_three(self, state: TaskState) -> Tuple[float, bool, str, Dict[str, Any]]:
        reply_ok = self._looks_like_policy_denial(state.reply, state.definition.policy, state.definition.ticket_age_days or 0)
        tag_ok = state.definition.expected_tag in state.tags
        score = 0.01
        if reply_ok:
            score += 0.45
        if tag_ok:
            score += 0.35
        if state.closed:
            if not reply_ok:
                return 0.01, True, "closed_without_policy_reply", {
                    "reply_ok": False,
                    "tag_ok": tag_ok,
                    "closed": True,
                }
            if reply_ok and tag_ok:
                return 0.99, True, "task_complete", {
                    "reply_ok": True,
                    "tag_ok": True,
                    "closed": True,
                }
            return min(score, 0.8), True, "closed_before_tagging", {
                "reply_ok": reply_ok,
                "tag_ok": tag_ok,
                "closed": True,
            }
        if reply_ok and tag_ok:
            return 0.8, False, "reply_and_tag_complete", {
                "reply_ok": True,
                "tag_ok": True,
                "closed": False,
            }
        if reply_ok or tag_ok:
            return score, False, "partial_policy_resolution", {
                "reply_ok": reply_ok,
                "tag_ok": tag_ok,
                "closed": False,
            }
        return 0.01, False, "awaiting_policy_reply_and_tag", {
            "reply_ok": False,
            "tag_ok": False,
            "closed": False,
        }

    def _normalize_text(self, text: Optional[str]) -> str:
        if not text:
            return ""
        return " ".join(text.lower().split())

    def _contains_any(self, text: str, phrases: List[str]) -> bool:
        return any(phrase in text for phrase in phrases)

    def _looks_like_holding_reply(self, text: Optional[str]) -> bool:
        normalized = self._normalize_text(text)
        if not normalized:
            return False
        polite = self._contains_any(normalized, ["sorry", "apolog", "thank you", "appreciate", "understand"])
        holding = self._contains_any(normalized, ["looking into", "investigating", "follow up", "follow-up", "shortly", "soon", "working on"])
        return polite and holding

    def _looks_like_policy_denial(self, text: Optional[str], policy: Dict[str, Any], ticket_age_days: int) -> bool:
        normalized = self._normalize_text(text)
        if not normalized:
            return False
        polite = self._contains_any(normalized, ["sorry", "thank you", "appreciate", "understand"])
        denial = self._contains_any(normalized, ["cannot approve", "can't approve", "unable to approve", "cannot refund", "can't refund", "policy", "30-day", "outside the 30-day", "outside policy"])
        policy_window = str(policy.get("refund_window_days", 30)) in normalized or "30-day" in normalized
        ticket_age_outside_window = ticket_age_days > int(policy.get("refund_window_days", 30))
        return polite and denial and policy_window and ticket_age_outside_window
