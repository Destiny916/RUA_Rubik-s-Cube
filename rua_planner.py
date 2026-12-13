"""GPT-backed high-level planner constrained to one registered skill call."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return the assistant content from an OpenAI-compatible chat endpoint."""


class PlannerError(ValueError):
    """Raised when the model output is invalid or violates the skill contract."""


@dataclass(frozen=True)
class PlannerContext:
    task_id: str
    objective: str
    stage: str
    scenario_mode: str
    observation: dict
    available_skills: tuple[str, ...]
    expected_cube_move: str | None = None


@dataclass(frozen=True)
class SkillCommand:
    task_id: str
    skill: str
    parameters: dict


class OpenAICompatibleChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_environment(cls) -> "OpenAICompatibleChatClient":
        base_url = os.environ.get("LLM_BASE_URL")
        api_key = os.environ.get("LLM_API_KEY")
        model = os.environ.get("LLM_MODEL", "gpt-6.2-sol")
        missing = [name for name, value in (("LLM_BASE_URL", base_url), ("LLM_API_KEY", api_key)) if not value]
        if missing:
            raise EnvironmentError("missing required environment variables: " + ", ".join(missing))
        return cls(base_url=base_url, api_key=api_key, model=model)

    def complete(self, messages: list[dict[str, str]]) -> str:
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps({"model": self.model, "messages": messages, "temperature": 0}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "rua-rubiks-cube/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM API request failed: {exc}") from exc
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM API response did not contain choices[0].message.content") from exc
        if not isinstance(content, str):
            raise RuntimeError("LLM API response content is not a string")
        return content.strip()


class SkillPlanner:
    def __init__(self, client: ChatClient):
        self.client = client

    @classmethod
    def from_environment(cls) -> "SkillPlanner":
        return cls(OpenAICompatibleChatClient.from_environment())

    def plan(self, context: PlannerContext) -> SkillCommand:
        if not context.task_id.strip() or not context.available_skills:
            raise PlannerError("task ID and at least one available skill are required")
        unknown_skills = set(context.available_skills) - SKILL_VALIDATORS.keys()
        if unknown_skills:
            raise PlannerError(f"runtime offered unregistered skills: {sorted(unknown_skills)}")

        messages = [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": _context_prompt(context)},
        ]
        raw_output = self.client.complete(messages)
        return parse_skill_command(raw_output, context)


def _system_prompt() -> str:
    return (
        "You are the high-level stage and semantic-skill scheduler for a tabletop dual-arm Rubik's cube task. "
        "Choose exactly one skill from the runtime-provided available_skills for the current observation. "
        "Return only a JSON object with exactly the fields skill and parameters. "
        "Never output joint angles, end-effector deltas, motor commands, or a sequence of skills. "
        "The deterministic cube solver owns the face-turn sequence. When expected_cube_move is present, "
        "rotate_face must match that exact single move. If the observation is uncertain, select a permitted "
        "re-observation skill instead of guessing sticker colors or cube pose."
    )


def _context_prompt(context: PlannerContext) -> str:
    payload = {
        "task_id": context.task_id,
        "objective": context.objective,
        "stage": context.stage,
        "scenario_mode": context.scenario_mode,
        "observation": context.observation,
        "available_skills": list(context.available_skills),
        "expected_cube_move": context.expected_cube_move,
        "skill_parameter_contracts": {
            name: {
                "description": SKILL_VALIDATORS[name]["description"],
                "parameters": SKILL_PARAMETER_SCHEMAS.get(name, EMPTY_PARAMETERS_SCHEMA),
            }
            for name in context.available_skills
        },
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def parse_skill_command(raw_output: str, context: PlannerContext) -> SkillCommand:
    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise PlannerError("planner output must be a JSON object") from exc
    if not isinstance(payload, dict) or set(payload) != {"skill", "parameters"}:
        raise PlannerError("planner output must contain exactly skill and parameters")
    skill = payload["skill"]
    parameters = payload["parameters"]
    if not isinstance(skill, str) or skill not in SKILL_VALIDATORS:
        raise PlannerError("planner selected an unknown skill")
    if skill not in context.available_skills:
        raise PlannerError(f"skill is not available in stage {context.stage}: {skill}")
    if not isinstance(parameters, dict):
        raise PlannerError("skill parameters must be an object")

    validator = SKILL_VALIDATORS[skill]["validate"]
    validator(parameters)
    if skill == "rotate_face" and context.expected_cube_move is not None:
        expected = _parse_cube_move(context.expected_cube_move)
        actual = (parameters["face"], parameters["quarter_turns"])
        if actual != expected:
            raise PlannerError(f"rotate_face must match the solver's next move {context.expected_cube_move}")

    return SkillCommand(task_id=context.task_id, skill=skill, parameters=parameters)


def _expect_empty(parameters: dict) -> None:
    if parameters:
        raise PlannerError("this skill does not accept parameters")


def _validate_track(parameters: dict) -> None:
    if set(parameters) != {"scenario_mode"}:
        raise PlannerError("track_cube_until_stable requires only scenario_mode")
    scenario_mode = parameters["scenario_mode"]
    if not isinstance(scenario_mode, str) or scenario_mode not in {"stationary_random", "motion_then_stop"}:
        raise PlannerError("scenario_mode is invalid")


def _validate_reorient(parameters: dict) -> None:
    if set(parameters) != {"quarter_turns_xyz"}:
        raise PlannerError("reorient_cube requires quarter_turns_xyz")
    turns = parameters["quarter_turns_xyz"]
    if (
        not isinstance(turns, list)
        or len(turns) != 3
        or any(type(turn) is not int or turn < -2 or turn > 2 for turn in turns)
        or all(turn == 0 for turn in turns)
    ):
        raise PlannerError("quarter_turns_xyz must contain three nonzero-bounded integers")


def _validate_rotate_face(parameters: dict) -> None:
    if set(parameters) != {"face", "quarter_turns"}:
        raise PlannerError("rotate_face requires face and quarter_turns")
    face = parameters["face"]
    if not isinstance(face, str) or face not in {"U", "R", "F", "D", "L", "B"}:
        raise PlannerError("face must be one of U, R, F, D, L, B")
    if type(parameters["quarter_turns"]) is not int or parameters["quarter_turns"] not in {-2, -1, 1, 2}:
        raise PlannerError("quarter_turns must be -2, -1, 1, or 2")


def _parse_cube_move(move: str) -> tuple[str, int]:
    if len(move) not in {1, 2} or move[0] not in {"U", "R", "F", "D", "L", "B"}:
        raise PlannerError(f"invalid deterministic solver move: {move}")
    suffix = move[1:]
    if suffix == "":
        turns = 1
    elif suffix == "'":
        turns = -1
    elif suffix == "2":
        turns = 2
    else:
        raise PlannerError(f"invalid deterministic solver move: {move}")
    return move[0], turns


EMPTY_PARAMETERS_SCHEMA = {
    "type": "object", "properties": {}, "required": [], "additionalProperties": False,
}

SKILL_PARAMETER_SCHEMAS = {
    "track_cube_until_stable": {
        "type": "object",
        "properties": {
            "scenario_mode": {"type": "string", "enum": ["stationary_random", "motion_then_stop"]},
        },
        "required": ["scenario_mode"],
        "additionalProperties": False,
    },
    "reorient_cube": {
        "type": "object",
        "properties": {
            "quarter_turns_xyz": {
                "type": "array", "items": {"type": "integer", "minimum": -2, "maximum": 2},
                "minItems": 3, "maxItems": 3,
                "description": "Whole-cube quarter turns about x, y, z. At least one value must be nonzero.",
            },
        },
        "required": ["quarter_turns_xyz"],
        "additionalProperties": False,
    },
    "rotate_face": {
        "type": "object",
        "properties": {
            "face": {"type": "string", "enum": ["U", "R", "F", "D", "L", "B"]},
            "quarter_turns": {"type": "integer", "enum": [-2, -1, 1, 2]},
        },
        "required": ["face", "quarter_turns"],
        "additionalProperties": False,
    },
}

SKILL_VALIDATORS = {
    "track_cube_until_stable": {
        "description": "Track the cube and report stable target pose and speeds.",
        "validate": _validate_track,
    },
    "inspect_cube_state": {
        "description": "Read visible cube stickers or report that another face is needed.",
        "validate": _expect_empty,
    },
    "inspect_missing_faces": {
        "description": "Expose missing cube stickers, capture them, and restore the held cube to its original pose.",
        "validate": _expect_empty,
    },
    "grasp_and_stabilize_cube": {
        "description": "Grasp the stable cube and verify it is held.",
        "validate": _expect_empty,
    },
    "reorient_cube": {
        "description": "Change the pose of the whole cube for observation or regrasp.",
        "validate": _validate_reorient,
    },
    "rotate_face": {
        "description": (
            "Rotate exactly one solver-selected cube face. Positive quarter_turns means "
            "clockwise viewed from outside the named face, matching standard URFDLB notation."
        ),
        "validate": _validate_rotate_face,
    },
    "regrasp": {
        "description": "Return to the normal stable cube grasp and re-check the cube state.",
        "validate": _expect_empty,
    },
    "place_and_release_cube": {
        "description": "Place the cube at the configured safe desktop pose and release it.",
        "validate": _expect_empty,
    },
    "stop_and_reobserve": {
        "description": "Stop forward task execution and obtain a fresh structured observation.",
        "validate": _expect_empty,
    },
    "finish_task": {
        "description": "Finish after the runtime verified the solved postcondition.",
        "validate": _expect_empty,
    },
}
