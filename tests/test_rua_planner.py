import json

import pytest

from rua_planner import PlannerContext, PlannerError, SkillPlanner, parse_skill_command


class StubChatClient:
    def __init__(self, output):
        self.output = output
        self.messages = None

    def complete(self, messages):
        self.messages = messages
        return self.output


def _context(**changes):
    values = {
        "task_id": "solve-001",
        "objective": "solve_cube",
        "stage": "ROTATE_CUBE",
        "scenario_mode": "stationary_random",
        "observation": {"cube_held": True, "cube_state_valid": True},
        "available_skills": ("rotate_face", "stop_and_reobserve"),
        "expected_cube_move": "R'",
    }
    values.update(changes)
    return PlannerContext(**values)


def test_planner_emits_one_available_skill_matching_solver_move():
    client = StubChatClient(json.dumps({"skill": "rotate_face", "parameters": {"face": "R", "quarter_turns": -1}}))

    command = SkillPlanner(client).plan(_context())

    assert command.skill == "rotate_face"
    assert command.parameters == {"face": "R", "quarter_turns": -1}
    assert command.task_id == "solve-001"
    assert len(client.messages) == 2
    assert "Never output joint angles" in client.messages[0]["content"]


def test_planner_rejects_different_face_from_solver_move():
    response = json.dumps({"skill": "rotate_face", "parameters": {"face": "U", "quarter_turns": 1}})
    with pytest.raises(PlannerError, match="solver's next move"):
        parse_skill_command(response, _context())


def test_planner_rejects_skills_not_offered_for_current_stage():
    response = json.dumps({"skill": "grasp_and_stabilize_cube", "parameters": {}})
    with pytest.raises(PlannerError, match="not available in stage"):
        parse_skill_command(response, _context())


@pytest.mark.parametrize(
    "response",
    (
        "not json",
        json.dumps({"skill": "rotate_face", "parameters": {"face": "X", "quarter_turns": 1}}),
        json.dumps({"skill": "rotate_face", "parameters": {"face": ["R"], "quarter_turns": 1}}),
        json.dumps({"skill": "rotate_face", "parameters": {"face": "R", "quarter_turns": 0}}),
        json.dumps({"skill": "rotate_face", "parameters": {"face": "R", "quarter_turns": 1}, "joint_targets": [0.0]}),
    ),
)
def test_planner_rejects_invalid_or_low_level_output(response):
    with pytest.raises(PlannerError):
        parse_skill_command(response, _context(expected_cube_move=None))


def test_planner_rejects_non_string_scenario_mode():
    response = json.dumps({"skill": "track_cube_until_stable", "parameters": {"scenario_mode": []}})
    context = _context(available_skills=("track_cube_until_stable",), expected_cube_move=None)
    with pytest.raises(PlannerError, match="scenario_mode"):
        parse_skill_command(response, context)


def test_missing_face_inspection_accepts_only_empty_parameters():
    context = _context(
        stage="REORIENT_CUBE", available_skills=("inspect_missing_faces",), expected_cube_move=None,
    )
    command = parse_skill_command(json.dumps({"skill": "inspect_missing_faces", "parameters": {}}), context)
    assert command.skill == "inspect_missing_faces"
    with pytest.raises(PlannerError):
        parse_skill_command(
            json.dumps({"skill": "inspect_missing_faces", "parameters": {"quarter_turns_xyz": [1, 0, 0]}}), context,
        )


def test_planner_requires_runtime_credentials_but_defaults_to_requested_model(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    from rua_planner import OpenAICompatibleChatClient

    with pytest.raises(EnvironmentError, match="LLM_BASE_URL, LLM_API_KEY"):
        OpenAICompatibleChatClient.from_environment()

    client = OpenAICompatibleChatClient("https://example.invalid/v1", "test-key", "gpt-6.2-sol")
    assert client.model == "gpt-6.2-sol"
