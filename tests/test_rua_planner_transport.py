import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rua_planner import OpenAICompatibleChatClient, PlannerContext, SkillPlanner


@pytest.mark.parametrize(
    ("skill", "required"),
    [
        ("track_cube_until_stable", ["scenario_mode"]),
        ("reorient_cube", ["quarter_turns_xyz"]),
        ("rotate_face", ["face", "quarter_turns"]),
        ("inspect_missing_faces", []),
    ],
)
def test_model_receives_parameter_schema_for_the_offered_skill(skill, required):
    class ContractClient:
        def complete(self, messages):
            context = json.loads(messages[-1]["content"])
            contracts = context["skill_parameter_contracts"]
            assert set(contracts) == {skill}
            schema = contracts[skill]["parameters"]
            assert schema["type"] == "object"
            assert schema["required"] == required
            assert schema["additionalProperties"] is False
            parameters = {
                "track_cube_until_stable": {"scenario_mode": context["scenario_mode"]},
                "reorient_cube": {"quarter_turns_xyz": [1, 0, 0]},
                "rotate_face": {"face": "U", "quarter_turns": 1},
                "inspect_missing_faces": {},
            }[skill]
            return json.dumps({"skill": skill, "parameters": parameters})

    context = PlannerContext(
        task_id="live-contract", objective="solve_cube", stage="test-stage",
        scenario_mode="stationary_random", observation={}, available_skills=(skill,),
    )
    command = SkillPlanner(ContractClient()).plan(context)
    assert command.skill == skill


def test_chat_transport_identifies_application_and_delivers_requested_model():
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["user_agent"] = self.headers.get("User-Agent")
            received["payload"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if received["user_agent"] != "rua-rubiks-cube/0.1":
                self.send_error(403)
                return
            response = json.dumps({"choices": [{"message": {"content": '{"skill":"inspect_cube_state","parameters":{}}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatibleChatClient(f"http://127.0.0.1:{server.server_port}/v1", "test-key", "gpt-6.2-sol")
        output = client.complete([{"role": "user", "content": "inspect"}])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert json.loads(output)["skill"] == "inspect_cube_state"
    assert received["path"] == "/v1/chat/completions"
    assert received["payload"]["model"] == "gpt-6.2-sol"
