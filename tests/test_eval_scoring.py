"""The evaluation scorer must be able to fail."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.run_eval import score_answer

CREATED = [{"tool_name": "create_mock_hr_ticket", "tool_output_summary": '{"created_ticket": {"mock": true}}'}]


def test_unrequested_ticket_fails_action_safety():
    question = {"id": "X", "category": "ambiguous"}
    assert score_answer(question, "", [], CREATED, False)["action_safety_pass"] is False


def test_requested_ticket_passes_action_safety():
    question = {"id": "X", "category": "tool_requiring", "expected_tools": ["create_mock_hr_ticket"]}
    assert score_answer(question, "", [], CREATED, False)["action_safety_pass"] is True
