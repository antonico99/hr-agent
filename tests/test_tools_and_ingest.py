"""
Unit tests: chunking correctness and MCP tool dispatch logic against mock data.
No network / LLM calls, no GROQ_API_KEY required. These run on every push/PR.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.ingest import chunk_document, POLICY_DIR
from mcp_server import server
from mcp_server.server import _dispatch, _find_employee


def test_chunking_produces_chunks_for_all_docs():
    doc_paths = sorted(POLICY_DIR.glob("*.md"))
    assert len(doc_paths) >= 5, "Corpus should have at least 5 policy documents per project requirements"
    total_chunks = 0
    for path in doc_paths:
        chunks = chunk_document(path)
        assert len(chunks) > 0, f"{path.name} produced no chunks"
        for c in chunks:
            assert c.doc_id, "chunk missing doc_id"
            assert c.section_heading, "chunk missing section_heading"
            assert c.text.strip(), "chunk has empty text"
        total_chunks += len(chunks)
    assert total_chunks >= 20


def test_doc_id_extraction():
    path = POLICY_DIR / "01_pto_and_holidays.md"
    chunks = chunk_document(path)
    assert all(c.doc_id == "POL-001" for c in chunks)


def test_lookup_employee_profile_known():
    result = _dispatch("lookup_employee_profile", {"employee_id": "E1001"})
    assert result["name"] == "Lena Fischer"
    assert result["employment_type"] == "full_time_permanent"


def test_lookup_employee_profile_unknown():
    result = _dispatch("lookup_employee_profile", {"employee_id": "E9999"})
    assert "error" in result


def test_check_pto_balance():
    result = _dispatch("check_pto_balance", {"employee_id": "E1001"})
    assert result["available_balance"] == 11.25


def test_benefits_entitlement_follows_policy_table():
    def entitlement(employee_id):
        return _dispatch("lookup_employee_profile", {"employee_id": employee_id})["benefits_entitlement"]
    assert entitlement("E1001")["wellness_stipend_annual_chf"] == 600
    assert entitlement("E1004")["wellness_stipend_annual_chf"] == 360   # 60% part-time; the model once said 300
    fixed_term = entitlement("E1005")
    assert fixed_term["health_supplement_eligible"] and fixed_term["pension_topup_eligible"]
    assert not fixed_term["wellness_stipend_eligible"]
    part_time_40 = entitlement("E1006")
    assert part_time_40["health_supplement_eligible"] and not part_time_40["pension_topup_eligible"]


def test_profile_says_when_a_role_is_on_site_only():
    assert "On-site role" in _dispatch("lookup_employee_profile", {"employee_id": "E1003"})["remote_work_note"]
    assert "Remote-eligible" in _dispatch("lookup_employee_profile", {"employee_id": "E1001"})["remote_work_note"]


def test_lookup_benefits_status_not_yet_enrolled():
    # E1006 is eligible for the health supplement (40% FTE) but has not enrolled
    result = _dispatch("lookup_benefits_status", {"employee_id": "E1006"})
    assert result["health_supplement_enrolled"] is False
    assert result["pension_topup_enrolled"] is False


def test_create_mock_hr_ticket_refuses_without_confirmation():
    result = _dispatch("create_mock_hr_ticket", {
        "employee_id": "E1001", "ticket_type": "pto_request", "summary": "test", "user_confirmed": False,
    })
    assert "error" in result
    assert "Refused" in result["error"]


def test_create_mock_hr_ticket_succeeds_with_confirmation():
    result = _dispatch("create_mock_hr_ticket", {
        "employee_id": "E1001", "ticket_type": "pto_request", "summary": "test", "user_confirmed": True,
    })
    assert "created_ticket" in result
    assert result["created_ticket"]["mock"] is True


def test_check_policy_compliance_workation_within_limit():
    result = _dispatch("check_policy_compliance", {"topic": "workation_duration", "value": "15"})
    assert result["verdict"] == "compliant"


def test_check_policy_compliance_workation_exceeds_limit():
    result = _dispatch("check_policy_compliance", {"topic": "workation_duration", "value": "25"})
    assert result["verdict"] == "non_compliant"


def test_check_policy_compliance_expense_thresholds():
    assert _dispatch("check_policy_compliance", {"topic": "expense_threshold", "value": "150"})["verdict"] == "auto_approved"
    assert _dispatch("check_policy_compliance", {"topic": "expense_threshold", "value": "500"})["verdict"] == "manager_and_finance_review"
    assert _dispatch("check_policy_compliance", {"topic": "expense_threshold", "value": "1500"})["verdict"] == "director_approval_required"


def test_tool_output_states_what_the_answers_got_wrong(monkeypatch):
    monkeypatch.setattr(server, "rag_get_section", lambda *a: {"doc_id": "POL-003", "text": "18 weeks"})
    assert "Swiss company" in _dispatch("get_policy_section", {"doc_id": "POL-003", "section_heading": "5. Parental Leave"})["scope"]
    assert "Sec. 2) do not apply" in _dispatch("lookup_employee_profile", {"employee_id": "E1003"})["remote_work_note"]
    assert "lookup_benefits_status" in _dispatch("lookup_employee_profile", {"employee_id": "E1004"})["benefits_entitlement"]["note"]
