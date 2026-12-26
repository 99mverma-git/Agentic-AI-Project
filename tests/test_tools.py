"""Tools and database: correct data, and customers are isolated."""

import json
from datetime import datetime

import pytest

from app import database as db
from app import tools as tools_module
from app.tools import make_billing_tools, make_network_tools


def tools_by_name(tools):
    return {t.name: t for t in tools}


def test_bill_total_includes_gst():
    bill = db.get_bills("C1001", limit=1)[0]
    assert bill["month"] == "2026-11"
    # (599 + 250 extra data + 49 VAS) * 1.18
    assert bill["total"] == round(898 * 1.18, 2)


def test_billing_tools_are_bound_to_one_customer():
    t = tools_by_name(make_billing_tools("C1002"))
    bill = json.loads(t["get_current_bill"].invoke({}))
    assert bill["customer_id"] == "C1002"
    assert bill["roaming"] == 1200.0


def test_customer_id_is_not_a_tool_argument():
    # The LLM cannot choose whose data to read: no tool accepts customer_id.
    for tool in make_billing_tools("C1001") + make_network_tools("C1001"):
        assert "customer_id" not in tool.args


def test_bill_history_clamps_bad_input():
    t = tools_by_name(make_billing_tools("C1001"))
    history = json.loads(t["get_bill_history"].invoke({"months": 500}))
    assert len(history) == 2          # clamped to 12, only 2 bills exist


def test_outage_found_for_customer_city():
    t = tools_by_name(make_network_tools("C1001"))   # C1001 lives in Noida
    result = json.loads(t["check_my_area_outages"].invoke({}))
    assert result["city"] == "Noida"
    assert result["active_outages"][0]["area"] == "Sector 62"


def test_resolved_outages_are_not_reported():
    t = tools_by_name(make_network_tools("C1003"))   # Delhi outage is RESOLVED
    result = json.loads(t["check_my_area_outages"].invoke({}))
    assert result["active_outages"] == []


def test_sql_injection_text_is_just_data():
    assert db.get_outages("Noida' OR '1'='1") == []


@pytest.mark.parametrize("now, advice", [
    ("2026-12-14 12:00", "No ticket is needed"),            # before the 14:00 ETA
    ("2026-12-14 17:00", "has just passed"),
    ("2026-12-14 20:01", 'they can say "raise a complaint"'),   # more than 6 hours late
])
def test_outage_advice_follows_the_policy(monkeypatch, now, advice):
    fixed = datetime.strptime(now, "%Y-%m-%d %H:%M").replace(tzinfo=tools_module.IST)
    monkeypatch.setattr(tools_module, "now_ist", lambda: fixed)
    t = tools_by_name(make_network_tools("C1001"))
    for result in (t["check_my_area_outages"].invoke({}), t["check_city_outages"].invoke({"city": "Noida"})):
        assert advice in json.loads(result)["active_outages"][0]["ticket_advice"]


def test_bill_with_extra_data_carries_the_usage():
    # Regression test: the agent told the customer to check their own data usage.
    t = tools_by_name(make_billing_tools("C1001"))
    usage = {"used_gb": 55.0, "plan_limit_gb": 45.0, "over_limit_gb": 10.0}
    assert json.loads(t["get_current_bill"].invoke({}))["data_usage"] == usage
    november, october = json.loads(t["get_bill_history"].invoke({"months": 2}))
    assert november["data_usage"] == usage
    assert "data_usage" not in october                       # no extra data that month
