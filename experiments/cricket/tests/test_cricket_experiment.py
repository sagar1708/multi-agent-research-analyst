import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_experiment import simulate
from setups import SingleAgent, ThreeAgentTeam


def test_team_scouts_more_completely_than_single():
    assert ThreeAgentTeam().scout()["completeness"] > SingleAgent().scout()["completeness"]


def test_single_agent_has_no_handoffs():
    assert SingleAgent().scout()["handoffs"] == 0
    assert SingleAgent().chase_read()["handoffs"] == 0
    assert ThreeAgentTeam().chase_read()["handoffs"] == 2


def test_chase_read_mentions_target_gap():
    assert "44" in SingleAgent().chase_read()["read"]  # 186 - 142


def test_scorecard_matches_draft():
    s = simulate()["scorecard"]
    assert s["scouting_completeness_pct"] == {"A": 62.5, "B": 87.5}
    assert s["chase_read_minutes"] == {"A": 5.6, "B": 9.4}
    assert s["cost_per_match_report_x"] == {"A": 1.0, "B": 2.2}


def test_simulation_is_reproducible():
    assert simulate() == simulate()
