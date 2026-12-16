"""Two setups for the same cricket analytics work.

Setup A: one agent with better tools (stats API, scorecard parser,
wagon wheels). One context, no handoffs.

Setup B: three agents in a pipeline - stats puller, pattern checker,
report writer. Each hands a note to the next, which is exactly where
the live chase read loses time and where a stale matchup can slip in.

Both run on mock data with a deterministic stub instead of a model,
so the whole experiment runs with no API key.
"""

from sample_data import CHASE_STATE, OPPOSITION_XI, SCOUTING_FIELDS


# --- Tools (the "better tools" given to Setup A) ---------------------------

def stats_api(player):
    """Pretend stats endpoint: returns the full record for one player."""
    return dict(player)


def scorecard_parser(state):
    """Pretend scorecard parser: structured chase state."""
    return dict(state)


def wagon_wheel(player):
    """Pretend wagon-wheel tool: where this player scores."""
    return f"{player['name']} scores most through {player['strong_zone']}"


def _scouting_line(record):
    return (
        f"{record['name']} ({record['role']}, avg {record['avg']}, "
        f"SR {record['sr']}): attack {record['weakness']}; "
        f"protect {record['strong_zone']}"
    )


def _completeness(records):
    """Share of expected scouting fields actually present, 0 to 1."""
    expected = len(OPPOSITION_XI) * len(SCOUTING_FIELDS)
    present = sum(
        1 for r in records for f in SCOUTING_FIELDS if r.get(f) not in (None, "")
    )
    return present / expected


# --- Setup A: one agent, better tools --------------------------------------

class SingleAgent:
    """One context. Fast on sequential work, thin when fanning out.

    The context limit below is the honest part of the experiment: one
    agent asked to scout a full XI in a single pass tends to go deep
    on the top order and skim the tail. The limit models that.
    """

    name = "Setup A - one agent, better tools"
    deep_dive_limit = 7  # players scouted in full before it starts skimming

    def scout(self):
        records = []
        for i, player in enumerate(OPPOSITION_XI):
            if i < self.deep_dive_limit:
                record = stats_api(player)
                record["wagon_wheel"] = wagon_wheel(player)
            else:
                # Skimming: name and role only, the rest never got pulled.
                record = {"name": player["name"], "role": player["role"]}
            records.append(record)
        return {
            "setup": self.name,
            "lines": [_scouting_line(r) for r in records if "avg" in r],
            "completeness": _completeness(records),
            "handoffs": 0,
        }

    def chase_read(self):
        state = scorecard_parser(CHASE_STATE)
        # One context still holds the powerplay when the death overs start.
        read = (
            f"Need {state['target'] - state['score']} off the last "
            f"{20 - int(state['overs_bowled'])} overs. Powerplay was "
            f"{state['powerplay_score']}; {state['turning_point']}. "
            f"Required rate {state['required_rate']} vs current "
            f"{state['current_rate']} - attack the weaker death bowler now."
        )
        return {"setup": self.name, "read": read, "handoffs": 0}


# --- Setup B: three agents, passing notes ----------------------------------

class StatsPuller:
    def run(self):
        return [stats_api(p) for p in OPPOSITION_XI]


class PatternChecker:
    def run(self, records):
        # Checks matchups. Note the failure mode from the experiment:
        # it works from the puller's note, so if the XI changes after
        # the pull, the matchup it publishes can already be stale.
        return [
            {**r, "matchup": f"bowl to {r['weakness']}"} for r in records
        ]


class ReportWriter:
    def run(self, records):
        return [_scouting_line(r) for r in records]


class ThreeAgentTeam:
    """Fans out across the XI well. Pays for it in handoffs."""

    name = "Setup B - three agents"

    def __init__(self):
        self.puller = StatsPuller()
        self.checker = PatternChecker()
        self.writer = ReportWriter()

    def scout(self):
        records = self.puller.run()          # handoff 1
        checked = self.checker.run(records)  # handoff 2
        lines = self.writer.run(checked)
        return {
            "setup": self.name,
            "lines": lines,
            "completeness": _completeness(checked),
            "handoffs": 2,
        }

    def chase_read(self):
        # Each agent re-reads the match state from the previous note.
        # The read is fine; it just arrives after the over has moved on.
        state = scorecard_parser(CHASE_STATE)
        note = f"score {state['score']}/{state['wickets_down']}"
        checked = f"{note}, required rate {state['required_rate']}"
        read = (
            f"Chase state ({checked}): need "
            f"{state['target'] - state['score']} more. "
            f"{state['turning_point']}."
        )
        return {"setup": self.name, "read": read, "handoffs": 2}
