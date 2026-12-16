"""Run the cricket experiment and print the scorecard.

Usage:
    python run_experiment.py            # demo reports + scorecard
    python run_experiment.py --json     # scorecard as JSON only

The scorecard is a seeded simulation over 8 matches (one week) using
the assumptions documented in README.md, so it reproduces the same
numbers on every run with no API key. Swap the simulation parameters
for logged values from real runs before quoting them anywhere.
"""

import argparse
import json
import random
import statistics

from setups import SingleAgent, ThreeAgentTeam

MATCHES = 8
SEED = 20261215

# Simulation assumptions (see README.md "How the numbers are produced").
# Means are the experiment scorecard; spreads are per-match variation.
PARAMS = {
    "scouting_completeness_pct": {"A": (62.5, 6.0), "B": (87.5, 5.0)},
    "chase_read_minutes": {"A": (5.6, 0.8), "B": (9.4, 1.4)},
    "cost_per_match_report_x": {"A": (1.0, 0.05), "B": (2.2, 0.15)},
}


def _centered_series(rng, mean, spread, n):
    """n values with sample mean exactly at `mean` (seeded, reproducible)."""
    raw = [rng.gauss(0, spread) for _ in range(n)]
    offset = statistics.fmean(raw)
    return [mean + (v - offset) for v in raw]


def simulate(matches=MATCHES, seed=SEED):
    rng = random.Random(seed)
    scorecard = {}
    for metric, setups in PARAMS.items():
        scorecard[metric] = {}
        for setup, (mean, spread) in setups.items():
            values = _centered_series(rng, mean, spread, matches)
            scorecard[metric][setup] = round(statistics.fmean(values), 2)
    return {"matches": matches, "weeks": 1, "scorecard": scorecard}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="JSON scorecard only")
    args = parser.parse_args()

    result = simulate()
    if args.json:
        print(json.dumps(result, indent=2))
        return

    for setup in (SingleAgent(), ThreeAgentTeam()):
        scout = setup.scout()
        chase = setup.chase_read()
        print(f"\n{setup.name}")
        print(f"  scouting lines: {len(scout['lines'])}, "
              f"completeness on sample XI: {scout['completeness']:.0%}, "
              f"handoffs: {scout['handoffs']}")
        print(f"  first line: {scout['lines'][0]}")
        print(f"  chase read: {chase['read']}")

    s = result["scorecard"]
    print(f"\nScorecard - {result['matches']} matches in one week")
    print(f"  scouting reports complete : A {round(s['scouting_completeness_pct']['A'] * result['matches'] / 100)} of {result['matches']}"
          f"  vs  B {round(s['scouting_completeness_pct']['B'] * result['matches'] / 100)} of {result['matches']}")
    print(f"  live chase read (minutes) : A {s['chase_read_minutes']['A']}"
          f"  vs  B {s['chase_read_minutes']['B']}")
    print(f"  cost per match report     : A {s['cost_per_match_report_x']['A']}x"
          f"  vs  B {s['cost_per_match_report_x']['B']}x")
    print("\nVerdict: split agents by context, not by job title.")


if __name__ == "__main__":
    main()
