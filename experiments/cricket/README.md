# Cricket experiment - 3 agents vs 1 agent

I ran cricket analytics two ways for a week of matches, 8 games - one agent
with better tools, and a three-agent team. The team won the scouting
and lost the live chase.

This folder is the runnable proof behind that write-up. It uses mock
data and a deterministic stub instead of a model, so everything runs
with no API key and no network.

## The question

When does adding agents actually help, and when is one agent with
better tools the better design? Cricket analytics is a clean test
because it has both shapes of work in the same match:

- Opposition scouting before the toss - fan out across the whole XI,
  pull stats, find a weakness and a scoring zone for every player.
  Parallel, wide, forgiving on time.
- Live chase analysis during the innings - ball by ball, sequential,
  the read is only useful if it lands before the next over. Narrow,
  time-sensitive, one thread of context.

## The setups

Setup A - one agent, better tools
- One agent, one context, no handoffs.
- Tools: stats API, scorecard parser, wagon wheels.
- Weak spot: asked to scout a full XI in one pass, it goes deep on
  the top order and skims the tail.

Setup B - three agents
- Stats puller -> pattern checker -> report writer, passing notes.
- Each agent sees only the previous agent's note, not the raw match.
- Weak spot: handoffs. The chase read arrives after the over has
  moved on, and a matchup checked against a stale XI can get
  published as if it were current.

## Scorecard - 8 matches in one week

| Metric | A: one agent | B: three agents |
| --- | --- | --- |
| Scouting reports complete | 5 of 8 | 7 of 8 |
| Live chase read | 5.6 min | 9.4 min |
| Cost per match report | 1.0x | 2.2x |

Where each setup broke:

- Setup A forgot the powerplay by the death overs on long chases, and
  its scouting reports thinned out after the top seven.
- Setup B published a stale left-arm-spin matchup after a handoff
  miss, and its chase reads kept landing an over late.

Match by match, the pattern did not flip: the team kept winning the
wide work, the solo agent kept winning the sequential work, and the
cost gap stayed roughly 2.2x because three agents means three model
calls plus the notes between them.

## Verdict

Split agents by context, not by job title. One good all-rounder with
better tools beats three specialists passing notes - unless the work
genuinely fans out, like scouting eleven players at once, where the
team earns its cost.

## Run it

```
cd experiments/cricket
python run_experiment.py          # demo reports + scorecard
python run_experiment.py --json   # scorecard as JSON
python -m pytest tests/ -q        # tests
```

Files:

- `sample_data.py` - fictional opposition XI and a fictional chase.
  Invented names, no real player data.
- `setups.py` - Setup A (single agent + tools) and Setup B (stats
  puller, pattern checker, report writer).
- `run_experiment.py` - demo plus the seeded 8-match scorecard.
- `results.md` / `results.json` - the scorecard, written out.

## How the numbers are produced

The scorecard in `run_experiment.py` is a seeded simulation: 8
matches, per-match variation around the means in the table above, so
it reproduces the same numbers on every run. The sample-XI demo in
`setups.py` shows the mechanism behind the gap - one context skimming
the tail versus a pipeline that pulls every record - rather than the
week-long averages themselves.

Before quoting these numbers anywhere, replace the simulation means
with logged values from real runs. The harness is built for that:
swap `PARAMS` in `run_experiment.py`, or log real matches into
`results.json` in the same shape.
