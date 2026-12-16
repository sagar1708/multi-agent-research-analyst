"""Mock cricket data. No API keys, no network, no real player data."""

# A fictional opposition XI. Names are invented on purpose.
OPPOSITION_XI = [
    {"name": "A. Opener", "role": "batter", "avg": 41.2, "sr": 132.0,
     "weakness": "short ball at the body", "strong_zone": "cover"},
    {"name": "B. Opener", "role": "batter", "avg": 36.8, "sr": 128.4,
     "weakness": "left-arm spin, drifting in", "strong_zone": "midwicket"},
    {"name": "C. Anchor", "role": "batter", "avg": 48.5, "sr": 112.1,
     "weakness": "hard length outside off early", "strong_zone": "straight"},
    {"name": "D. Middle", "role": "batter", "avg": 39.0, "sr": 124.7,
     "weakness": "slower ball into the pitch", "strong_zone": "fine leg"},
    {"name": "E. Finisher", "role": "batter", "avg": 33.4, "sr": 156.9,
     "weakness": "wide yorker", "strong_zone": "long on"},
    {"name": "F. Keeper", "role": "keeper", "avg": 31.7, "sr": 138.2,
     "weakness": "bounce above shoulder", "strong_zone": "point"},
    {"name": "G. Allrounder", "role": "allrounder", "avg": 28.9, "sr": 141.5,
     "weakness": "leg spin turning away", "strong_zone": "deep square"},
    {"name": "H. Spinner", "role": "bowler", "avg": 14.2, "sr": 98.0,
     "weakness": "slog sweep over midwicket", "strong_zone": "bowling: middle overs"},
    {"name": "I. Seamer", "role": "bowler", "avg": 11.5, "sr": 88.3,
     "weakness": "hit over extra cover on the up", "strong_zone": "bowling: new ball"},
    {"name": "J. Seamer", "role": "bowler", "avg": 9.8, "sr": 76.1,
     "weakness": "ramp over the keeper", "strong_zone": "bowling: death overs"},
    {"name": "K. Tail", "role": "bowler", "avg": 6.4, "sr": 64.0,
     "weakness": "full and straight", "strong_zone": "bowling: change of pace"},
]

# A fictional live chase, ball by ball in summary form.
CHASE_STATE = {
    "target": 186,
    "score": 142,
    "wickets_down": 4,
    "overs_bowled": 15.2,
    "powerplay_score": "58/1 after 6 overs",
    "turning_point": "two wickets in the 13th over slowed the chase",
    "required_rate": 11.0,
    "current_rate": 9.27,
}

# Fields a complete scouting report should carry for every player.
SCOUTING_FIELDS = ["name", "role", "avg", "sr", "weakness", "strong_zone"]
