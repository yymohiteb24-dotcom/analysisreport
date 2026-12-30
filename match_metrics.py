#!/usr/bin/env python3
"""
Automated event-data metrics extractor for the Japan vs Netherlands match.

Usage:
    pip install pandas
    python match_metrics.py "japan_netherlands_events(3).csv"

Optional:
    python match_metrics.py input.csv --out outputs

Outputs:
    match_report.txt
    team_metrics.csv
    player_passing.csv
    player_defensive.csv
    shot_events.csv
    substitutions.csv
    event_counts.csv

Definitions:
- Pass accuracy = successful Pass events / all Pass events.
- Shots = MissedShots + SavedShot + Goal event rows.
- Shots on target = SavedShot + Goal event rows.
- Take-on/aerial/tackle success = Successful outcome rows / all rows of that event.
- The script does not estimate xG, possession, PPDA, or running metrics.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


SHOT_EVENTS = {"MissedShots", "SavedShot", "Goal"}
DEFENSIVE_EVENTS = {"Tackle", "Interception", "Clearance", "BallRecovery", "BlockedPass"}
PLAYER_DEF_EVENTS = {"Tackle", "Interception", "Clearance", "BallRecovery", "BlockedPass", "Aerial"}


def clean_bool(series: pd.Series) -> pd.Series:
    """Convert common CSV boolean representations to True/False."""
    return (
        series.astype(str).str.strip().str.lower()
        .isin({"true", "1", "yes"})
    )


def safe_pct(numerator: float, denominator: float) -> float:
    return round((numerator / denominator) * 100, 1) if denominator else 0.0


def event_rows(df: pd.DataFrame, event_name: str) -> pd.DataFrame:
    return df[df["event"].astype(str).str.strip().eq(event_name)].copy()


def count_event(df: pd.DataFrame, name: str, team: str) -> int:
    return int(((df["team"] == team) & (df["event"] == name)).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract football match metrics from an event CSV.")
    parser.add_argument("csv_file", help="Path to the event-level CSV file")
    parser.add_argument("--out", default="match_metrics_output", help="Output folder (default: match_metrics_output)")
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)
    required = {"team", "event", "outcome", "player", "minute"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    for col in ["team", "event", "outcome", "player"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    teams = [t for t in df["team"].dropna().unique() if t]
    if len(teams) != 2:
        raise ValueError(f"Expected exactly 2 teams, found {teams}")

    # Preserve home/away labels from match metadata when available.
    home = str(df["home_team"].dropna().iloc[0]) if "home_team" in df and df["home_team"].notna().any() else teams[0]
    away = str(df["away_team"].dropna().iloc[0]) if "away_team" in df and df["away_team"].notna().any() else teams[1]
    ordered_teams = [t for t in [home, away] if t in teams]
    ordered_teams += [t for t in teams if t not in ordered_teams]

    pass_df = event_rows(df, "Pass")
    shot_df = df[df["event"].isin(SHOT_EVENTS)].copy()
    goal_df = event_rows(df, "Goal")
    aerial_df = event_rows(df, "Aerial")
    tackle_df = event_rows(df, "Tackle")
    takeon_df = event_rows(df, "TakeOn")

    team_rows = []
    for team in ordered_teams:
        tdf = df[df["team"] == team]
        tp = pass_df[pass_df["team"] == team]
        ts = shot_df[shot_df["team"] == team]
        tg = goal_df[goal_df["team"] == team]
        ta = aerial_df[aerial_df["team"] == team]
        tt = tackle_df[tackle_df["team"] == team]
        tto = takeon_df[takeon_df["team"] == team]

        completed = int((tp["outcome"] == "Successful").sum())
        failed = int((tp["outcome"] == "Unsuccessful").sum())
        goals = len(tg)
        saved = int((ts["event"] == "SavedShot").sum())
        missed = int((ts["event"] == "MissedShots").sum())
        shots = len(ts)

        row = {
            "team": team,
            "total_events": len(tdf),
            "passes": len(tp),
            "completed_passes": completed,
            "failed_passes": failed,
            "pass_accuracy_pct": safe_pct(completed, len(tp)),
            "shots": shots,
            "goals": goals,
            "saved_shots": saved,
            "missed_shots": missed,
            "shots_on_target": saved + goals,
            "shot_conversion_pct": safe_pct(goals, shots),
            "take_ons": len(tto),
            "successful_take_ons": int((tto["outcome"] == "Successful").sum()),
            "take_on_success_pct": safe_pct((tto["outcome"] == "Successful").sum(), len(tto)),
            "aerial_duels": len(ta),
            "successful_aerials": int((ta["outcome"] == "Successful").sum()),
            "aerial_success_pct": safe_pct((ta["outcome"] == "Successful").sum(), len(ta)),
            "tackles": len(tt),
            "successful_tackles": int((tt["outcome"] == "Successful").sum()),
            "tackle_success_pct": safe_pct((tt["outcome"] == "Successful").sum(), len(tt)),
            "interceptions": count_event(df, "Interception", team),
            "clearances": count_event(df, "Clearance", team),
            "ball_recoveries": count_event(df, "BallRecovery", team),
            "blocked_passes": count_event(df, "BlockedPass", team),
            "fouls": count_event(df, "Foul", team),
            "corners_awarded_events": count_event(df, "CornerAwarded", team),
            "dispossessed": count_event(df, "Dispossessed", team),
            "offsides_given": count_event(df, "OffsideGiven", team),
            "yellow_cards": int(((tdf["event"] == "Card") & (tdf["cardType"].astype(str).str.contains("Yellow", case=False, na=False))).sum()) if "cardType" in tdf else 0,
        }

        # Optional pass descriptors are exported only if present in the source.
        for source_col, output_col in [
            ("qual_Longball", "long_ball_passes"),
            ("qual_Cross", "crosses"),
            ("qual_KeyPass", "key_passes"),
            ("qual_Throughball", "through_balls"),
        ]:
            if source_col in tp:
                row[output_col] = int(clean_bool(tp[source_col]).sum())

        team_rows.append(row)

    team_metrics = pd.DataFrame(team_rows)
    team_metrics.to_csv(out_dir / "team_metrics.csv", index=False)

    # Player passing table
    player_pass_rows = []
    for (team, player), group in pass_df[pass_df["player"] != ""].groupby(["team", "player"], sort=False):
        attempted = len(group)
        completed = int((group["outcome"] == "Successful").sum())
        player_pass_rows.append({
            "team": team,
            "player": player,
            "passes_attempted": attempted,
            "passes_completed": completed,
            "passes_failed": int((group["outcome"] == "Unsuccessful").sum()),
            "pass_accuracy_pct": safe_pct(completed, attempted),
        })
    player_passing = pd.DataFrame(player_pass_rows)
    if not player_passing.empty:
        player_passing = player_passing.sort_values(["team", "passes_attempted"], ascending=[True, False])
    player_passing.to_csv(out_dir / "player_passing.csv", index=False)

    # Player defensive/aerial contributions
    defensive_rows = []
    def_df = df[df["event"].isin(PLAYER_DEF_EVENTS) & (df["player"] != "")]
    for (team, player), group in def_df.groupby(["team", "player"], sort=False):
        row = {"team": team, "player": player}
        for event_name, label in [
            ("Tackle", "tackles"),
            ("Interception", "interceptions"),
            ("Clearance", "clearances"),
            ("BallRecovery", "ball_recoveries"),
            ("BlockedPass", "blocked_passes"),
            ("Aerial", "aerial_duels"),
        ]:
            eg = group[group["event"] == event_name]
            row[label] = len(eg)
            if event_name in {"Tackle", "Aerial"}:
                row[f"successful_{label}"] = int((eg["outcome"] == "Successful").sum())
        defensive_rows.append(row)
    player_defensive = pd.DataFrame(defensive_rows)
    if not player_defensive.empty:
        player_defensive = player_defensive.sort_values(["team", "clearances", "ball_recoveries"], ascending=[True, False, False])
    player_defensive.to_csv(out_dir / "player_defensive.csv", index=False)

    # Shot rows, preserving source coordinates and shot outcome fields.
    shot_columns = [c for c in [
        "minute", "second", "team", "player", "event", "outcome",
        "x", "y", "endX", "endY", "goalMouthZ", "goalMouthY",
        "qual_Head", "qual_LeftFoot", "qual_RightFoot", "qual_FromCorner",
        "qual_KeyPass", "qual_SetPiece"
    ] if c in shot_df.columns]
    shot_df[shot_columns].to_csv(out_dir / "shot_events.csv", index=False)

    # Substitutions: pair off/on events by team and match minute, without guessing player pairing.
    subs = df[df["event"].isin(["SubstitutionOff", "SubstitutionOn"])].copy()
    sub_cols = [c for c in ["minute", "team", "event", "player", "outcome"] if c in subs.columns]
    subs[sub_cols].sort_values(["minute", "team", "event"]).to_csv(out_dir / "substitutions.csv", index=False)

    # Event counts by team and event
    event_counts = (
        df[df["team"] != ""].groupby(["team", "event"]).size()
        .reset_index(name="count")
        .sort_values(["team", "count"], ascending=[True, False])
    )
    event_counts.to_csv(out_dir / "event_counts.csv", index=False)

    # Match metadata
    first = df.iloc[0]
    match_date = first.get("match_date", "Unknown")
    match_id = first.get("match_id", "Unknown")
    score_home = int(first["home_score"]) if pd.notna(first.get("home_score")) else "?"
    score_away = int(first["away_score"]) if pd.notna(first.get("away_score")) else "?"
    report = [
        "FOOTBALL MATCH METRICS REPORT",
        "=" * 32,
        f"Match: {home} {score_home}-{score_away} {away}",
        f"Date: {match_date}",
        f"Match ID: {match_id}",
        f"Rows/events in CSV: {len(df)}",
        "",
        "TEAM COMPARISON",
        "-" * 32,
    ]

    display_fields = [
        ("total_events", "Total event rows"),
        ("passes", "Pass attempts"),
        ("completed_passes", "Completed passes"),
        ("failed_passes", "Failed passes"),
        ("pass_accuracy_pct", "Pass accuracy (%)"),
        ("shots", "Shots"),
        ("goals", "Goals"),
        ("saved_shots", "Saved shots"),
        ("missed_shots", "Missed shots"),
        ("shots_on_target", "Shots on target (saved + goals)"),
        ("shot_conversion_pct", "Shot conversion (%)"),
        ("take_ons", "Take-ons"),
        ("successful_take_ons", "Successful take-ons"),
        ("take_on_success_pct", "Take-on success (%)"),
        ("aerial_duels", "Aerial duels"),
        ("successful_aerials", "Successful aerials"),
        ("aerial_success_pct", "Aerial success (%)"),
        ("tackles", "Tackles"),
        ("successful_tackles", "Successful tackles"),
        ("tackle_success_pct", "Tackle success (%)"),
        ("interceptions", "Interceptions"),
        ("clearances", "Clearances"),
        ("ball_recoveries", "Ball recoveries"),
        ("blocked_passes", "Blocked passes"),
        ("fouls", "Fouls"),
        ("corners_awarded_events", "Corner-awarded events"),
        ("dispossessed", "Dispossessed"),
        ("offsides_given", "Offside-given events"),
        ("yellow_cards", "Yellow cards"),
    ]
    for key, label in display_fields:
        if key in team_metrics.columns:
            values = [f"{r[key]}" for _, r in team_metrics.iterrows()]
            report.append(f"{label}: " + " | ".join(f"{team} {value}" for team, value in zip(team_metrics["team"], values)))

    report += [
        "",
        "GOALS",
        "-" * 32,
    ]
    if not goal_df.empty:
        for _, r in goal_df.sort_values(["minute", "second"]).iterrows():
            report.append(f"{int(r['minute'])}' - {r['team']}: {r['player']}")
    else:
        report.append("No goal events found.")

    report += [
        "",
        "DATA NOTES",
        "-" * 32,
        "- Pass accuracy is calculated from Pass event outcomes.",
        "- Shots are MissedShots, SavedShot, and Goal event rows.",
        "- Shots on target are SavedShot plus Goal rows.",
        "- Aerial, tackle, and take-on success use their event outcome labels.",
        "- Corner-awarded events are event-row counts; do not interpret outcome labels as corners scored.",
        "- xG, possession, PPDA, field tilt, progressive passes, and physical running metrics are not calculated.",
        "- This script does not infer tactical shape or player positions.",
        "",
        "PLAYER PASSING: see player_passing.csv",
        "PLAYER DEFENSIVE CONTRIBUTIONS: see player_defensive.csv",
        "SHOT COORDINATES: see shot_events.csv",
        "SUBSTITUTIONS: see substitutions.csv",
        "FULL EVENT COUNTS: see event_counts.csv",
    ]

    (out_dir / "match_report.txt").write_text("\n".join(report), encoding="utf-8")

    print(f"\nAnalysis complete. Output folder: {out_dir.resolve()}")
    print("\nTeam metrics:")
    print(team_metrics.to_string(index=False))
    print("\nFiles created:")
    for path in sorted(out_dir.iterdir()):
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
