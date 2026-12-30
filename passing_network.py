
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mplsoccer import Pitch

# =====================================================
# SETTINGS
# =====================================================

INPUT = "japan_netherlands_events.csv"

MAX_LOOKAHEAD = 5
MAX_RECEIVE_DISTANCE = 8
MIN_EDGE_PASSES = 1

PITCH_COLOR = "#123c2c"
LINE_COLOR = "#f5d76e"

OPPONENT_INTERRUPTS = {
    "BallRecovery", "Interception", "Tackle",
    "Clearance", "Aerial", "BallTouch",
    "TakeOn", "BlockedPass", "Dispossessed",
    "Challenge"
}


# =====================================================
# 1. LOAD DATA
# =====================================================

df = pd.read_csv(INPUT).reset_index(drop=True)

required = [
    "team", "player", "playerId", "event",
    "outcome", "x", "y", "endX", "endY",
    "period", "minute",
    "qual_InvolvedPlayers",
    "qual_TeamPlayerFormation"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Create event sequence BEFORE filtering
df["_row"] = np.arange(len(df))

for col in ["playerId", "x", "y", "endX", "endY"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["team"] = df["team"].astype("string")
df["player"] = df["player"].astype("string")


# =====================================================
# 2. PLAYER ID MAPPING
# =====================================================

id_to_name = (
    df.dropna(subset=["playerId", "player"])
    .drop_duplicates("playerId")
    .set_index("playerId")["player"]
    .to_dict()
)


# =====================================================
# 3. EXTRACT STARTING XI
# =====================================================

starting_xi = {}

formation_rows = df[df["event"] == "FormationSet"]

for _, row in formation_rows.iterrows():

    team = row["team"]

    player_ids = str(
        row["qual_InvolvedPlayers"]
    ).split(",")

    formation_slots = str(
        row["qual_TeamPlayerFormation"]
    ).split(",")

    players = []

    for player_id, slot in zip(player_ids, formation_slots):

        player_id = player_id.strip()
        slot = slot.strip()

        if slot in [str(i) for i in range(1, 12)]:

            try:
                name = id_to_name.get(float(player_id))

                if name:
                    players.append(name)

            except ValueError:
                continue

    starting_xi[team] = set(players)

if len(starting_xi) != 2:
    raise ValueError(
        f"Expected two starting lineups, found {len(starting_xi)}"
    )

for team, players in starting_xi.items():
    print(f"\n{team} Starting XI ({len(players)}):")
    for player in sorted(players):
        print(" ", player)


# =====================================================
# 4. EXTRACT ALL MATCH PARTICIPANTS
# =====================================================

match_players = {}

for team in starting_xi:

    participants = set(
        df[
            (df["team"] == team)
            & (df["event"] != "FormationSet")
            & (df["player"].notna())
        ]["player"].dropna().unique()
    )

    # Include starters even if they have no recorded event
    match_players[team] = participants | starting_xi[team]

    substitutes = match_players[team] - starting_xi[team]

    print(f"\n{team} PARTICIPANTS")
    print("Starting XI:", len(starting_xi[team]))
    print("Substitutes detected:", len(substitutes))
    print("Total participants:", len(match_players[team]))

    for player in sorted(substitutes):
        print(" SUB:", player)


# Export participant list
pd.DataFrame([
    {
        "team": team,
        "player": player,
        "status": (
            "Starter"
            if player in starting_xi[team]
            else "Substitute"
        )
    }
    for team, players in match_players.items()
    for player in sorted(players)
]).to_csv("match_players.csv", index=False)


# =====================================================
# 5. FILTER SUCCESSFUL PASSES
# =====================================================

passes = df[
    (df["event"] == "Pass")
    & (df["outcome"] == "Successful")
    & (df["player"].notna())
    & (df["x"].notna())
    & (df["y"].notna())
    & (df["endX"].notna())
    & (df["endY"].notna())
].copy()

print("\nTotal successful passes:", len(passes))


# =====================================================
# 6. ESTIMATE PASS RECEIVERS
# =====================================================

matches = []

for _, p in passes.iterrows():

    team = p["team"]
    passer = p["player"]
    period = p["period"]

    if passer not in match_players.get(team, set()):
        continue

    end_x = p["endX"]
    end_y = p["endY"]

    receiver = None
    receiver_distance = None
    interrupted = False

    future = df[
        (df["_row"] > p["_row"])
        & (df["period"] == period)
    ].head(MAX_LOOKAHEAD)

    for _, nxt in future.iterrows():

        if pd.isna(nxt["x"]) or pd.isna(nxt["y"]):
            continue

        distance = np.hypot(
            nxt["x"] - end_x,
            nxt["y"] - end_y
        )

        # Opponent ball action interrupts the sequence
        if nxt["team"] != team:

            if nxt["event"] in OPPONENT_INTERRUPTS:
                interrupted = True
                break

            continue

        if nxt["player"] not in match_players.get(team, set()):
            continue

        if distance <= MAX_RECEIVE_DISTANCE:

            receiver = nxt["player"]
            receiver_distance = distance
            break

    if (
        receiver is not None
        and not interrupted
        and receiver != passer
    ):

        matches.append({
            "team": team,
            "passer": passer,
            "receiver": receiver,
            "distance": round(receiver_distance, 2),
            "confidence": (
                "High" if receiver_distance <= 5
                else "Medium"
            ),
            "period": period,
            "minute": p["minute"],
            "start_x": p["x"],
            "start_y": p["y"],
            "end_x": end_x,
            "end_y": end_y
        })


# =====================================================
# 7. EXPORT RECEIVER MATCHES
# =====================================================

matched = pd.DataFrame(matches)

if matched.empty:
    raise ValueError(
        "No receiver matches found. Check event sequence and coordinates."
    )

matched.to_csv(
    "all_player_receiver_candidates.csv",
    index=False
)

print("\n========== RECEIVER MATCHING ==========")
print("Estimated receiver matches:", len(matched))
print("Unique passers:", matched["passer"].nunique())
print("Unique receivers:", matched["receiver"].nunique())


# =====================================================
# 8. CREATE PASSING CONNECTIONS
# =====================================================

edges = (
    matched.groupby(["team", "passer", "receiver"])
    .size()
    .reset_index(name="passes")
)

edges.to_csv(
    "all_player_passing_connections.csv",
    index=False
)

print("\nTOP PASSING CONNECTIONS")

print(
    edges.sort_values("passes", ascending=False)
    .head(25)
    .to_string(index=False)
)


# =====================================================
# 9. CALCULATE NODE POSITIONS
# =====================================================

for team, players in match_players.items():

    team_matches = matched[
        matched["team"] == team
    ].copy()

    team_edges = edges[
        edges["team"] == team
    ].copy()

    position_samples = []

    # Pass starts and estimated pass receptions
    for _, r in team_matches.iterrows():

        position_samples.append({
            "player": r["passer"],
            "x": r["start_x"],
            "y": r["start_y"]
        })

        position_samples.append({
            "player": r["receiver"],
            "x": r["end_x"],
            "y": r["end_y"]
        })

    position_samples = pd.DataFrame(position_samples)

    if position_samples.empty:
        print(f"No positions available for {team}")
        continue

    positions = (
        position_samples.groupby("player")[["x", "y"]]
        .mean()
    )

    # Fallback for players without matched receptions/passes
    own_starts = (
        passes[
            (passes["team"] == team)
            & (passes["player"].isin(players))
        ]
        .groupby("player")[["x", "y"]]
        .mean()
    )

    for player in players:

        if player not in positions.index:

            if player in own_starts.index:
                positions.loc[player] = own_starts.loc[player]

    positions = positions.dropna()

    positions["status"] = [
        "Starter" if p in starting_xi[team]
        else "Substitute"
        for p in positions.index
    ]

    positions.to_csv(
        f"{team.lower().replace(' ', '_')}_node_positions.csv"
    )

    print(
        f"\n{team}: {len(positions)} players with usable positions"
    )


    # =================================================
    # 10. DRAW PASSING NETWORK
    # =================================================

    visible_edges = team_edges[
        team_edges["passes"] >= MIN_EDGE_PASSES
    ]

    pitch = Pitch(
        pitch_type="opta",
        pitch_color=PITCH_COLOR,
        line_color="white"
    )

    fig, ax = pitch.draw(figsize=(16, 11))
    fig.set_facecolor(PITCH_COLOR)

    max_passes = (
        visible_edges["passes"].max()
        if not visible_edges.empty
        else 1
    )

    # Draw passing connections
    for _, edge in visible_edges.iterrows():

        passer = edge["passer"]
        receiver = edge["receiver"]

        if (
            passer not in positions.index
            or receiver not in positions.index
        ):
            continue

        x1, y1 = positions.loc[passer, ["x", "y"]]
        x2, y2 = positions.loc[receiver, ["x", "y"]]

        width = (
            0.8
            + 3.5 * edge["passes"] / max_passes
        )

        pitch.lines(
            x1, y1,
            x2, y2,
            lw=width,
            color=LINE_COLOR,
            alpha=0.65,
            ax=ax,
            zorder=2
        )


    # Separate starter and substitute nodes
    starter_positions = positions[
        positions["status"] == "Starter"
    ]

    sub_positions = positions[
        positions["status"] == "Substitute"
    ]

    # Starting XI nodes: white
    if not starter_positions.empty:

        pitch.scatter(
            starter_positions["x"],
            starter_positions["y"],
            s=650,
            color="#f4f4f4",
            edgecolors="#111111",
            linewidth=1.5,
            ax=ax,
            zorder=3
        )

    # Substitute nodes: orange
    if not sub_positions.empty:

        pitch.scatter(
            sub_positions["x"],
            sub_positions["y"],
            s=650,
            color="#ff9f43",
            edgecolors="#111111",
            linewidth=1.5,
            ax=ax,
            zorder=3
        )


    # Player labels
    for player, row in positions.iterrows():

        ax.text(
            row["x"],
            row["y"],
            player,
            ha="center",
            va="center",
            fontsize=7,
            color="#111111",
            fontweight="bold",
            zorder=4
        )


    ax.set_title(
        f"{team} - Full Match Passing Network",
        fontsize=19,
        color="white",
        pad=22
    )

    ax.text(
        0.5, -0.025,
        "White = Starting XI     Orange = Substitute",
        transform=ax.transAxes,
        ha="center",
        color="white",
        fontsize=11
    )

    filename = (
        team.lower().replace(" ", "_")
        + "_full_match_network.png"
    )

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    print("Saved:", filename)


# =====================================================
# 11. FINISH
# =====================================================

print("\n======================================")
print("FULL MATCH PASSING NETWORK COMPLETED")
print("======================================")

print("\nGenerated files:")
print("- japan_full_match_network.png")
print("- netherlands_full_match_network.png")
print("- match_players.csv")
print("- all_player_receiver_candidates.csv")
print("- all_player_passing_connections.csv")
print("- Team node position CSV files")

print(
    "\nNOTE: Receivers and node positions are estimated "
    "from event sequences and coordinates."
)
