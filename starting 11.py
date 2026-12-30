
import os
import re
import ast
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

# ============================================================
# 1. FILE SETTINGS
# ============================================================

CSV_PATH = r"C:\Users\HP\analysisreport\japan_netherlands_events.csv"

OUTPUT_DIR = r"C:\Users\HP\analysisreport\lineup_graphics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Remove accidental spaces from column names
df.columns = df.columns.str.strip()

required_columns = [
    "team",
    "player",
    "event",
    "minute"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required CSV column: {col}")

df["event"] = df["event"].astype(str).str.strip()
df["team"] = df["team"].astype(str).str.strip()
df["player"] = df["player"].fillna("").astype(str).str.strip()

df["minute"] = pd.to_numeric(df["minute"], errors="coerce")
df["second"] = pd.to_numeric(
    df.get("second", pd.Series(0, index=df.index)),
    errors="coerce"
).fillna(0)

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def parse_array(value):
    """
    Converts CSV array-like values into Python lists.
    Supports formats such as:
    [1, 2, 3]
    1,2,3
    1;2;3
    """

    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    value = str(value).strip()

    if not value:
        return []

    try:
        result = ast.literal_eval(value)

        if isinstance(result, (list, tuple)):
            return list(result)

    except (ValueError, SyntaxError):
        pass

    value = value.strip("[]()")

    return [
        item.strip().strip("'\"")
        for item in re.split(r"[,;|]", value)
        if item.strip()
    ]


def clean_id(value):
    if pd.isna(value):
        return None

    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return str(value).strip()


def get_formation_name(formation_id):
    formations = {
        1: "4-4-2",
        2: "4-3-3",
        3: "4-5-1",
        4: "3-4-2-1",
        5: "4-4-1-1",
        6: "4-3-1-2",
        7: "3-5-2",
        8: "4-2-3-1",
        9: "4-1-4-1",
        10: "5-3-2",
        11: "5-4-1",
        12: "4-2-2-2",
        13: "3-4-3",
        14: "3-4-1-2",
        15: "3-1-4-2",
        16: "4-1-3-2",
        17: "5-4-1"
    }

    try:
        return formations.get(int(float(formation_id)), "Unknown")
    except (ValueError, TypeError):
        return "Unknown"


# ============================================================
# 3. PLAYER ID TO NAME MAPPING
# ============================================================

id_to_name = {}

if "playerId" in df.columns:

    for _, row in df.iterrows():

        player_id = clean_id(row["playerId"])
        player_name = row["player"]

        if player_id and player_name:
            id_to_name[player_id] = player_name


# ============================================================
# 4. EXTRACT STARTING LINEUPS
# ============================================================

formation_rows = df[df["event"] == "FormationSet"]

if formation_rows.empty:
    raise ValueError("No FormationSet events found in the CSV.")


def get_team_lineup(team):

    rows = formation_rows[
        formation_rows["team"].str.lower() == team.lower()
    ]

    if rows.empty:
        raise ValueError(f"No FormationSet row found for {team}")

    row = rows.iloc[0]

    player_ids = parse_array(row["qual_InvolvedPlayers"])

    jersey_numbers = parse_array(row["qual_JerseyNumber"])

    formation_slots = parse_array(
        row["qual_TeamPlayerFormation"]
    )

    formation_id = row["qual_TeamFormation"]

    formation = get_formation_name(formation_id)

    players = []

    for i, player_id in enumerate(player_ids):

        player_id = clean_id(player_id)

        if i >= len(formation_slots):
            continue

        try:
            slot = int(float(formation_slots[i]))
        except (ValueError, TypeError):
            continue

        # Only starting XI players have formation slots 1-11
        if slot < 1 or slot > 11:
            continue

        player_name = id_to_name.get(
            player_id,
            f"Player {player_id}"
        )

        jersey = "?"

        if i < len(jersey_numbers):
            jersey = str(jersey_numbers[i])

        players.append({
            "id": player_id,
            "name": player_name,
            "number": jersey,
            "slot": slot
        })

    if len(players) != 11:
        print(
            f"WARNING: {team} has {len(players)} starting players "
            "in the FormationSet data."
        )

    return players, formation


# ============================================================
# 5. EXTRACT GOALS
# ============================================================

def get_goals(team):

    goals = df[
        (df["team"].str.lower() == team.lower()) &
        (df["event"].str.lower() == "goal")
    ]

    result = {}

    for _, row in goals.iterrows():

        player = row["player"]

        if not player:
            continue

        minute = row["minute"]

        if pd.isna(minute):
            continue

        result.setdefault(player, []).append(int(minute))

    return result


# ============================================================
# 6. EXTRACT CARDS
# ============================================================

def get_cards(team):

    cards = df[
        (df["team"].str.lower() == team.lower()) &
        (df["event"].str.lower() == "card")
    ]

    result = {}

    for _, row in cards.iterrows():

        player = row["player"]

        if not player:
            continue

        card_type = str(row.get("cardType", "")).lower()

        if "red" in card_type:
            symbol = "RC"
        elif "yellow" in card_type:
            symbol = "YC"
        else:
            continue

        minute = row["minute"]

        if pd.isna(minute):
            continue

        result.setdefault(player, []).append(
            (symbol, int(minute))
        )

    return result


# ============================================================
# 7. EXTRACT SUBSTITUTIONS
# ============================================================

def get_substitutions(team):

    team_events = df[
        df["team"].str.lower() == team.lower()
    ].copy()

    outgoing = team_events[
        team_events["event"].str.lower() == "substitutionoff"
    ].copy()

    incoming = team_events[
        team_events["event"].str.lower() == "substitutionon"
    ].copy()

    outgoing = outgoing.dropna(subset=["minute"])
    incoming = incoming.dropna(subset=["minute"])

    outgoing = outgoing.sort_values(
        ["minute", "second"]
    )

    incoming = incoming.sort_values(
        ["minute", "second"]
    )

    substitutions = []

    # Pair outgoing and incoming players by their order
    # within each substitution minute.
    all_minutes = sorted(
        set(outgoing["minute"].tolist()) |
        set(incoming["minute"].tolist())
    )

    for minute in all_minutes:

        outs = outgoing[
            outgoing["minute"] == minute
        ]

        ins = incoming[
            incoming["minute"] == minute
        ]

        out_players = [
            name for name in outs["player"].tolist()
            if name
        ]

        in_players = [
            name for name in ins["player"].tolist()
            if name
        ]

        for old_player, new_player in zip(
            out_players, in_players
        ):

            substitutions.append({
                "minute": int(minute),
                "out": old_player,
                "in": new_player
            })

    return substitutions


# ============================================================
# 8. FORMATION COORDINATES
# ============================================================

# Formation slots are assigned from the goalkeeper,
# then right-to-left across each line.

FORMATION_COORDINATES = {

    "5-4-1": {
        1: (50, 8),

        2: (88, 25),
        3: (69, 25),
        4: (50, 25),
        5: (31, 25),
        6: (12, 25),

        7: (82, 53),
        8: (61, 53),
        9: (39, 53),
        10: (18, 53),

        11: (50, 84)
    },

    "3-4-2-1": {
        1: (50, 8),

        2: (76, 26),
        3: (50, 26),
        4: (24, 26),

        5: (86, 52),
        6: (63, 52),
        7: (37, 52),
        8: (14, 52),

        9: (66, 72),
        10: (34, 72),

        11: (50, 89)
    }
}


# ============================================================
# 9. DRAW FOOTBALL PITCH
# ============================================================

def draw_pitch(ax):

    ax.set_facecolor("#183b2b")

    # Outer boundary
    ax.add_patch(
        Rectangle(
            (0, 0), 100, 100,
            fill=False,
            edgecolor="white",
            linewidth=1.5
        )
    )

    # Halfway line
    ax.plot(
        [0, 100], [50, 50],
        color="white",
        linewidth=1
    )

    # Centre circle
    ax.add_patch(
        Circle(
            (50, 50), 10,
            fill=False,
            edgecolor="white",
            linewidth=1
        )
    )

    # Centre spot
    ax.scatter(
        [50], [50],
        color="white",
        s=10
    )

    # Penalty areas
    ax.add_patch(
        Rectangle(
            (20, 0), 60, 16,
            fill=False,
            edgecolor="white"
        )
    )

    ax.add_patch(
        Rectangle(
            (20, 84), 60, 16,
            fill=False,
            edgecolor="white"
        )
    )

    # Goal areas
    ax.add_patch(
        Rectangle(
            (35, 0), 30, 6,
            fill=False,
            edgecolor="white"
        )
    )

    ax.add_patch(
        Rectangle(
            (35, 94), 30, 6,
            fill=False,
            edgecolor="white"
        )
    )

    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)

    ax.set_aspect("equal")
    ax.axis("off")


# ============================================================
# 10. DRAW PLAYER MARKERS
# ============================================================

def draw_player(
    ax,
    player,
    position,
    goals,
    cards,
    substitutions
):

    x, y = position

    name = player["name"]
    number = player["number"]

    # Player circle
    ax.add_patch(
        Circle(
            (x, y),
            3.7,
            facecolor="#f4f4f4",
            edgecolor="#111111",
            linewidth=1.5,
            zorder=5
        )
    )

    ax.text(
        x, y,
        str(number),
        ha="center",
        va="center",
        fontsize=8,
        color="#111111",
        fontweight="bold",
        zorder=6
    )

    # Player name
    ax.text(
        x, y - 5.5,
        name,
        ha="center",
        va="top",
        fontsize=7,
        color="white",
        fontweight="bold",
        zorder=6
    )

    # Goal markers
    if name in goals:

        goal_minutes = goals[name]

        ax.text(
            x + 5,
            y + 3,
            "G " + ", ".join(
                f"{m}'" for m in goal_minutes
            ),
            fontsize=7,
            color="#ffd447",
            fontweight="bold",
            ha="left",
            zorder=8
        )

    # Card markers
    if name in cards:

        for i, (symbol, minute) in enumerate(cards[name]):

            color = (
                "#f5dc26"
                if symbol == "YC"
                else "#e53935"
            )

            card_x = x + 5
            card_y = y - 1 - (i * 4)

            ax.add_patch(
                Rectangle(
                    (card_x, card_y),
                    2.2, 3.5,
                    facecolor=color,
                    edgecolor="black",
                    linewidth=0.5,
                    zorder=8
                )
            )

            ax.text(
                card_x + 3,
                card_y + 1.5,
                f"{minute}'",
                color="white",
                fontsize=6,
                va="center",
                zorder=8
            )

    # Substitution outgoing marker
    for sub in substitutions:

        if sub["out"] == name:

            ax.text(
                x - 5,
                y + 4,
                f"↓ {sub['minute']}'",
                fontsize=8,
                color="#ff7777",
                fontweight="bold",
                ha="right",
                zorder=9
            )


# ============================================================
# 11. GENERATE TEAM GRAPHIC
# ============================================================

def make_team_graphic(team):

    players, formation = get_team_lineup(team)

    goals = get_goals(team)
    cards = get_cards(team)
    substitutions = get_substitutions(team)

    coordinates = FORMATION_COORDINATES.get(formation)

    if coordinates is None:
        raise ValueError(
            f"Formation {formation} not configured for {team}"
        )

    fig, ax = plt.subplots(figsize=(13, 12))

    fig.patch.set_facecolor("#10251c")

    draw_pitch(ax)

    # Header
    fig.text(
        0.5, 0.96,
        team.upper(),
        ha="center",
        fontsize=23,
        color="white",
        fontweight="bold"
    )

    fig.text(
        0.5, 0.925,
        f"Starting XI | Formation: {formation}",
        ha="center",
        fontsize=12,
        color="#d0d0d0"
    )

    # Starting players
    for player in players:

        slot = player["slot"]

        position = coordinates[slot]

        draw_player(
            ax,
            player,
            position,
            goals,
            cards,
            substitutions
        )

    # Substitutions section
    sub_text = []

    for sub in substitutions:

        sub_text.append(
            f"{sub['minute']}'  "
            f"↓ {sub['out']}    "
            f"↑ {sub['in']}"
        )

    if sub_text:

        substitution_text = "\n".join(sub_text)

    else:

        substitution_text = "No substitutions recorded"

    fig.text(
        0.08, 0.115,
        "SUBSTITUTIONS",
        fontsize=11,
        color="white",
        fontweight="bold"
    )

    fig.text(
        0.08, 0.085,
        substitution_text,
        fontsize=8.5,
        color="#e0e0e0",
        linespacing=1.5
    )

    # Legend
    fig.text(
        0.75, 0.085,
        "G = Goal   YC = Yellow card   RC = Red card",
        fontsize=8,
        color="#dddddd"
    )

    plt.subplots_adjust(
        left=0.08,
        right=0.92,
        top=0.90,
        bottom=0.22
    )

    filename = os.path.join(
        OUTPUT_DIR,
        f"{team.lower()}_starting11.png"
    )

    plt.savefig(
        filename,
        dpi=300,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")

    return filename


# ============================================================
# 12. RUN
# ============================================================

if __name__ == "__main__":

    teams = ["Japan", "Netherlands"]

    for team in teams:

        try:
            make_team_graphic(team)

        except Exception as error:

            print(f"\nERROR generating {team}:")
            print(error)

    print("\nFinished.")
    print(f"Check your output folder:\n{OUTPUT_DIR}")
