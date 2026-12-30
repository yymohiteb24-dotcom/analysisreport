
import pandas as pd
import matplotlib.pyplot as plt
from mplsoccer import Pitch

df = pd.read_csv("japan_netherlands_events.csv")

# Extract shots
shots = df[df["isShot"] == True].copy()

print("Total shots:", len(shots))
print(shots.groupby(["team", "event"]).size())

# Plot each team
for team in shots["team"].dropna().unique():

    team_shots = shots[shots["team"] == team]

    pitch = Pitch(
        pitch_type="opta",
        pitch_color="#122820",
        line_color="white",
        linewidth=1
    )

    fig, ax = pitch.draw(figsize=(12, 8))

    # Goals
    goals = team_shots[team_shots["isGoal"] == True]

    # Non-goal shots
    other_shots = team_shots[team_shots["isGoal"] != True]

    # Plot non-goal shots
    pitch.scatter(
        other_shots["x"],
        other_shots["y"],
        ax=ax,
        s=100,
        color="#FFD166",
        edgecolors="white",
        linewidth=1,
        label="Non-goal shots"
    )

    # Plot goals
    pitch.scatter(
        goals["x"],
        goals["y"],
        ax=ax,
        s=180,
        color="#00E676",
        edgecolors="white",
        linewidth=1.5,
        marker="*",
        label="Goals"
    )

    ax.set_title(
        f"{team} — Shot Map",
        color="white",
        fontsize=18,
        pad=20
    )

    ax.legend(loc="upper left", facecolor="#122820",
              labelcolor="white")

    fig.set_facecolor("#122820")

    filename = team.lower().replace(" ", "_") + "_shot_map.png"

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor()
    )

    plt.close()

    print("Saved:", filename)

print("Shot maps generated!")
