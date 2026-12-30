
import pandas as pd
import matplotlib.pyplot as plt
from mplsoccer import Pitch

# Load data
df = pd.read_csv("japan_netherlands_events.csv")

# Filter completed passes
passes = df[
    (df["event"] == "Pass") &
    (df["outcome"] == "Successful")
].copy()

# Plot each team separately
for team in passes["team"].dropna().unique():

    team_passes = passes[passes["team"] == team]

    pitch = Pitch(
        pitch_type="opta",
        pitch_color="#122820",
        line_color="white",
        linewidth=1
    )

    fig, ax = pitch.draw(figsize=(12, 8))

    pitch.arrows(
        team_passes["x"],
        team_passes["y"],
        team_passes["endX"],
        team_passes["endY"],
        ax=ax,
        color="#FFD166",
        width=1.5,
        headwidth=4,
        headlength=4,
        alpha=0.65
    )

    ax.set_title(
        f"{team} — Successful Passes",
        color="white",
        fontsize=18,
        pad=20
    )

    fig.set_facecolor("#122820")

    filename = team.lower().replace(" ", "_") + "_passing_map.png"

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor()
    )

    plt.close()

    print(f"Saved: {filename}")

print("Passing maps generated successfully!")
