
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mplsoccer import Pitch
from scipy.ndimage import gaussian_filter

# ==========================================
# SETTINGS
# ==========================================

INPUT = "japan_netherlands_events.csv"

PITCH_COLOR = "#123c2c"
HEATMAP_COLOR = "YlOrRd"

GRID_SIZE = 30
SMOOTHING = 1.2

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(INPUT)

required = [
    "team", "player", "event",
    "x", "y", "outcome"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["x"] = pd.to_numeric(df["x"], errors="coerce")
df["y"] = pd.to_numeric(df["y"], errors="coerce")

# Successful passes only
passes = df[
    (df["event"] == "Pass")
    & (df["outcome"] == "Successful")
    & (df["x"].notna())
    & (df["y"].notna())
].copy()

print("Total successful passes:", len(passes))


# ==========================================
# GENERATE TEAM HEATMAPS
# ==========================================

teams = passes["team"].dropna().unique()

for team in teams:

    team_passes = passes[
        passes["team"] == team
    ].copy()

    print(f"\nProcessing {team}")
    print("Successful passes:", len(team_passes))

    pitch = Pitch(
        pitch_type="opta",
        pitch_color=PITCH_COLOR,
        line_color="white",
        line_zorder=2
    )

    fig, ax = pitch.draw(figsize=(14, 9))
    fig.set_facecolor(PITCH_COLOR)

    # 2D histogram of pass starting locations
    bin_statistic = pitch.bin_statistic(
        team_passes["x"],
        team_passes["y"],
        statistic="count",
        bins=(GRID_SIZE, GRID_SIZE)
    )

    # Smooth the heatmap
    heatmap = gaussian_filter(
        bin_statistic["statistic"],
        sigma=SMOOTHING
    )

    # Plot heatmap
    pitch.heatmap(
        {
            **bin_statistic,
            "statistic": heatmap
        },
        ax=ax,
        cmap=HEATMAP_COLOR,
        edgecolors=None,
        alpha=0.85
    )

    ax.set_title(
        f"{team} - Passing Heat Map",
        fontsize=19,
        color="white",
        pad=20
    )

    ax.text(
        0.5,
        -0.025,
        f"Successful passes: {len(team_passes)}",
        transform=ax.transAxes,
        ha="center",
        color="white",
        fontsize=11
    )

    filename = (
        team.lower().replace(" ", "_")
        + "_passing_heatmap.png"
    )

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    print("Saved:", filename)


print("\nPassing heatmaps completed.")
