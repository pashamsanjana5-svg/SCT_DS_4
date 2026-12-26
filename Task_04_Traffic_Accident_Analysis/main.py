"""Task 04: Traffic Accident Analysis (SYNTHETIC practice data)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "accidents.csv"
OUT = BASE / "outputs"
PERIODS = ["Night", "Morning", "Afternoon", "Evening"]
SEVERITY = ["Minor", "Serious", "Fatal"]
PLACES = {
    "Hyderabad": ["Ring Road", "Market Area", "Tech Park Junction", "Bus Station"],
    "Mumbai": ["Western Highway", "Station Road", "Sea Link Exit", "Market Area"],
    "Delhi": ["Ring Road", "Central Circle", "Flyover", "School Zone"],
    "Bengaluru": ["Tech Park Junction", "Outer Ring Road", "Bus Station", "Flyover"],
}


def generate_data(rows=1500):
    """Create synthetic accidents with busier rush hours."""
    rng = np.random.default_rng(42)
    weights = np.ones(24)
    weights[[8, 9, 10]] = 2.5   # morning rush
    weights[[17, 18, 19, 20]] = 3.0  # evening rush
    hour = rng.choice(24, rows, p=weights / weights.sum())
    minute = rng.integers(0, 60, rows)

    weather = rng.choice(["Clear", "Rainy", "Foggy", "Cloudy"], rows, p=[0.55, 0.22, 0.08, 0.15])
    road = []
    for w in weather:  # road condition depends on the weather
        if w == "Rainy":
            road.append(rng.choice(["Wet", "Potholed"], p=[0.8, 0.2]))
        else:
            road.append(rng.choice(["Dry", "Potholed", "Under Construction"], p=[0.8, 0.12, 0.08]))

    city = rng.choice(list(PLACES), rows, p=[0.25, 0.3, 0.28, 0.17])
    location = [rng.choice(PLACES[c], p=[0.4, 0.25, 0.2, 0.15]) for c in city]

    severity = []
    for h, w in zip(hour, weather):  # worse at night and in fog
        serious, fatal = 0.25, 0.05
        if h < 6 or h >= 22:
            serious, fatal = serious + 0.08, fatal + 0.07
        if w == "Foggy":
            serious, fatal = serious + 0.08, fatal + 0.05
        severity.append(rng.choice(SEVERITY, p=[1 - serious - fatal, serious, fatal]))

    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, rows), unit="D")
    pd.DataFrame({
        "Accident_ID": range(1, rows + 1),
        "Date": dates.strftime("%Y-%m-%d"),
        "Time": [f"{h:02d}:{m:02d}" for h, m in zip(hour, minute)],
        "City": city,
        "Weather": weather,
        "Road_Condition": road,
        "Vehicle_Type": rng.choice(["Two-Wheeler", "Car", "Bus", "Truck", "Auto"], rows,
                                   p=[0.42, 0.3, 0.07, 0.11, 0.1]),
        "Accident_Severity": severity,
        "Location": location,
    }).to_csv(DATA, index=False)


def load_data():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        generate_data()
    df = pd.read_csv(DATA)
    needed = {"Accident_ID", "Date", "Time", "City", "Weather", "Road_Condition",
              "Vehicle_Type", "Accident_Severity", "Location"}
    if needed - set(df.columns):
        raise ValueError(f"Dataset is missing columns: {needed - set(df.columns)}")
    df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M").dt.hour
    # 0-5 Night, 6-11 Morning, 12-17 Afternoon, 18-23 Evening
    df["Time_of_Day"] = pd.cut(df["Hour"], bins=[-1, 5, 11, 17, 23], labels=PERIODS)
    return df


def save_chart(filename, title):
    plt.title(f"{title} (synthetic data)")
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=150)
    plt.close()


def count_chart(df, column, filename, order=None):
    """Count accidents by one column, save the table and a bar chart."""
    counts = df[column].value_counts()
    if order:
        counts = counts.reindex(order, fill_value=0)
    counts.rename("Accidents").to_csv(OUT / f"{filename}.csv", index_label=column)
    print(f"\nAccidents by {column}:\n{counts.to_string()}")
    plt.figure(figsize=(8, 5))
    sns.barplot(x=counts.index.astype(str), y=counts.values)
    plt.ylabel("Accidents")
    save_chart(f"{filename}.png", f"Accidents by {column}")


def heatmap(table, filename, title):
    table.to_csv(OUT / f"{filename}.csv")
    plt.figure(figsize=(10, 6))
    sns.heatmap(table, annot=True, fmt="g", cmap="YlOrRd")
    save_chart(f"{filename}.png", title)


def hotspots(df):
    spots = df.groupby(["City", "Location"]).size().reset_index(name="Accidents")
    spots = spots.sort_values("Accidents", ascending=False)
    spots.to_csv(OUT / "hotspots.csv", index=False)
    top = spots.head(10)
    print("\nTop hotspots:\n" + top.to_string(index=False))
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top["Accidents"], y=top["City"] + " - " + top["Location"])
    plt.ylabel("")
    save_chart("top_hotspots.png", "Top 10 Hotspots")
    heatmap(pd.crosstab(df["City"], df["Location"]), "city_location_heatmap", "City vs Location")


def main():
    try:
        OUT.mkdir(exist_ok=True)
        sns.set_theme(style="whitegrid")
        df = load_data()

        count_chart(df, "Time_of_Day", "accidents_by_time", PERIODS)
        count_chart(df, "Weather", "accidents_by_weather")
        count_chart(df, "Road_Condition", "accidents_by_road")

        plt.figure(figsize=(9, 5))
        sns.histplot(df["Hour"], bins=range(25))
        save_chart("hourly_histogram.png", "Accidents by Hour")

        heatmap(pd.crosstab(df["Weather"], df["Road_Condition"]),
                "weather_road_heatmap", "Weather vs Road Condition")
        severity = pd.crosstab(df["Time_of_Day"], df["Accident_Severity"],
                               normalize="index") * 100
        severity = severity.reindex(columns=SEVERITY).round(1)
        print("\nSeverity % by time of day:\n" + severity.to_string())
        heatmap(severity, "severity_by_time_heatmap", "Severity % by Time of Day")

        hotspots(df)
        print(f"\nDone. Results saved in {OUT}")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
