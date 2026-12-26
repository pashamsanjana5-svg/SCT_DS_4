# Task 04: Traffic Accident Analysis

> **Synthetic practice data.** The dataset is randomly generated. Findings are NOT real-world statistics.

## Objective
Find accident patterns by time of day, weather, road condition and place.

## Dataset
`dataset/accidents.csv`, 1500 records: Accident_ID, Date, Time, City, Weather, Road_Condition, Vehicle_Type, Accident_Severity, Location. Rush-hour peaks and higher severity at night and in fog were built into the generator.

## Technologies
Python 3, VS Code

## Libraries
pandas, numpy, matplotlib, seaborn

## Installation
From this task folder:

```bash
pip install -r requirements.txt
```

## How to run
```bash
python main.py
```
The dataset is created automatically if `dataset/` has no CSV file. Results go to `outputs/`.
To regenerate the data, delete the CSV and run again.

## Methodology
1. Extract the hour and group it into Night (0-5), Morning (6-11), Afternoon (12-17) and Evening (18-23).
2. Count accidents by each factor.
3. Use cross-tables for heatmaps.
4. Rank city and location pairs to find hotspots.

## Expected visualizations
- Bar charts for time of day, weather and road condition
- `hourly_histogram.png`
- `weather_road_heatmap.png`, `severity_by_time_heatmap.png`, `city_location_heatmap.png`
- `top_hotspots.png`

Matching CSV tables are saved too.

## Key findings
- Evening had the most accidents (487), then Morning (413).
- Clear weather had the most accidents (808) because it was the most common weather, not necessarily the riskiest.
- Night accidents were more severe: 10.9% fatal versus under 6% at other times.
- The top hotspot was Western Highway, Mumbai (188).

## Conclusion
Counts show where and when accidents are recorded most. Measuring true risk would also need traffic volume data.
