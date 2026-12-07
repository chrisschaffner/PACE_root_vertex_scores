import csv
from collections import Counter

with open("checkpoints/dataset_report.csv") as f:
    rows = list(csv.DictReader(f))

print(Counter(row["status"] for row in rows))

excluded = [
    row for row in rows
    if row["status"] == "EXCLUDED"
]

print("\nExclusion reasons:")
for reason, count in Counter(
    row["details"] for row in excluded
).most_common(20):
    print(f"{count:5d}  {reason}")