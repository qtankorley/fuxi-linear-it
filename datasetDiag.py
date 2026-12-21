
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PATH = PROJECT_ROOT / r"tmp/kuairand-27k/log_random_4_22_to_5_08_27k.csv"

df = pd.read_csv(
    PATH,
    usecols=["user_id", "time_ms"]
)

df["day"] = pd.to_datetime(
    df["time_ms"], unit="ms", utc=True
).dt.floor("D")

# Include every calendar day, including days with zero random exposures.
days = pd.date_range(
    "2022-04-22", "2022-05-08", freq="D", tz="UTC"
)

users = np.sort(df["user_id"].unique())

daily = (
    df.groupby(["user_id", "day"])
      .size()
      .unstack(fill_value=0)
      .reindex(index=users, columns=days, fill_value=0)
)

print("Users:", len(users))
print("Total random exposures:", int(daily.to_numpy().sum()))
print("\nTotal exposures per user:")
print(daily.sum(axis=1).describe(
    percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]
))

for window in [1, 3, 7]:
    # Sum every possible consecutive window for each user.
    counts = np.stack([
        daily.to_numpy()[:, i:i + window].sum(axis=1)
        for i in range(len(days) - window + 1)
    ], axis=1)

    flat = counts.ravel()

    print(f"\n{'=' * 50}")
    print(f"{window}-DAY ROLLING WINDOWS")
    print(f"{'=' * 50}")

    print("Total windows:", len(flat))
    for threshold in [1, 3, 5, 10]:
        print(
            f"Windows with >= {threshold} observations: "
            f"{(flat >= threshold).mean():.1%}"
        )

    # Does a user have at least one sufficiently populated window?
    for threshold in [3, 5, 10]:
        eligible = (counts >= threshold).any(axis=1)
        print(
            f"Users with at least one window >= {threshold}: "
            f"{eligible.mean():.1%}"
        )

    print("Median observations per window:", np.median(flat))
    print("90th percentile:", np.percentile(flat, 90))

for window in [1, 3, 7]:
    counts = np.stack([
        daily.to_numpy()[:, i:i + window].sum(axis=1)
        for i in range(len(days) - window + 1)
    ], axis=1)

    print(f"\n{'=' * 50}")
    print(f"{window}-DAY PER-USER COVERAGE")
    print(f"{'=' * 50}")

    # Fraction of each user's windows with enough observations.
    for threshold in [3, 5, 10]:
        coverage = (counts >= threshold).mean(axis=1)

        print(f"\nThreshold: {threshold}")
        print("Median user coverage:", np.median(coverage))
        print("25th percentile:", np.percentile(coverage, 25))
        print("10th percentile:", np.percentile(coverage, 10))

        for required_coverage in [0.5, 0.75, 0.9]:
            eligible = (coverage >= required_coverage).mean()
            print(
                f"Users with >= {required_coverage:.0%} "
                f"of windows meeting threshold: {eligible:.1%}"
            )