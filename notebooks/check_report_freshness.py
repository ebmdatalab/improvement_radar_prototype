
### Checks if the report is up to date, and sets a GitHub Actions output variable accordingly.

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from google.api_core.exceptions import NotFound
from google.cloud import bigquery


def check_report_freshness() -> bool:
    """
    Return True if the report is up to date,
    or False if it needs rebuilding.
    """

    # Read the latest month used by the existing HTML report from its JSON file.
    report_path = Path("notebooks/latest-data.json")

    if not report_path.exists():
        print("No existing report date found. Rebuild required.")
        return False

    report_month = json.loads(
        report_path.read_text()
    )["latest_prescribing_data"]

    print(f"Report month: {report_month}")

    # Check whether newer monthly prescribing tables exist in BigQuery.
    #
    # We check individual table names rather than querying normalised_prescribing,
    # which is a view over a large prescribing dataset with several joins.
    # Checking table metadata avoids scanning prescribing records and is cheaper.
    #
    # Monthly tables follow the naming convention prescribing_YYYY_MM.

    client = bigquery.Client()

    year, month = map(int, report_month.split("-"))
    today = datetime.now(timezone.utc)

    # Check whether the report is more than six months behind the current month.
    months_behind = (
        (today.year - year) * 12
        + today.month - month
    )

    if months_behind > 6:
        raise RuntimeError(
            f"Report month ({report_month}) is {months_behind} months behind "
            "the current month. Check whether newer prescribing tables exist "
            "under a different name or whether the BigQuery data pipeline "
            "has changed."
        )

    # Check each subsequent month for a newer prescribing table.
    while (year, month) < (today.year, today.month):
        month += 1
        if month > 12:
            month = 1
            year += 1

        table_id = f"ebmdatalab.hscic.prescribing_{year}_{month:02d}"

        try:
            client.get_table(table_id)
            print(f"New prescribing table found: {table_id}")
            return False

        except NotFound:
            print(f"Table not yet available: {table_id}")

    print("No newer prescribing tables found.")
    return True


def main():
    up_to_date = check_report_freshness()

    if not isinstance(up_to_date, bool):
        raise TypeError("check_report_freshness() must return True or False")

    print(f"Report up to date: {up_to_date}")

    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"up_to_date={str(up_to_date).lower()}\n")


if __name__ == "__main__":
    main()
