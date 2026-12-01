
### Checks if the report is up to date, and sets a GitHub Actions output variable accordingly.

import json
import os
from datetime import datetime, timezone
from pathlib import Path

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

    # Read the latest available prescribing month from BigQuery table names.
    #
    # We query INFORMATION_SCHEMA rather than normalised_prescribing because
    # the latter is a view over a large prescribing dataset with several joins.
    # Reading table metadata is substantially faster and cheaper than scanning
    # prescribing records just to identify the latest available month.
    #
    # Monthly source tables follow the naming convention prescribing_YYYY_MM.

    client = bigquery.Client()

    query = """
        SELECT
          REPLACE(SUBSTR(table_name, 13), '_', '-') AS latest_month
        FROM `ebmdatalab.hscic.INFORMATION_SCHEMA.TABLES`
        WHERE REGEXP_CONTAINS(
            table_name,
            r'^prescribing_[0-9]{4}_(0[1-9]|1[0-2])$'
        )
          AND table_type = 'BASE TABLE'
        ORDER BY table_name DESC
        LIMIT 1
    """

    result = list(client.query(query).result())

    if not result:
        raise ValueError(
            "No monthly prescribing tables found in BigQuery. "
            "Check whether the table naming convention has changed."
        )

    latest_data_month = result[0].latest_month

    print(f"Latest available data month: {latest_data_month}")

    # Check whether the latest prescribing table is more than six months old.
    # If so, the BigQuery table naming convention or data pipeline may have changed.
    latest_year, latest_month = map(int, latest_data_month.split("-"))
    today = datetime.now(timezone.utc)

    months_behind = (
        (today.year - latest_year) * 12
        + today.month - latest_month
    )

    if months_behind > 6:
        raise RuntimeError(
            f"Latest prescribing table is {months_behind} months old "
            f"({latest_data_month}). Check whether newer prescribing tables "
            "exist under a different name or whether the BigQuery data "
            "pipeline has changed."
        )

    # Compare the two months.
    return report_month == latest_data_month


def main():
    up_to_date = check_report_freshness()

    if not isinstance(up_to_date, bool):
        raise TypeError("check_report_freshness() must return True or False")

    print(f"Report up to date: {up_to_date}")

    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"up_to_date={str(up_to_date).lower()}\n")


if __name__ == "__main__":
    main()
