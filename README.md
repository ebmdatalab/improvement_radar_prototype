
# Improvement Radar

The Improvement Radar is an experimental tool for identifying interesting changes in NHS prescribing patterns over time.

It highlights changes in prescribing that may warrant further investigation, helping users explore variation and potential opportunities for improvement. The results are intended for advanced users and should not be interpreted as evidence of inappropriate prescribing without further investigation.

This repository is used to generate the Improvement Radar HTML report using a Jupyter notebook and prescribing data retrieved from BigQuery. Once verified, the generated HTML is moved into the OpenPrescribing repository and made available at [https://openprescribing.net/labs/sicbl-improvement-radar/](https://openprescribing.net/labs/sicbl-improvement-radar/).

## Files

The main files are:

- `notebooks/sicbl-improvement-radar.ipynb`: Jupyter notebook containing the analysis and report generation.
- `notebooks/sicbl-improvement-radar.html`: Generated HTML report.
- `notebooks/latest-data.json`: Latest prescribing data month included in the report, in `YYYY-MM` format.
- `notebooks/check_report_freshness.py`: Checks whether the report needs updating.
- `.github/workflows/build-improvement-radar.yml`: GitHub Actions workflow for generating and committing the report.

## Running JupyterLab locally

You will need Git and Docker installed. See [`INSTALLATION_GUIDE.md`](INSTALLATION_GUIDE.md) for instructions.

Windows and Linux users should run the `jupyter-lab` file. macOS users should run `jupyter-lab-mac-os` instead.

This builds a Docker image containing the required software, starts a JupyterLab server and provides a link to access it.

The initial setup may take some time. Subsequent runs should be faster.

For further development instructions, see [`DEVELOPERS.md`](DEVELOPERS.md).

## Automated report updates

The report is generated using GitHub Actions.

The workflow is configured to run automatically at 10am UK time each day. It first checks whether newer prescribing data is available and only rebuilds the report when necessary.

The workflow can also be started manually from the repository's **Actions** tab. A **Force refresh** option allows the report to be rebuilt even when the prescribing data has not changed. This is useful after changes to the notebook or report formatting.

### Checking for new prescribing data

The freshness check is implemented in `notebooks/check_report_freshness.py`.

It compares:

1. The latest prescribing month included in the existing report, read from `notebooks/latest-data.json`.
2. The latest available prescribing month in BigQuery.

The BigQuery check uses `ebmdatalab.hscic.INFORMATION_SCHEMA.TABLES` to identify the most recent monthly prescribing table, following the naming convention `prescribing_YYYY_MM`.

This approach is used instead of querying `normalised_prescribing`, which is a view over a large prescribing dataset with several joins. Reading table metadata avoids scanning prescribing records and is substantially faster and cheaper.

The check assumes that the existence of a monthly prescribing table indicates that the corresponding data is available for analysis.

As a safeguard, the workflow fails if the latest monthly prescribing table is more than six months behind the current calendar month. This may indicate a delay in data publication or a change to the BigQuery data pipeline or table naming convention.

### Generating the report

If newer data is available, or Force refresh is selected, the workflow:

1. Builds the Docker image.
2. Executes `sicbl-improvement-radar.ipynb`.
3. Converts the executed notebook to HTML.
4. Adds the custom stylesheet.
5. Validates the generated HTML and JSON files.
6. Commits and pushes the generated files if they have changed.

The notebook generates `latest-data.json` using the same latest prescribing month displayed in the HTML report.

For example:

    {
      "latest_prescribing_data": "2026-09"
    }

The date is stored in `YYYY-MM` format because the prescribing data is reported monthly.

If notebook execution, HTML generation or validation fails, the workflow does not commit the generated files.

The generated HTML is reviewed before being transferred to the OpenPrescribing repository for publication. This publication step is separate from the automated report generation workflow.

### BigQuery authentication

The workflow uses a GitHub Actions secret named `BQ_SERVICE_ACCOUNT` to authenticate with BigQuery.

The service account credentials are written to a temporary file during execution and removed afterwards.

The freshness check uses the `google-cloud-bigquery` Python package and authenticates through the `GOOGLE_APPLICATION_CREDENTIALS` environment variable.

Credentials must not be committed to the repository.

## Interpreting the results

The Improvement Radar identifies changes in prescribing patterns that may be of interest, but these changes are not necessarily inappropriate.

Variation may reflect differences in patient populations, clinical practice, local policies, guidelines or other factors. Results should be interpreted in context and investigated further where appropriate.

The tool is experimental, and the relevance of individual findings has not been established.

## Feedback

We welcome feedback on the Improvement Radar and how it is being used.

Please contact bennett@phc.ox.ac.uk. Do not include patient-identifiable information.

## Citation

If using the Improvement Radar in research or publications, please cite the relevant report or repository, including the version or date accessed.
