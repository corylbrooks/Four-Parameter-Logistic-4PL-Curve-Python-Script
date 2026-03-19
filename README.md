# Four-Parameter-Logistic-4PL-Curve-Python-Script
A simple python script to fit replicate data to a 4-parameter logistic curve.
# 4PL_fit.py README

## What this script does

`4PL_fit.py` reads a CSV file containing:
- one **x** column, interpreted as **log concentration**
- one **y** column or multiple **replicate y** columns

It then:
- fits the data to a **4-parameter logistic (4PL)** curve
- supports either a **single response column** or **multiple replicate columns**
- calculates **mean**, **standard deviation**, and **N** for each x value when replicates are present
- writes a **summary CSV** containing those replicate statistics
- saves a **plot** showing the mean +/- SD error bars and the fitted 4PL curve
- saves a **text report** containing best-fit values, 95% confidence intervals, and goodness-of-fit statistics

By default, the graph axis labels are taken from the CSV column headers.

## Files needed

Put these in the same folder:
- `4PL_fit.py`
- your data file, for example `data.csv`

## Mac setup

Open **Terminal** and go to the folder containing the script and CSV:

```bash
cd /path/to/your/folder
```

Check that Python 3 is installed:

```bash
python3 --version
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install numpy pandas scipy matplotlib
```

## Running the script

Basic usage:

```bash
python 4PL_fit.py data.csv
```

Specify the x column:

```bash
python 4PL_fit.py data.csv --xcol "Log Concentration"
```

Specify replicate columns explicitly:

```bash
python 4PL_fit.py data.csv --xcol "Log Concentration" --ycols Rep1 Rep2 Rep3
```

Single-y-column input:

```bash
python 4PL_fit.py data.csv --xcol x --ycol y
```

Custom output prefix:

```bash
python 4PL_fit.py data.csv --outprefix assay1
```

Optional manual axis labels:

```bash
python 4PL_fit.py data.csv --xlabel "log concentration (M)" --ylabel "% inhibition"
```

## Output files

For `data.csv`, the script creates:
- `data_4pl_fit.png`
- `data_4pl_fit_report.txt`
- `data_replicate_summary.csv`

If `--outprefix assay1` is used, it creates:
- `assay1_4pl_fit.png`
- `assay1_4pl_fit_report.txt`
- `assay1_replicate_summary.csv`

## Example CSV formats

Single response column:

```csv
Log Concentration,Response
-9.0,2.1
-8.5,3.4
-8.0,5.8
```

Replicate response columns:

```csv
Log Concentration,Rep1,Rep2,Rep3
-9.0,2.0,2.3,2.1
-8.5,3.1,3.5,3.6
-8.0,5.4,5.9,6.1
```

## After you finish

Deactivate the virtual environment:

```bash
deactivate
```
