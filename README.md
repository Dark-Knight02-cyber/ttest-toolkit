# Python T-Test Statistical Toolkit

**Course:** Advanced Statistical Methods & Programming  
**Authors:** Kavin Ganapathy · Keethana Kumbar · Syed Margoobul  
**University:** SRH University

---

## What this toolkit does

A reusable Python class (`StatsToolkit`) that automates the full workflow for three types of t-tests:

| Test | Use case |
|------|----------|
| One-Sample t-Test | Is my sample mean different from a known value? |
| Independent Two-Sample t-Test | Do two unrelated groups differ? (auto Welch correction) |
| Paired t-Test | Did the same subjects change between two conditions? |

For every test the toolkit:
1. Checks assumptions (Shapiro-Wilk normality; Levene's variance test for the two-sample case)
2. Runs the appropriate scipy test
3. Computes the 95% confidence interval
4. Prints a formatted results table
5. Prints an automated plain-English interpretation
6. Displays a matplotlib/seaborn visualisation

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR-USERNAME/ttest-toolkit.git
cd ttest-toolkit
```

### 2. (Recommended) Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Usage

### Run from the terminal
```bash
python stats_toolkit.py
```

You will be asked:
```
Run demo with synthetic data? (Y/N):
```

- **Y** — runs all three tests on built-in synthetic data (great for a quick demonstration)
- **N** — opens the interactive menu where you type in your own data

### Interactive menu
```
Choose your test type:
  1 — One-Sample t-Test
  2 — Independent Two-Sample t-Test
  3 — Paired t-Test
```

Enter values as comma-separated numbers when prompted:
```
Enter values separated by commas (e.g., 23.5, 45, 12.2):
```

### Use as a module in your own script
```python
from stats_toolkit import StatsToolkit
import numpy as np

toolkit = StatsToolkit(alpha=0.05)

# One-sample example
scores = np.random.normal(loc=72, scale=8, size=30)
toolkit.one_sample_ttest(scores, pop_mean=70, label="Exam Scores")

# Two-sample example
drug_a = np.random.normal(loc=55, scale=10, size=25)
drug_b = np.random.normal(loc=62, scale=12, size=25)
toolkit.independent_ttest(drug_a, drug_b, "Drug A", "Drug B")

# Paired example
before = np.random.normal(loc=80, scale=10, size=20)
after  = before - np.random.normal(loc=3, scale=2, size=20)
toolkit.paired_ttest(before, after, "Pre-Diet", "Post-Diet")
```

---

## Project structure

```
ttest-toolkit/
├── stats_toolkit.py    # Main toolkit — StatsToolkit class + entry point
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── .gitignore          # Files excluded from version control
```

---

## Dependencies

- `numpy` — numerical arrays
- `pandas` — data handling for plots
- `matplotlib` / `seaborn` — visualisation
- `scipy` — statistical tests (ttest_1samp, ttest_ind, ttest_rel, shapiro, levene)
- `tabulate` — formatted console tables

---

## AI Use Disclosure

In accordance with university academic integrity policies: AI assistance was used to help design the programmatic architecture, refine statistical algorithms, and improve code formatting and documentation.
