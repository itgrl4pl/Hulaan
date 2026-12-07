# Data directory

Place dataset files here (or update paths in `src/preprocessing.py` / DatasetConfig).

## Expected files

| File | Description | n | Notes |
|------|-------------|---|-------|
| `ibm_hr_attrition.csv` | IBM HR Analytics Employee Attrition | 1,470 | Public Kaggle dataset. 237 attrition (`Yes`) / 1,233 non-attrition. Excluded as non-predictive: `EmployeeCount`, `Over18`, `StandardHours`; excluded as administrative ID: `EmployeeNumber`. |
| `saudi_attrition.xlsx` | Saudi self-report attrition dataset | 1,191 | 35 columns; 515 attrition / 676 non-attrition. Column names contain stray whitespace and non-breaking spaces (normalised on load). Excluded as administrative ID: `ID`. Age is stored as text brackets ("21 to 30", ...). |

Both files are required for the full run. Verified dimensions: IBM 1,470 rows
(1,249 train / 221 test); Saudi 1,191 rows (1,012 train / 179 test).

Note: two Saudi respondents (rows with `ID` 257 and 263) have identical answers
to all 33 survey items. De-duplication is deliberately DISABLED for the Saudi
dataset so both observations are retained and the published sample size remains
1,191 / 515; the duplicate condition is logged in the run log rather than
silently dropping a row.

Update `SAUDI_CONFIG.path` (and column names if needed) in `src/preprocessing.py` to match your local file location.

Do **not** commit real employee data to version control.
