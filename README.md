# LabTrace Lite

A small, local educational prototype for a simulated surveillance-camera examination workflow. It connects the applicant's existing Python and database experience to case traceability and a modest workbench-triage experiment.

## Run locally

Requires Python 3.10 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens in a browser. Its SQLite database (`labtrace.db`) is created beside `app.py` on first run. Choose **Case register** and click **Load one fictional demo case** for a complete walkthrough, including an examination, an initial report, and an amendment with both versions retained. Or create a case from **New case**.

## What it demonstrates

- Case intake with a unique item code and a recorded triage recommendation.
- A keyword baseline compared with a TF-IDF + logistic-regression classifier on a fixed, stratified train/test split of hand-written fictional examples.
- An uncertainty hint and mixed-workbench keyword flag so a person can review or override the recommendation. Overrides require a reason.
- Examination records linked to a method version, named examiner, equipment ID, equipment status, finding, and timestamp.
- Versioned report results and an audit history recording actor, action, reason, and time.
- A reviewer role gate for report approval and amendment.

## Evaluation limits

The training corpus is tiny, hand-written, and synthetic. The held-out set has only nine examples, so individual scores can change substantially with a few examples. The evaluation is a learning demonstration, not evidence of operational model performance. It should be expanded with approved, de-identified records and reviewed split design before real use. Always inspect misclassifications and require human review for ambiguous requests.

## Important scope note

This is an **ISO/IEC 17025-informed educational prototype**, not an ISO/IEC 17025-compliant LIMS. The role selector is a workflow demonstration, not authentication or access control. It has no secure deployment, backup/restore validation, instrument integration, electronic signatures, controlled method approval, or validated data protection. Do not enter real case, personal, classified, or sensitive data.

## Suggested demo narration

1. Open the seeded case and trace its item code to the firmware examination, method, examiner, equipment status, and finding.
2. Show report versions 1 and 2 and explain that the original is retained with an amendment reason.
3. Open **Workbench triage evaluation** and compare per-class precision, recall, F1, and held-out accuracy for the model and keyword baseline.
4. Create a fictional mixed request and explain that the recommendation is advisory; an examiner can choose another workbench and record the reason.
