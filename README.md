# LabTrace Lite

I made this small project while learning how software can help keep lab work organized. I am still getting familiar with the tools and with ISO/IEC 17025, so this is a learning demo, not a finished lab system.

The app lets me enter a fictional case, add examination notes, save report versions, and review a basic activity history. I also tried a simple text based suggestion for routing a request to a workbench. It uses made up examples, and a person should review any suggestion.

## Run it locally

You need Python 3.10 or newer.

```powershell
py -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. Choose **Case register** and select **Load one fictional demo case** to look through the example, including its examination and report history. You can also make a new fictional case.

## What I used

Python, Streamlit, and SQLite. The workbench suggestion is an experiment with a small set of synthetic examples, so it should not be treated as a reliable prediction.

## A note on scope

This is an educational prototype informed by a few lab record keeping ideas. It is **not ISO/IEC 17025 compliant** and should not be used to store real lab, personal, or sensitive information. The role selector is only part of the demo and does not provide secure user accounts or access control.
