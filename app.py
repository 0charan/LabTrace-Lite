"""LabTrace Lite: an educational, local-only LIMS workflow prototype."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "labtrace.db"
LABELS = ("Hardware", "Firmware", "Software")
METHODS = {
    "Hardware": ["HW-01 v1.0 — Visual and connector inspection", "HW-02 v1.0 — Power and I/O checks"],
    "Firmware": ["FW-01 v1.0 — Firmware identification", "FW-02 v1.0 — Configuration review"],
    "Software": ["SW-01 v1.0 — Application behavior review", "SW-02 v1.0 — Data handling review"],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize() -> None:
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS cases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_code TEXT NOT NULL UNIQUE,
            item_name TEXT NOT NULL,
            request_text TEXT NOT NULL,
            triage_label TEXT NOT NULL,
            triage_method TEXT NOT NULL,
            triage_confidence REAL NOT NULL,
            triage_override_reason TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'Received',
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS examinations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL REFERENCES cases(id),
            workbench TEXT NOT NULL,
            finding TEXT NOT NULL,
            method_version TEXT NOT NULL,
            examiner TEXT NOT NULL,
            equipment_id TEXT NOT NULL,
            equipment_status TEXT NOT NULL,
            examined_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL REFERENCES cases(id),
            version INTEGER NOT NULL,
            result_text TEXT NOT NULL,
            reason TEXT NOT NULL,
            author TEXT NOT NULL,
            approved_by TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE(case_id, version)
        );
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL REFERENCES cases(id),
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            reason TEXT NOT NULL,
            happened_at TEXT NOT NULL
        );
        """)


def audit(db: sqlite3.Connection, case_id: int, actor: str, action: str, reason: str) -> None:
    db.execute("INSERT INTO audit_log(case_id, actor, action, reason, happened_at) VALUES(?,?,?,?,?)",
               (case_id, actor, action, reason, utc_now()))


@st.cache_resource
def make_model():
    # Fictional, hand-written examples for a demo; not operational laboratory data.
    examples = {
        "Hardware": [
            "camera will not power on and the connector pins look bent",
            "inspect the surveillance unit casing for cracks and physical damage",
            "check whether the camera lens is loose and the mounting bracket is stable",
            "measure voltage at the power input and inspect the circuit board",
            "the network port is damaged and the device loses its cable connection",
            "test the physical buttons and indicator lights on the camera",
            "examine the sensor board for corrosion and damaged solder joints",
            "verify the device enclosure and inspect the power adapter output",
            "camera overheats during operation; inspect fan and thermal components",
            "check the storage card slot and physical interface for damage",
            "the microphone jack is loose; test the audio input connector",
            "inspect the battery compartment and confirm the hardware revision",
        ],
        "Firmware": [
            "identify the installed firmware version and verify its signature",
            "camera bootloader appears corrupted; review firmware recovery behavior",
            "compare the device firmware hash against the supplied reference",
            "inspect firmware update package and record the version string",
            "review embedded configuration and boot sequence on the surveillance device",
            "check whether the camera firmware accepts an unsigned update image",
            "extract firmware version and document the build identifier",
            "the device resets after firmware upgrade; examine update logs",
            "review embedded software image and bootloader configuration",
            "verify firmware checksum and compare release metadata",
            "inspect the firmware update process and recovery partition",
            "camera clock resets after reboot; examine embedded firmware settings",
        ],
        "Software": [
            "review the desktop application export of recorded camera footage",
            "test whether the viewer displays an error when opening image files",
            "inspect application logs for failures while exporting stored video",
            "assess access controls in the camera management application",
            "verify whether the software preserves timestamps in exported recordings",
            "review the mobile app connection workflow and error messages",
            "test search and playback functions in the surveillance application",
            "check if the application stores user credentials securely",
            "inspect the database export generated by the video management tool",
            "review image storage path handling in the desktop viewer",
            "the monitoring application crashes when loading a recording",
            "assess report generation and data handling in the camera software",
        ],
    }
    texts, targets = [], []
    for label, rows in examples.items():
        for row in rows:
            texts.append(row)
            targets.append(label)
    x_train, x_test, y_train, y_test = train_test_split(
        texts, targets, test_size=0.25, random_state=17, stratify=targets
    )
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
                          LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "report": classification_report(y_test, pred, labels=list(LABELS), output_dict=True, zero_division=0),
        "n_train": len(x_train), "n_test": len(x_test),
        "test_texts": x_test, "test_targets": y_test, "test_predictions": pred,
    }
    return model, metrics


KEYWORDS = {
    "Hardware": ("connector", "casing", "physical", "power", "lens", "circuit", "port", "sensor", "battery", "bracket", "voltage", "damage"),
    "Firmware": ("firmware", "bootloader", "embedded", "signature", "checksum", "version", "upgrade", "update", "boot", "hash", "image"),
    "Software": ("application", "software", "viewer", "export", "logs", "access control", "playback", "database", "crashes", "app", "storage", "timestamp"),
}


def keyword_baseline(text: str) -> tuple[str, float]:
    lower = text.lower()
    scores = {label: sum(lower.count(term) for term in terms) for label, terms in KEYWORDS.items()}
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    total = sum(scores.values())
    return (ordered[0][0], ordered[0][1] / total) if total else ("Software", 0.0)


def recommend(text: str, model) -> tuple[str, float, str]:
    probs = model.predict_proba([text])[0]
    classes = model.classes_
    order = probs.argsort()[::-1]
    label, conf = str(classes[order[0]]), float(probs[order[0]])
    margin = conf - float(probs[order[1]])
    active_workbenches = [label for label, terms in KEYWORDS.items()
                          if sum(text.lower().count(term) for term in terms) > 0]
    if len(active_workbenches) > 1:
        return label, conf, "Mixed-workbench terms detected — human review required"
    if conf < 0.48 or margin < 0.12:
        return label, conf, "Human review suggested (low confidence or close alternatives)"
    return label, conf, "Model recommendation"


def main() -> None:
    st.set_page_config(page_title="LabTrace Lite", page_icon="🔬", layout="wide")
    initialize()
    model, metrics = make_model()
    st.title("🔬 LabTrace Lite")
    st.caption("A local educational prototype for traceable examination records and human-reviewed workbench triage.")
    st.info("Demo only: fictional data, sample methods, and a simulated role switcher. This is not an ISO/IEC 17025-compliant or security-validated LIMS.")

    with st.sidebar:
        st.header("Demo identity")
        role = st.selectbox("Switch role", ["Examiner", "Quality reviewer"])
        actor = st.text_input("Name", "Demo Examiner" if role == "Examiner" else "Demo Reviewer")
        st.caption("Role selection demonstrates workflow gates; it is not authentication.")
        page = st.radio("Workspace", ["Case register", "New case", "Workbench triage evaluation"])

    if page == "New case":
        st.subheader("Register an examination request")
        with st.form("new_case"):
            item_code = st.text_input("Unique item code", placeholder="CAM-2026-001")
            item_name = st.text_input("Item", placeholder="Simulated surveillance camera")
            request_text = st.text_area("Request description", placeholder="Example: verify firmware version and review exported image storage")
            submitted = st.form_submit_button("Preview workbench recommendation")
        if submitted:
            if not item_code.strip() or not item_name.strip() or not request_text.strip():
                st.error("Enter an item code, item name, and request description.")
            else:
                label, conf, note = recommend(request_text, model)
                st.session_state["case_preview"] = (item_code.strip(), item_name.strip(), request_text.strip(), label, conf, note)
        preview = st.session_state.get("case_preview")
        if preview:
            item_code, item_name, request_text, label, conf, note = preview
            base_label, _ = keyword_baseline(request_text)
            st.write(f"**Suggested:** {label} · {conf:.0%} confidence · {note}")
            st.write(f"Keyword baseline suggests: **{base_label}**")
            with st.form("confirm_case"):
                st.caption("Confirm or override the suggestion. A reason is retained when you override it.")
                final_label = st.selectbox("Assigned workbench", LABELS, index=LABELS.index(label))
                override_reason = st.text_input("Override reason (required if changed)")
                confirm = st.form_submit_button("Create case")
            if confirm:
                if final_label != label and not override_reason.strip():
                    st.error("Enter why the recommendation was overridden.")
                else:
                    try:
                        with connect() as db:
                            cur = db.execute("""INSERT INTO cases(item_code,item_name,request_text,triage_label,triage_method,triage_confidence,triage_override_reason,created_by,created_at)
                                              VALUES(?,?,?,?,?,?,?,?,?)""",
                                             (item_code, item_name, request_text, final_label,
                                              "TF-IDF logistic regression", conf, override_reason.strip(), actor, utc_now()))
                            case_id = cur.lastrowid
                            audit(db, case_id, actor, "Case registered", override_reason.strip() or "Initial triage recorded")
                        st.session_state.pop("case_preview", None)
                        st.success(f"Case {item_code} created.")
                    except sqlite3.IntegrityError:
                        st.error("That item code already exists. Choose a unique code.")

    elif page == "Workbench triage evaluation":
        st.subheader("Workbench recommendation: small synthetic evaluation")
        st.write("TF-IDF + logistic regression is compared with a transparent keyword baseline using a held-out split of fictional examples.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Synthetic training examples", metrics["n_train"])
        c2.metric("Held-out examples", metrics["n_test"])
        c3.metric("Classifier macro F1", f"{metrics['macro_f1']:.2f}")
        rows = []
        for text, actual, pred in zip(metrics["test_texts"], metrics["test_targets"], metrics["test_predictions"]):
            base, _ = keyword_baseline(text)
            rows.append({"Request (fictional)": text, "Actual": actual, "Keyword": base, "TF-IDF model": pred})
        eval_df = pd.DataFrame(rows)
        baseline_acc = accuracy_score(eval_df["Actual"], eval_df["Keyword"])
        model_acc = accuracy_score(eval_df["Actual"], eval_df["TF-IDF model"])
        st.write(f"Held-out accuracy — keyword baseline: **{baseline_acc:.0%}** · TF-IDF model: **{model_acc:.0%}**")
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
        report_rows = []
        for label in LABELS:
            item = metrics["report"][label]
            report_rows.append({"Workbench": label, "Precision": item["precision"], "Recall": item["recall"], "F1": item["f1-score"], "Support": int(item["support"])})
        st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
        st.caption("Small synthetic test set; scores are illustrative and do not establish real-world performance. Mixed requests and uncertain predictions need examiner review.")

    else:
        st.subheader("Case register")
        with connect() as db:
            cases = db.execute("SELECT * FROM cases ORDER BY id DESC").fetchall()
        if not cases:
            st.warning("No cases yet. Create a fictional case from **New case** or use the sample case below.")
            if st.button("Load one fictional demo case"):
                with connect() as db:
                    cur = db.execute("""INSERT OR IGNORE INTO cases(item_code,item_name,request_text,triage_label,triage_method,triage_confidence,status,created_by,created_at)
                                      VALUES(?,?,?,?,?,?,?,?,?)""",
                                     ("DEMO-CAM-001", "Simulated surveillance camera", "Identify firmware version and review image export from viewer application", "Firmware", "Manual demo seed", 0.62, "Received", "Demo", utc_now()))
                    case_id = db.execute("SELECT id FROM cases WHERE item_code='DEMO-CAM-001'").fetchone()[0]
                    if not db.execute("SELECT 1 FROM examinations WHERE case_id=?", (case_id,)).fetchone():
                        db.execute("INSERT INTO examinations(case_id,workbench,finding,method_version,examiner,equipment_id,equipment_status,examined_at) VALUES(?,?,?,?,?,?,?,?)",
                                   (case_id, "Firmware", "Recorded firmware identifier FW-DEMO-1.2.3; image export review noted timestamp metadata for follow-up.", "FW-01 v1.0 — Firmware identification", "Demo Examiner", "EQ-DEMO-01", "In calibration / serviceable", utc_now()))
                        db.execute("INSERT INTO reports(case_id,version,result_text,reason,author,approved_by,created_at) VALUES(?,?,?,?,?,?,?)",
                                   (case_id, 1, "Firmware identifier recorded as FW-DEMO-1.2.3. Image export metadata requires further review.", "Initial simulated report", "Demo Reviewer", "Demo Reviewer", utc_now()))
                        db.execute("INSERT INTO reports(case_id,version,result_text,reason,author,approved_by,created_at) VALUES(?,?,?,?,?,?,?)",
                                   (case_id, 2, "Firmware identifier recorded as FW-DEMO-1.2.3. Image export metadata was reviewed; timestamps were present in the sample export.", "Amended simulated report after metadata review; version 1 retained unchanged.", "Demo Reviewer", "Demo Reviewer", utc_now()))
                        db.execute("UPDATE cases SET status='Reported' WHERE id=?", (case_id,))
                    audit(db, case_id, "Demo", "Case registered / sample loaded", "Fictional starter record; includes an examination and two preserved report versions")
                st.rerun()
        else:
            df = pd.DataFrame([dict(row) for row in cases])
            st.dataframe(df[["item_code", "item_name", "triage_label", "triage_method", "triage_confidence", "status", "created_at"]], use_container_width=True, hide_index=True)
            selected_code = st.selectbox("Open case", [row["item_code"] for row in cases])
            with connect() as db:
                case = db.execute("SELECT * FROM cases WHERE item_code=?", (selected_code,)).fetchone()
                exams = db.execute("SELECT * FROM examinations WHERE case_id=? ORDER BY id", (case["id"],)).fetchall()
                reports = db.execute("SELECT * FROM reports WHERE case_id=? ORDER BY version", (case["id"],)).fetchall()
                events = db.execute("SELECT * FROM audit_log WHERE case_id=? ORDER BY id", (case["id"],)).fetchall()
            st.markdown(f"### {case['item_code']} · {case['item_name']}")
            st.write("**Request:**", case["request_text"])
            st.write(f"**Triage:** {case['triage_label']} via {case['triage_method']} ({case['triage_confidence']:.0%})")
            if case["triage_override_reason"]:
                st.write("**Override reason:**", case["triage_override_reason"])

            st.markdown("#### Examination record")
            if role == "Examiner":
                bench = st.selectbox("Workbench", LABELS, index=LABELS.index(case["triage_label"]),
                                     key=f"exam_bench_{case['id']}")
                method = st.selectbox("Method version", METHODS[bench],
                                      key=f"exam_method_{case['id']}_{bench}")
                with st.form("examination"):
                    equipment = st.text_input("Equipment ID", "EQ-DEMO-01")
                    equipment_status = st.selectbox("Equipment status on examination date", ["In calibration / serviceable", "Out of service", "Status unknown"])
                    finding = st.text_area("Observation / finding")
                    save_exam = st.form_submit_button("Save examination record")
                if save_exam:
                    if not finding.strip() or not equipment.strip():
                        st.error("Enter an observation and equipment ID.")
                    else:
                        with connect() as db:
                            db.execute("INSERT INTO examinations(case_id,workbench,finding,method_version,examiner,equipment_id,equipment_status,examined_at) VALUES(?,?,?,?,?,?,?,?)",
                                       (case["id"], bench, finding.strip(), method, actor, equipment.strip(), equipment_status, utc_now()))
                            db.execute("UPDATE cases SET status='Examined' WHERE id=?", (case["id"],))
                            audit(db, case["id"], actor, "Examination recorded", f"{bench}; {method}; equipment {equipment.strip()} ({equipment_status})")
                        st.success("Examination saved with its method, examiner, equipment status, and timestamp.")
                        st.rerun()
            for exam in exams:
                with st.container(border=True):
                    st.write(f"**{exam['workbench']} · {exam['method_version']}** — {exam['examined_at']}")
                    st.write(exam["finding"])
                    st.caption(f"Examiner: {exam['examiner']} · Equipment: {exam['equipment_id']} · Status: {exam['equipment_status']}")

            st.markdown("#### Report versions")
            for report in reports:
                with st.container(border=True):
                    st.write(f"**Version {report['version']}** · {report['created_at']} · Author: {report['author']} · Approved by: {report['approved_by'] or 'Pending'}")
                    st.write(report["result_text"])
                    st.caption("Reason / change note: " + report["reason"])
            if role == "Quality reviewer":
                prior_result = reports[-1]["result_text"] if reports else ""
                with st.form("report"):
                    st.caption("Each save creates a new version; earlier versions remain in the record.")
                    new_result = st.text_area("Report result / amendment", value=prior_result)
                    change_reason = st.text_input("Reason for issue or amendment")
                    approve = st.checkbox("I approve this report version")
                    save_report = st.form_submit_button("Save new report version")
                if save_report:
                    if not new_result.strip() or not change_reason.strip() or not approve:
                        st.error("Enter the result, document the reason, and approve the version.")
                    else:
                        version = (reports[-1]["version"] + 1) if reports else 1
                        with connect() as db:
                            db.execute("INSERT INTO reports(case_id,version,result_text,reason,author,approved_by,created_at) VALUES(?,?,?,?,?,?,?)",
                                       (case["id"], version, new_result.strip(), change_reason.strip(), actor, actor, utc_now()))
                            db.execute("UPDATE cases SET status='Reported' WHERE id=?", (case["id"],))
                            audit(db, case["id"], actor, f"Report version {version} approved", change_reason.strip())
                        st.success(f"Report version {version} saved; previous versions are preserved.")
                        st.rerun()

            st.markdown("#### Audit history")
            if events:
                st.dataframe(pd.DataFrame([dict(e) for e in events])[ ["happened_at", "actor", "action", "reason"] ], use_container_width=True, hide_index=True)
            else:
                st.caption("No recorded events.")


if __name__ == "__main__":
    main()
