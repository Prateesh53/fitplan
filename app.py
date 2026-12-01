# FitPlan: an AI training team with shared memory
# ITS 58100 - Agentic AI | Fall 2026 | Project 2
# Team: Prateesh Kuruba, Charan Kumar Vemuri
#
# Runs in Google Colab, Jupyter, VS Code, or as a plain script (python project2_fitplan.py).
# Provide a DeepSeek key as an environment variable or Colab secret named DEEPSEEK_API_KEY.
# app.py - the FitPlan app only (no test cases). Run: python app.py, then open http://127.0.0.1:7860


# ==========================================================================
# Cell 2 - Imports
# ==========================================================================
import os
import re
import io
import json
import time
import uuid
import html
import sqlite3
import hashlib
import secrets
import contextlib
from datetime import datetime, date
from typing import TypedDict, Annotated, Literal

import pandas as pd

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, RemoveMessage

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages, REMOVE_ALL_MESSAGES
from langgraph.store.sqlite import SqliteStore
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command

from langchain_deepseek import ChatDeepSeek


# ==========================================================================
# Cell 3 - Load the API key
# ==========================================================================
# > The key is never written in the code: environment variable, then Colab
# > secret, then a hidden prompt.
key = os.environ.get("DEEPSEEK_API_KEY")
if not key:
    try:
        from google.colab import userdata
        key = userdata.get("DEEPSEEK_API_KEY")
    except Exception:
        key = None
if not key and (os.environ.get("SPACE_ID") or os.environ.get("RENDER")):
    raise RuntimeError("Add DEEPSEEK_API_KEY in the hosting settings (Space secrets or Render environment variables).")
if not key:
    from getpass import getpass
    key = getpass("Paste a DeepSeek API key (input is hidden, not saved): ")
os.environ["DEEPSEEK_API_KEY"] = key
print("API key loaded:", bool(os.environ.get("DEEPSEEK_API_KEY")))


# ==========================================================================
# Cell 4 - Model check
# ==========================================================================
# > Both agents use the same model at temperature 0. A failed check stops the run.
MODEL_NAME = "deepseek-v4-flash"
llm = ChatDeepSeek(model=MODEL_NAME, temperature=0)
try:
    llm.invoke("Reply with the single word: ready")
    print(f"Model ready: {MODEL_NAME}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")
    raise RuntimeError("Model check failed - fix the API key or model name, then run again.") from e


# ==========================================================================
# Cell 5 - The data folder and synthetic training data
# ==========================================================================
# > NEW: everything FitPlan saves lives in ONE folder, fitplan_data/, so it is easy
# > to show where each file is:
# >   fitplan_users.db        accounts and profiles
# >   fitplan_memory.db       private memory + the shared workout library (LangGraph store)
# >   fitplan_checkpoints.db  conversations in progress (LangGraph checkpointer)
# >   workout_log.csv, daily_metrics.csv, exercise_library.csv  training data
# > In Colab the folder is on Google Drive (MyDrive/FitPlan_data), so rerunning the
# > notebook never loses accounts, profiles, memory or shared workouts.
# > Set FITPLAN_DATA to choose another folder (for example on Hugging Face later).
# > There are NO demo accounts. The tests (Cells 18-21) create two temporary TEST members
# > with invented training data and remove them again in Cell 22.
ON_SPACE = bool(os.environ.get("SPACE_ID"))        # Hugging Face sets SPACE_ID inside a Space
ON_RENDER = bool(os.environ.get("RENDER"))          # Render sets RENDER=true on its servers
ON_HOSTED = ON_SPACE or ON_RENDER                   # a web host: listen on 0.0.0.0 and the PORT it gives


def pick_data_dir():
    if os.environ.get("FITPLAN_DATA"):
        return os.path.abspath(os.environ["FITPLAN_DATA"])
    if ON_SPACE:
        return "/data/fitplan_data" if os.path.isdir("/data") else os.path.abspath("fitplan_data")
    try:
        from google.colab import drive          # only exists inside Colab
        if not os.path.exists("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        return "/content/drive/MyDrive/FitPlan_data"
    except ImportError:
        return os.path.abspath("fitplan_data")
    except Exception as e:
        print("Google Drive not mounted, using a local folder (data is lost when Colab stops):", e)
        return os.path.abspath("fitplan_data")


DATA_DIR = pick_data_dir()
os.makedirs(DATA_DIR, exist_ok=True)
LOG_PATH = os.path.join(DATA_DIR, "workout_log.csv")
METRICS_PATH = os.path.join(DATA_DIR, "daily_metrics.csv")
LIB_PATH = os.path.join(DATA_DIR, "exercise_library.csv")
USERS_DB = os.path.join(DATA_DIR, "fitplan_users.db")
MEMORY_DB = os.path.join(DATA_DIR, "fitplan_memory.db")
CHECKPOINT_DB = os.path.join(DATA_DIR, "fitplan_checkpoints.db")

# --- Hugging Face: keep a copy of the data folder in a PRIVATE dataset --------------------
# > A free Space loses its files when it restarts. If FITPLAN_BACKUP_REPO is set (for example
# > "your-name/fitplan-data") and the Space has an HF_TOKEN secret with write access, FitPlan
# > restores the files from that dataset when it starts and uploads a safe copy every 2 minutes
# > (only when something changed). Colab and your own computer don't need this.
import shutil
import tempfile
import threading
import atexit

BACKUP_REPO = os.environ.get("FITPLAN_BACKUP_REPO", "").strip()
BACKUP_TEST_DIR = os.environ.get("FITPLAN_BACKUP_TEST_DIR")       # tests only: a local folder instead of Hugging Face
BACKUP_EVERY = int(os.environ.get("FITPLAN_BACKUP_SECONDS", "120"))
BACKUP_FILES = ["fitplan_users.db", "fitplan_memory.db", "fitplan_checkpoints.db", "workout_log.csv", "daily_metrics.csv"]
BACKUP_ON = bool(BACKUP_REPO or BACKUP_TEST_DIR)
_backup_state = {"sig": None, "last": "never", "lock": threading.Lock()}


def _hf_api():
    from huggingface_hub import HfApi
    return HfApi(token=os.environ.get("HF_TOKEN"))


def restore_backup():
    """Copy the saved files into the data folder when the app starts (only into an empty folder)."""
    if not BACKUP_ON:
        return "no backup set up"
    if os.path.exists(USERS_DB):
        return "data folder already has files, kept them"
    if BACKUP_TEST_DIR:
        src = BACKUP_TEST_DIR
    else:
        from huggingface_hub import snapshot_download
        _hf_api().create_repo(BACKUP_REPO, repo_type="dataset", private=True, exist_ok=True)
        src = snapshot_download(BACKUP_REPO, repo_type="dataset", token=os.environ.get("HF_TOKEN"),
                                local_dir=tempfile.mkdtemp())
    found = [f for f in BACKUP_FILES if os.path.exists(os.path.join(src, f))]
    for f in found:
        shutil.copy2(os.path.join(src, f), os.path.join(DATA_DIR, f))
    return f"restored {len(found)} files" if found else "backup is empty (first start)"


def backup_now(reason="scheduled"):
    """Take a consistent copy of each database (SQLite backup API) and upload it if anything changed."""
    if not BACKUP_ON:
        return "no backup set up"
    with _backup_state["lock"]:
        stage = tempfile.mkdtemp()
        try:
            for f in BACKUP_FILES:
                src = os.path.join(DATA_DIR, f)
                if not os.path.exists(src):
                    continue
                if f.endswith(".db"):
                    a, b_ = sqlite3.connect(src), sqlite3.connect(os.path.join(stage, f))
                    a.backup(b_)
                    b_.close()
                    a.close()
                else:
                    shutil.copy2(src, os.path.join(stage, f))
            sig = {f: hashlib.sha256(open(os.path.join(stage, f), "rb").read()).hexdigest() for f in os.listdir(stage)}
            if sig == _backup_state["sig"]:
                return "unchanged"
            if BACKUP_TEST_DIR:
                os.makedirs(BACKUP_TEST_DIR, exist_ok=True)
                for f in os.listdir(stage):
                    shutil.copy2(os.path.join(stage, f), os.path.join(BACKUP_TEST_DIR, f))
            else:
                _hf_api().upload_folder(repo_id=BACKUP_REPO, repo_type="dataset", folder_path=stage,
                                        commit_message=f"FitPlan data backup ({reason})")
            _backup_state["sig"], _backup_state["last"] = sig, datetime.now().isoformat(timespec="seconds")
            return "saved"
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def _backup_loop():
    while True:
        time.sleep(BACKUP_EVERY)
        try:
            backup_now()
        except Exception as e:
            print(f"  [backup] failed: {type(e).__name__}: {str(e)[:120]}")


if BACKUP_ON:
    try:
        print("Backup:", restore_backup(), "| copying to", BACKUP_REPO or BACKUP_TEST_DIR, f"every {BACKUP_EVERY} s")
    except Exception as e:
        print(f"Backup restore failed ({type(e).__name__}: {str(e)[:150]}). Check HF_TOKEN and FITPLAN_BACKUP_REPO.")
    threading.Thread(target=_backup_loop, daemon=True).start()
    atexit.register(lambda: backup_now("app closing"))
    if ON_HOSTED:                    # a web host stops the app with SIGTERM: save once more before closing
        import signal

        def _save_and_exit(*_):
            try:
                backup_now("app closing")
            finally:
                os._exit(0)
        signal.signal(signal.SIGTERM, _save_and_exit)

DATA_START = pd.Timestamp("2026-10-26")   # Monday of week 1 (4 weeks of data)
WEEKS = 4
DAY = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}

# Each lift: (session, day, sets, target reps, weight per week in kg, RPE per week)
PROGRAM_A = {
    "barbell bench press":     ("Push", "Mon", 3, 6,  [80, 82.5, 85, 85],      [7.5, 8, 8.5, 9.5]),
    "overhead press":          ("Push", "Mon", 3, 8,  [50, 50, 50, 50],        [9, 9, 9.5, 9.5]),
    "incline dumbbell press":  ("Push", "Thu", 3, 10, [30, 30, 32, 32],        [8, 8, 8.5, 8]),
    "triceps pushdown":        ("Push", "Thu", 3, 12, [35, 37.5, 37.5, 40],    [8, 8, 8, 8]),
    "barbell row":             ("Pull", "Tue", 3, 8,  [70, 72.5, 75, 77.5],    [7.5, 8, 8, 8.5]),
    "lat pulldown":            ("Pull", "Tue", 3, 10, [60, 62.5, 65, 65],      [8, 8, 8.5, 8.5]),
    "seated cable row":        ("Pull", "Fri", 3, 10, [55, 57.5, 60, 60],      [8, 8, 8, 8]),
    "dumbbell curl":           ("Pull", "Fri", 3, 12, [14, 14, 16, 16],        [8, 8.5, 9, 8.5]),
    "barbell back squat":      ("Legs", "Wed", 3, 6,  [100, 105, 107.5, 110],  [7.5, 8, 8, 8.5]),
    "romanian deadlift":       ("Legs", "Wed", 3, 8,  [90, 92.5, 95, 97.5],    [7.5, 8, 8, 8]),
    "leg press":               ("Legs", "Sat", 3, 12, [160, 170, 180, 180],    [8, 8, 8.5, 8.5]),
    "seated leg curl":         ("Legs", "Sat", 3, 12, [45, 47.5, 50, 50],      [8, 8, 8, 8.5]),
}
MISSED_A = {(3, "Fri")}           # week 4: missed Friday's pull session
PROGRAM_B = {
    "goblet squat":          ("Full body", "Mon", 3, 10, [16, 18, 20, 20],     [7, 7.5, 8, 8]),
    "dumbbell bench press":  ("Full body", "Wed", 3, 10, [14, 16, 16, 18],     [7.5, 8, 8, 8.5]),
    "lat pulldown":          ("Full body", "Fri", 3, 10, [35, 37.5, 40, 40],   [7.5, 8, 8, 8]),
}
TEST_IDS = ["test-member-A", "test-member-B"]     # temporary test members, removed in Cell 22

def program_rows(uid, program, missed, start):
    """Four weeks of logged sets for one member, following a program (all values invented)."""
    out = []
    for w in range(WEEKS):
        for ex, (session, day, sets, reps, kg, rpe) in program.items():
            day_str = (start + pd.Timedelta(weeks=w, days=DAY[day])).date().isoformat()
            done = (w, day) not in missed
            for s_ in range(1, sets + 1):
                got = reps - 2 if (rpe[w] >= 9.5 and s_ == sets) else reps
                out.append({"date": day_str, "athlete_id": uid, "session": session,
                            "exercise": ex, "set_no": s_, "target_reps": reps,
                            "reps": got if done else 0, "weight_kg": kg[w],
                            "rpe": rpe[w] if done else None, "completed": done})
    return out


def sample_metrics(uid, start, watch):
    """Four weeks of daily check-ins. With a watch: HRV and resting heart rate too; the last
    3 days show short sleep, so the rest score is not green."""
    out = []
    for d in range(WEEKS * 7):
        day_str = (start + pd.Timedelta(days=d)).date().isoformat()
        late = d >= WEEKS * 7 - 3
        if watch:
            out.append({"date": day_str, "athlete_id": uid,
                        "sleep_hours": 6.2 if late else round(7.4 + 0.3 * ((d % 3) - 1), 1),
                        "resting_hr": 58 if late else 55 + (d % 2),
                        "hrv_ms": 60 if late else 66 + (d % 4) - 2,
                        "soreness_1_5": 3 if late else 2})
        else:
            out.append({"date": day_str, "athlete_id": uid,
                        "sleep_hours": round(7.6 + 0.2 * ((d % 2) - 0.5), 1), "resting_hr": None,
                        "hrv_ms": None, "soreness_1_5": 2})
    return out


rows = program_rows("test-member-A", PROGRAM_A, MISSED_A, DATA_START) + \
    program_rows("test-member-B", PROGRAM_B, set(), DATA_START)

def write_keeping_users(new_df, path):
    """Rewrite the test members' rows but keep rows logged by real app users."""
    if os.path.exists(path):
        old = pd.read_csv(path)
        new_df = pd.concat([new_df, old[~old["athlete_id"].isin(TEST_IDS)]], ignore_index=True)
    new_df.to_csv(path, index=False)


# Recovery data. Member A wears a watch (HRV, resting HR); member B has no watch.
metrics = []
for _a, _b in zip(sample_metrics("test-member-A", DATA_START, True), sample_metrics("test-member-B", DATA_START, False)):
    metrics += [_a, _b]

def write_test_history():
    """(Re)write the test members' invented workouts and check-ins; real members' rows are kept."""
    write_keeping_users(pd.DataFrame(rows), LOG_PATH)
    write_keeping_users(pd.DataFrame(metrics), METRICS_PATH)


write_test_history()

library = [
    ("barbell bench press", "chest", "push", "barbell", "intermediate"),
    ("incline dumbbell press", "chest", "push", "dumbbell", "beginner"),
    ("dumbbell bench press", "chest", "push", "dumbbell", "beginner"),
    ("machine chest press", "chest", "push", "machine", "beginner"),
    ("cable fly", "chest", "push", "cable", "beginner"),
    ("push-up", "chest", "push", "bodyweight", "beginner"),
    ("overhead press", "shoulders", "push", "barbell", "intermediate"),
    ("seated dumbbell shoulder press", "shoulders", "push", "dumbbell", "beginner"),
    ("cable lateral raise", "shoulders", "push", "cable", "beginner"),
    ("dumbbell lateral raise", "shoulders", "push", "dumbbell", "beginner"),
    ("triceps pushdown", "triceps", "push", "cable", "beginner"),
    ("overhead triceps extension", "triceps", "push", "dumbbell", "beginner"),
    ("dips", "triceps", "push", "bodyweight", "intermediate"),
    ("barbell row", "back", "pull", "barbell", "intermediate"),
    ("lat pulldown", "back", "pull", "machine", "beginner"),
    ("pull-up", "back", "pull", "bodyweight", "intermediate"),
    ("seated cable row", "back", "pull", "cable", "beginner"),
    ("one-arm dumbbell row", "back", "pull", "dumbbell", "beginner"),
    ("chest-supported row", "back", "pull", "machine", "beginner"),
    ("face pull", "rear delts", "pull", "cable", "beginner"),
    ("dumbbell curl", "biceps", "pull", "dumbbell", "beginner"),
    ("cable curl", "biceps", "pull", "cable", "beginner"),
    ("hammer curl", "biceps", "pull", "dumbbell", "beginner"),
    ("barbell back squat", "quads", "legs", "barbell", "intermediate"),
    ("hack squat", "quads", "legs", "machine", "beginner"),
    ("leg press", "quads", "legs", "machine", "beginner"),
    ("goblet squat", "quads", "legs", "dumbbell", "beginner"),
    ("bulgarian split squat", "quads", "legs", "dumbbell", "intermediate"),
    ("split squat", "quads", "legs", "bodyweight", "beginner"),
    ("leg extension", "quads", "legs", "machine", "beginner"),
    ("romanian deadlift", "hamstrings", "legs", "barbell", "intermediate"),
    ("dumbbell romanian deadlift", "hamstrings", "legs", "dumbbell", "beginner"),
    ("seated leg curl", "hamstrings", "legs", "machine", "beginner"),
    ("hip thrust", "glutes", "legs", "barbell", "intermediate"),
    ("glute bridge", "glutes", "legs", "bodyweight", "beginner"),
    ("standing calf raise", "calves", "legs", "machine", "beginner"),
    ("plank", "core", "core", "bodyweight", "beginner"),
    ("cable crunch", "core", "core", "cable", "beginner"),
    ("hanging knee raise", "core", "core", "bodyweight", "intermediate"),
    ("incline treadmill walk", "conditioning", "cardio", "machine", "beginner"),
    ("mobility flow", "full body", "recovery", "bodyweight", "beginner"),
]
pd.DataFrame(library, columns=["exercise", "muscle_group", "pattern", "equipment", "level"]).to_csv(LIB_PATH, index=False)

print("Data folder:", DATA_DIR)
print(f"  workout_log.csv: {len(rows)} logged sets for {TEST_IDS}")
print(f"  daily_metrics.csv: {len(metrics)} daily check-ins")
print(f"  exercise_library.csv: {len(library)} exercises")


# ==========================================================================
# Cell 6 - Tools 1 and 2: training history and recovery
# ==========================================================================
# > Unchanged from Project 1. The Progress Checker agent uses both.
def to_py(obj):
    """Turn numpy numbers into plain Python ones so they can be saved."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def e1rm(weight, reps):
    """Epley estimate of a one-rep max."""
    return round(weight * (1 + reps / 30), 1) if reps > 0 else 0.0


def _with_weeks(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    return df


@tool
def get_training_history(athlete_id: str) -> dict:
    """Summarise an athlete's last training week from the gym log."""
    log = pd.read_csv(LOG_PATH)
    df = log[log["athlete_id"] == athlete_id]
    if df.empty:
        return {"athlete_id": athlete_id, "has_history": False}
    df = _with_weeks(df)
    last = df["week_start"].max()
    lw = df[df["week_start"] == last]
    done = df[df["completed"]]
    vol = (done["reps"] * done["weight_kg"]).groupby(done["week_start"]).sum()
    prev_avg = vol[vol.index < last].mean() if (vol.index < last).any() else 0
    sessions = lw.groupby(["date", "session"])["completed"].first().reset_index()
    lifts = {}
    for ex, g in done.groupby("exercise"):
        by_week = (g.assign(e=[e1rm(w, r) for w, r in zip(g["weight_kg"], g["reps"])])
                   .groupby("week_start")["e"].max())
        lifts[ex] = {"e1rm_by_week": [float(x) for x in by_week.values],
                     "last_week_top_kg": float(g[g["week_start"] == g["week_start"].max()]["weight_kg"].max())}
    return to_py({
        "athlete_id": athlete_id, "has_history": True,
        "weeks_of_data": int(df["week_start"].nunique()),
        "last_week_start": last.date().isoformat(),
        "sessions_planned": int(len(sessions)),
        "sessions_completed": int(sessions["completed"].sum()),
        "missed_sessions": [f"{d:%a} {s}" for d, s, c in sessions.itertuples(index=False) if not c],
        "volume_last_week_kg": round(float(vol.get(last, 0)), 0),
        "volume_avg_previous_weeks_kg": round(float(prev_avg), 0),
        "volume_change_pct": round(100 * (vol.get(last, 0) - prev_avg) / prev_avg, 1) if prev_avg else None,
        "lifts": lifts,
    })


def _num(v):
    try:
        v = float(v)
        return None if pd.isna(v) else v
    except (TypeError, ValueError):
        return None


def readiness_score(day, hrv_b, rhr_b):
    """Readiness heuristic: HRV 0.35, sleep 0.25, resting HR 0.20, soreness 0.20 (no watch: sleep + soreness)."""
    clamp = lambda x: max(0.0, min(100.0, x))
    parts = [(0.25, clamp(100 * _num(day["sleep_hours"]) / 8)),
             (0.20, clamp(100 * (5 - _num(day["soreness_1_5"])) / 4))]
    hrv, rhr = _num(day.get("hrv_ms")), _num(day.get("resting_hr"))
    if hrv is not None and hrv_b:
        parts.append((0.35, clamp(50 + 250 * (hrv - hrv_b) / hrv_b)))
    if rhr is not None and rhr_b:
        parts.append((0.20, clamp(50 - 500 * (rhr - rhr_b) / rhr_b)))
    return round(sum(w * x for w, x in parts) / sum(w for w, _ in parts))


@tool
def get_recovery_status(athlete_id: str) -> dict:
    """Today's readiness (0-100) from sleep, resting heart rate, HRV and soreness."""
    m = pd.read_csv(METRICS_PATH)
    m = m[m["athlete_id"] == athlete_id]
    if m.empty:
        return {"athlete_id": athlete_id, "has_data": False}
    m = m.sort_values("date")
    base = m.iloc[:-3] if len(m) > 3 else m
    today = m.iloc[-1]
    hrv_b, rhr_b = _num(base["hrv_ms"].mean()), _num(base["resting_hr"].mean())
    score = readiness_score(today, hrv_b, rhr_b)
    zone = "green" if score >= 67 else "yellow" if score >= 34 else "red"
    return to_py({
        "athlete_id": athlete_id, "has_data": True, "date": today["date"],
        "readiness": score, "zone": zone,
        "sleep_hours": _num(today["sleep_hours"]), "hrv_ms": _num(today["hrv_ms"]),
        "resting_hr": _num(today["resting_hr"]), "soreness_1_5": _num(today["soreness_1_5"]),
        "guidance": {"green": "train as planned",
                     "yellow": "train, but cut the first session's volume by about 20% and avoid max attempts",
                     "red": "replace the first session with recovery or mobility work"}[zone],
    })


print("Tool check (test-member-A):", {k: v for k, v in get_training_history.invoke({"athlete_id": "test-member-A"}).items() if k != "lifts"})
print("Recovery test-member-A:", get_recovery_status.invoke({"athlete_id": "test-member-A"})["readiness"],
      "| test-member-B (no watch):", get_recovery_status.invoke({"athlete_id": "test-member-B"})["readiness"])


# ==========================================================================
# Cell 7 - Tools 3 and 4: progression targets and exercise search
# ==========================================================================
# > Unchanged from Project 1. The Plan Coach chooses when to call them.
LOWER = {"quads", "hamstrings", "glutes", "calves"}


@tool
def get_progression_targets(athlete_id: str) -> list:
    """Next week's weight for each lift the athlete logged, with the reason."""
    log = pd.read_csv(LOG_PATH)
    df = log[(log["athlete_id"] == athlete_id) & (log["completed"])]
    if df.empty:
        return []
    df = _with_weeks(df)
    lib = pd.read_csv(LIB_PATH).set_index("exercise")
    out = []
    for ex, g in df.groupby("exercise"):
        last = g[g["week_start"] == g["week_start"].max()]
        kg, target = float(last["weight_kg"].max()), int(last["target_reps"].max())
        hit_all = bool((last["reps"] >= last["target_reps"]).all())
        rpe = float(last["rpe"].mean())
        weekly = (g.assign(e=[e1rm(w, r) for w, r in zip(g["weight_kg"], g["reps"])])
                  .groupby("week_start")["e"].max())
        stalled = len(weekly) >= 3 and weekly.iloc[-1] <= weekly.iloc[-3]
        lower = ex in lib.index and lib.loc[ex, "muscle_group"] in LOWER
        dumbbell = ex in lib.index and lib.loc[ex, "equipment"] == "dumbbell"
        step = 2.0 if dumbbell else 5.0 if lower else 2.5
        if stalled:
            nxt, why = round(kg * 0.9 / 2.5) * 2.5, "stalled 3 weeks -> deload 10%"
        elif hit_all and rpe <= 8.5:
            nxt, why = kg + step, f"all reps at RPE {rpe:.1f} -> +{step} kg"
        else:
            nxt, why = kg, f"missed reps or RPE {rpe:.1f} -> hold"
        out.append({"exercise": ex, "last_kg": kg, "target_reps": target, "next_kg": nxt, "reason": why})
    return to_py(out)


def _equipment_allowed(equipment: str) -> list:
    text = (equipment or "").lower()
    if "gym" in text or "barbell" in text or "machine" in text:
        return ["barbell", "dumbbell", "machine", "cable", "bodyweight"]
    if "dumbbell" in text:
        return ["dumbbell", "bodyweight"]
    return ["bodyweight"]


@tool
def search_exercises(equipment: str = "full gym", pattern: str = "any", muscle_group: str = "any") -> list:
    """Find exercises from the library that the athlete can do.

    equipment: what they have, e.g. 'full gym', 'dumbbells', 'bodyweight'.
    pattern: 'push', 'pull', 'legs', 'core', 'cardio', 'recovery' or 'any'.
    muscle_group: e.g. 'chest', 'back', 'quads' or 'any'. Only exercises returned may appear in a plan.
    """
    lib = pd.read_csv(LIB_PATH)
    out = lib[lib["equipment"].isin(_equipment_allowed(equipment))]
    if pattern and pattern != "any":
        out = out[out["pattern"] == pattern]
    if muscle_group and muscle_group != "any":
        out = out[out["muscle_group"] == muscle_group]
    return out[["exercise", "muscle_group", "pattern", "equipment", "level"]].to_dict("records")


for t in get_progression_targets.invoke({"athlete_id": "test-member-A"})[:4]:
    print(f"   {t['exercise']:<24}{t['last_kg']:>7} kg -> {t['next_kg']:>7} kg   {t['reason']}")


# ==========================================================================
# Cell 8 - Accounts and profiles (SQLite: fitplan_users.db)
# ==========================================================================
# > Passwords are never stored: only a salted PBKDF2-SHA256 hash. NEW profile fields:
# > exercise preferences, units, fitness watch, and permission for the AI team to
# > suggest sharing workouts. NEW: last sign-in time and sign-in count (for the members list
# > and the admin page). The two TEST members get a random password nobody knows.
MIN_AGE = 16
DEFAULT_TIME, DEFAULT_TZ = "18:30", "America/Chicago"
TIMEZONES = ["America/Chicago", "America/New_York", "America/Denver", "America/Los_Angeles", "Asia/Kolkata",
             "Europe/London", "UTC"]
WORKOUT_TIMES = [f"{h:02d}:{m:02d}" for h in range(5, 23) for m in (0, 30)]


def time_label(hhmm):
    h, m = map(int, (hhmm or DEFAULT_TIME).split(":"))
    return f"{(h - 1) % 12 + 1}:{m:02d} {'am' if h < 12 else 'pm'}"


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PROFILE_TO_MEMORY = ["goal", "training_days", "split", "equipment", "session_minutes",
                     "experience_level", "exercise_preferences"]


def db():
    conn = sqlite3.connect(USERS_DB)
    conn.row_factory = sqlite3.Row
    return conn


with db() as conn:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL,
        name TEXT, salt TEXT NOT NULL, pw_hash TEXT NOT NULL, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS profiles (
        user_id TEXT PRIMARY KEY REFERENCES users(user_id),
        display_name TEXT, dob TEXT, sex TEXT, units TEXT, height_cm REAL, weight_kg REAL,
        goal TEXT, experience_level TEXT, training_days TEXT, session_minutes INTEGER,
        equipment TEXT, split TEXT, exercise_preferences TEXT, has_watch INTEGER,
        consent_llm INTEGER, share_suggestions INTEGER, updated_at TEXT);
    CREATE TABLE IF NOT EXISTS password_resets (
        token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL, used_at TEXT);
    CREATE TABLE IF NOT EXISTS emails (
        id INTEGER PRIMARY KEY AUTOINCREMENT, to_email TEXT, kind TEXT, subject TEXT,
        status TEXT, created_at TEXT);
    """)
    have = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
    for col, kind in [("last_login", "TEXT"), ("login_count", "INTEGER DEFAULT 0"),
                      ("email_verified", "INTEGER DEFAULT 0"), ("verified_at", "TEXT")]:
        if col not in have:                 # older database files get the new columns added
            conn.execute(f"ALTER TABLE users ADD COLUMN {col} {kind}")
    have = {r[1] for r in conn.execute("PRAGMA table_info(profiles)")}
    for col, kind in [("workout_time", "TEXT"), ("timezone", "TEXT")]:     # NEW: for Google Calendar events
        if col not in have:
            conn.execute(f"ALTER TABLE profiles ADD COLUMN {col} {kind}")


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000)
    return salt, digest.hex()


def password_problems(password, confirm=None):
    """Plain-language rules shown live under the password box."""
    p = password or ""
    return {"length": len(p) >= 8,
            "mix": bool(re.search(r"[A-Za-z]", p) and re.search(r"\d", p)),
            "match": confirm is not None and p != "" and p == confirm}


def create_account(name, email, password, confirm, agree=True):
    """Returns (ok, message, user_id). The username is the part of the email before @."""
    name, email = (name or "").strip(), (email or "").strip().lower()
    if not name:
        return False, "Please tell us your name.", None
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Please enter a valid email address, like you@example.com.", None
    rules = password_problems(password, confirm)
    if not (rules["length"] and rules["mix"]):
        return False, "Your password needs at least 8 characters, with a letter and a number.", None
    if not rules["match"]:
        return False, "The two passwords don't match yet.", None
    if not agree:
        return False, "Please tick the box to agree before continuing.", None
    username = re.sub(r"[^a-z0-9_.]", "", email.split("@")[0])[:30] or "member"
    with db() as conn:
        if conn.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            return False, "That email already has an account. Try signing in.", None
        base, n = username, 1
        while conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            n += 1
            username = f"{base}{n}"
        user_id = f"user-{secrets.token_hex(3)}"
        salt, pw_hash = hash_password(password)
        conn.execute("INSERT INTO users (user_id, username, email, name, salt, pw_hash, created_at) VALUES (?,?,?,?,?,?,?)",
                     (user_id, username, email, name, salt, pw_hash, datetime.now().isoformat(timespec="seconds")))
    return True, f"Account created for {email}. Sign in to continue.", user_id


def login(username_or_email, password):
    """Returns (ok, message, user_id)."""
    key_ = (username_or_email or "").strip()
    if not key_ or not password:
        return False, "Please enter your email or username and your password.", None
    with db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username=? OR email=?", (key_.lower(), key_.lower())).fetchone()
    if not row or hash_password(password, row["salt"])[1] != row["pw_hash"]:
        return False, "That email or password doesn't match. Check it and try again.", None
    with db() as conn:
        conn.execute("UPDATE users SET last_login=?, login_count=COALESCE(login_count, 0) + 1 WHERE user_id=?",
                      (datetime.now().isoformat(timespec="seconds"), row["user_id"]))
    return True, f"Welcome back, {row['name'] or row['username']}.", row["user_id"]


def calc_age(dob):
    try:
        d = datetime.strptime(str(dob or "").strip()[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    t = date.today()
    return t.year - d.year - ((t.month, t.day) < (d.month, d.day))


def to_metric(units, height, weight):
    """The form accepts cm/kg or ft/lb; the database always stores cm and kg."""
    h, w = float(height), float(weight)
    if units == "ft and lb":
        return round(h * 30.48, 1), round(w * 0.4536, 1)
    return h, w


def save_profile(user_id, name, dob, sex, units, height, weight, goal, level, days, minutes,
                 equipment, split, prefs, watch, consent, share_ok, workout_time=None, tz=None):
    """Validate and save the profile form. Returns (ok, message)."""
    age = calc_age(dob)
    if not (name or "").strip():
        return False, "Please enter a profile name."
    if age is None or age > 100:
        return False, "Please enter your date of birth."
    if age < MIN_AGE:
        return False, f"FitPlan is for members aged {MIN_AGE} and over."
    try:
        h, w = to_metric(units, height, weight)
    except (TypeError, ValueError):
        return False, "Please enter your height and weight as numbers."
    if not (120 <= h <= 230) or not (30 <= w <= 300):
        return False, "Height should be 120-230 cm (4-7.5 ft) and weight 30-300 kg (66-660 lb)."
    if not goal:
        return False, "Please pick your main goal."
    if not level:
        return False, "Please tell us how experienced you are."
    if not days:
        return False, "Please pick at least one training day."
    days_txt = ", ".join(d for d in DAYS if d in days)
    workout_time = workout_time if workout_time in WORKOUT_TIMES else DEFAULT_TIME
    tz = tz if tz in TIMEZONES else DEFAULT_TZ
    with db() as conn:
        conn.execute("""INSERT INTO profiles (user_id, display_name, dob, sex, units, height_cm, weight_kg, goal,
            experience_level, training_days, session_minutes, equipment, split, exercise_preferences, has_watch,
            consent_llm, share_suggestions, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(user_id) DO UPDATE SET display_name=excluded.display_name, dob=excluded.dob,
            sex=excluded.sex, units=excluded.units, height_cm=excluded.height_cm, weight_kg=excluded.weight_kg,
            goal=excluded.goal, experience_level=excluded.experience_level, training_days=excluded.training_days,
            session_minutes=excluded.session_minutes, equipment=excluded.equipment, split=excluded.split,
            exercise_preferences=excluded.exercise_preferences, has_watch=excluded.has_watch,
            consent_llm=excluded.consent_llm, share_suggestions=excluded.share_suggestions,
            updated_at=excluded.updated_at""",
            (user_id, name.strip(), str(dob)[:10], sex, units, h, w, goal, level, days_txt, int(minutes),
             equipment, split, (prefs or "").strip(), int(watch == "Yes"), int(bool(consent)),
             int(bool(share_ok)), datetime.now().isoformat(timespec="seconds")))
        conn.execute("UPDATE profiles SET workout_time=?, timezone=? WHERE user_id=?", (workout_time, tz, user_id))
    return True, "Profile saved."


def get_profile(user_id):
    with db() as conn:
        row = conn.execute("SELECT * FROM profiles WHERE user_id=?", (user_id,)).fetchone()
    return dict(row) if row else None


def get_user(user_id):
    with db() as conn:
        row = conn.execute("SELECT user_id, username, email, name, created_at, email_verified, verified_at FROM users WHERE user_id=?",
                           (user_id,)).fetchone()
    return dict(row) if row else None


def member_name(uid):
    p, u = get_profile(uid) or {}, get_user(uid) or {}
    return p.get("display_name") or u.get("name") or "a former member"


def create_test_member(user_id, name, *profile):
    """A temporary member used only by the tests. Random password: nobody can sign in as it."""
    with db() as conn:
        if conn.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone():
            return
        salt, pw_hash = hash_password(secrets.token_hex(16))
        conn.execute("INSERT INTO users (user_id, username, email, name, salt, pw_hash, created_at, email_verified) "
                     "VALUES (?,?,?,?,?,?,?,1)", (user_id, user_id, f"{user_id}@fitplan.test", name, salt, pw_hash,
                                                 datetime.now().isoformat(timespec="seconds")))
    save_profile(user_id, name, *profile)


def create_test_members():
    write_test_history()
    create_test_member("test-member-A", "Test member A", "2000-05-14", "Male", "cm and kg", 178, 80,
                       "Build muscle", "Intermediate", DAYS[:6], 75, "Full gym", "Push, pull, legs",
                       "", "Yes", True, True)
    create_test_member("test-member-B", "Test member B", "2001-08-02", "Male", "cm and kg", 175, 72,
                       "Get stronger", "Beginner", ["Monday", "Wednesday", "Friday"], 60, "Full gym",
                       "Full body", "", "No", False, True)


def is_test_member(uid):
    return str(uid or "").startswith("test-member-")


print("Accounts database:", USERS_DB)
with db() as conn:
    print("Members saved so far:", conn.execute("SELECT COUNT(*) FROM users WHERE user_id NOT LIKE 'test-member-%'").fetchone()[0])
print("Validation:", create_account("", "x", "a", "b")[1], "|", create_account("A", "a@b.co", "abcdefgh", "abcdefgh")[1])


# ==========================================================================
# Cell 8b - Emails: a 6-digit code to verify the email, and "reset your password" (Gmail API)
# ==========================================================================
# > FitPlan sends real emails from one Gmail account through the Gmail API (HTTPS, so it also
# > works on Render, where normal email sending is blocked). Secrets, never in the code:
# >   GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET  the Google Cloud "Web application" client
# >   GMAIL_SENDER, GMAIL_REFRESH_TOKEN       the sending Gmail and its long-lasting key
# >                                           (made once with the /google/sender page, Cell 8c)
# > Older options still work: Brevo (BREVO_API_KEY) or a Gmail App password over SMTP
# > (FITPLAN_EMAIL + FITPLAN_EMAIL_PASSWORD; blocked on Render).
# > Email check: at sign-up FitPlan emails a 6-digit code. Only its SHA-256 hash is stored, it
# > works once, for 15 minutes, 5 tries at most, 5 codes per hour. The account opens after the
# > code is entered. When email isn't set up at all, the check is skipped.
# > Reset links: random token, only its SHA-256 hash is stored, valid 30 minutes,
# > works once, at most 3 requests per hour per email. Every email is logged
# > (who, what kind, sent or failed) in fitplan_users.db, table "emails".
import smtplib
import threading
from datetime import timedelta
from email.message import EmailMessage

RESET_MINUTES = 30
MAX_RESETS_PER_HOUR = 3


def secret(name):
    v = os.environ.get(name)
    if not v:
        try:
            from google.colab import userdata
            v = userdata.get(name)
        except Exception:
            v = None
    return (v or "").strip()


GOOGLE_CLIENT_ID = secret("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = secret("GOOGLE_CLIENT_SECRET")
GMAIL_REFRESH_TOKEN = secret("GMAIL_REFRESH_TOKEN")
GOOGLE_FAKE = os.environ.get("FITPLAN_GOOGLE_FAKE") == "1"     # offline tests: a pretend Google (Cell 8c)
EMAIL_FROM = secret("GMAIL_SENDER") or secret("FITPLAN_EMAIL")
EMAIL_PASSWORD = secret("FITPLAN_EMAIL_PASSWORD").replace(" ", "")
BREVO_KEY = secret("BREVO_API_KEY")                             # Hugging Face: Gmail is blocked there, Brevo works over HTTPS
EMAIL_TEST_DIR = os.environ.get("FITPLAN_EMAIL_TEST_DIR")      # tests only: save emails as files instead of sending


def pick_email_way():
    if EMAIL_TEST_DIR:
        return "test files"
    if EMAIL_FROM and GMAIL_REFRESH_TOKEN and GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET:
        return "Gmail API"
    if BREVO_KEY and EMAIL_FROM:
        return "Brevo"
    return "Gmail" if (EMAIL_FROM and EMAIL_PASSWORD) else ""


EMAIL_VIA = pick_email_way()
EMAIL_READY = bool(EMAIL_VIA)
APP_URL = (os.environ.get("FITPLAN_APP_URL") or os.environ.get("APP_URL") or os.environ.get("RENDER_EXTERNAL_URL") or
           (f"https://{os.environ['SPACE_HOST']}" if os.environ.get("SPACE_HOST") else "")).rstrip("/")
CODE_MINUTES, CODE_TRIES, CODES_PER_HOUR = 15, 5, 5


def google_call(method, url, token=None, form=None, body=None):
    """One HTTPS call to Google (token, Gmail or Calendar). Returns the JSON answer; raises on an error."""
    if GOOGLE_FAKE:
        return FAKE_GOOGLE.handle(method, url, token, form, body)
    import urllib.request
    import urllib.parse
    import urllib.error
    headers, data = {"accept": "application/json"}, None
    if token:
        headers["authorization"] = f"Bearer {token}"
    if form is not None:
        data, headers["content-type"] = urllib.parse.urlencode(form).encode(), "application/x-www-form-urlencoded"
    elif body is not None:
        data, headers["content-type"] = json.dumps(body).encode(), "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        detail = e.read()[:300].decode(errors="ignore")
        raise RuntimeError(f"Google said {e.code}: {detail}") from None
    return json.loads(raw) if raw else {}


def google_access_token(refresh_token):
    """Swap a long-lasting refresh token for a one-hour access token."""
    return google_call("POST", "https://oauth2.googleapis.com/token",
                       form={"client_id": GOOGLE_CLIENT_ID, "client_secret": GOOGLE_CLIENT_SECRET,
                             "refresh_token": refresh_token, "grant_type": "refresh_token"})["access_token"]


def log_email(to, kind, subject, status):
    with db() as conn:
        conn.execute("INSERT INTO emails (to_email, kind, subject, status, created_at) VALUES (?,?,?,?,?)",
                     (to, kind, subject, status, datetime.now().isoformat(timespec="seconds")))


def email_page(title, lines, button=None):
    """A small, plain HTML email that also reads well as text."""
    body = "".join(f"<p style='margin:0 0 12px'>{l}</p>" for l in lines)
    btn = (f"<p style='margin:20px 0'><a href='{button[1]}' style='background:#2563EB;color:#fff;padding:12px 20px;"
           f"border-radius:8px;text-decoration:none;font-weight:600'>{button[0]}</a></p>") if button else ""
    return (f"<div style='font-family:Arial,sans-serif;max-width:520px;color:#0F172A;font-size:15px;line-height:1.5'>"
            f"<p style='font-size:20px;font-weight:700;color:#2563EB;margin:0 0 16px'>FitPlan</p>"
            f"<p style='font-size:18px;font-weight:700;margin:0 0 12px'>{title}</p>{body}{btn}"
            f"<p style='color:#5B6B82;font-size:12px;margin-top:24px'>FitPlan, ITS 58100 class project. "
            f"You get this email because this address was used on FitPlan.</p></div>")


def send_email(to, kind, subject, text, html_body, ics=None):
    """Send one email. Returns (ok, status). Never raises, so a mail problem never breaks the app.
    ics = (calendar text, "REQUEST" or "CANCEL") adds a calendar invite that mail apps put in the calendar."""
    if not EMAIL_READY:
        log_email(to, kind, subject, "not sent: email is not set up")
        return False, "not set up"
    msg = EmailMessage()
    msg["Subject"], msg["To"] = subject, to
    msg["From"] = f"FitPlan <{EMAIL_FROM or 'fitplan@test.local'}>"
    msg.set_content(text)
    msg.add_alternative(html_body, subtype="html")
    if ics:
        msg.add_attachment(ics[0].encode(), maintype="text", subtype="calendar", filename="invite.ics",
                           params={"method": ics[1]})
    try:
        if EMAIL_TEST_DIR:
            os.makedirs(EMAIL_TEST_DIR, exist_ok=True)
            with open(os.path.join(EMAIL_TEST_DIR, f"{time.time_ns()}-{kind}.eml"), "wb") as f:
                f.write(bytes(msg))
        elif EMAIL_VIA == "Gmail API":
            import base64
            raw = base64.urlsafe_b64encode(bytes(msg)).decode()
            google_call("POST", "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
                        token=google_access_token(GMAIL_REFRESH_TOKEN), body={"raw": raw})
        elif EMAIL_VIA == "Brevo":
            import urllib.request
            req = urllib.request.Request("https://api.brevo.com/v3/smtp/email", method="POST",
                                         headers={"api-key": BREVO_KEY, "content-type": "application/json",
                                                  "accept": "application/json"},
                                         data=json.dumps({"sender": {"name": "FitPlan", "email": EMAIL_FROM},
                                                          "to": [{"email": to}], "subject": subject,
                                                          "htmlContent": html_body, "textContent": text,
                                                          **({"attachment": [{"name": "invite.ics", "content": __import__("base64")
                                                              .b64encode(ics[0].encode()).decode()}]} if ics else {})
                                                          }).encode())
            urllib.request.urlopen(req, timeout=20).read()
        else:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as s:
                s.login(EMAIL_FROM, EMAIL_PASSWORD)
                s.send_message(msg)
        log_email(to, kind, subject, "sent")
        return True, "sent"
    except Exception as e:
        log_email(to, kind, subject, f"failed: {type(e).__name__}")
        print(f"  [email] could not send '{kind}' email: {type(e).__name__}: {str(e)[:160]}")
        return False, "failed"


def send_in_background(*args):
    threading.Thread(target=send_email, args=args, daemon=True).start()


def welcome_email(name, email):
    when = datetime.now().strftime("%d %B %Y at %H:%M")
    text = (f"Hi {name},\n\nYour FitPlan account was created with this email ({email}) on {when}.\n"
            "If this wasn't you, use 'Forgot password?' on the sign-in page to secure the account.\n\nFitPlan")
    page = email_page(f"Welcome to FitPlan, {html.escape(name)}",
                      [f"Your FitPlan account was created with this email (<b>{html.escape(email)}</b>) on {when}.",
                       "Next, sign in and set up your profile so your AI team can plan your training.",
                       "If this wasn't you, use <b>Forgot password?</b> on the sign-in page."])
    send_in_background(email, "account_created", "Your FitPlan account was created", text, page)


def base_url(request=None):
    """The address members open: FITPLAN_APP_URL, else the public share link, else the address in the browser."""
    if APP_URL:
        return APP_URL
    share = globals().get("demo") and getattr(globals()["demo"], "share_url", None)
    if share:
        return share.rstrip("/")
    if request is not None:
        h = {k.lower(): v for k, v in dict(request.headers).items()}
        host = h.get("x-forwarded-host") or h.get("host")
        if host:
            return f"{h.get('x-forwarded-proto', 'http').split(',')[0]}://{host}"
    return f"http://127.0.0.1:{os.environ.get('FITPLAN_PORT', '7860')}"


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def request_password_reset(email, request=None):
    """Always returns the same message, so nobody can find out which emails have accounts."""
    email = (email or "").strip().lower()
    same = "If an account uses that email, a reset link is on its way. It works for 30 minutes."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Please enter the email you signed up with."
    if not EMAIL_READY:
        return False, "Email isn't set up on this FitPlan yet, so a reset link can't be sent. Ask the person running it."
    with db() as conn:
        row = conn.execute("SELECT user_id, name FROM users WHERE email=?", (email,)).fetchone()
        if not row or is_test_member(row["user_id"]):
            return True, same
        hour_ago = (datetime.now() - pd.Timedelta(hours=1)).isoformat(timespec="seconds")
        recent = conn.execute("SELECT COUNT(*) FROM password_resets WHERE user_id=? AND created_at>?",
                              (row["user_id"], hour_ago)).fetchone()[0]
        if recent >= MAX_RESETS_PER_HOUR:
            return True, same
        token = secrets.token_urlsafe(32)
        now = datetime.now()
        conn.execute("INSERT INTO password_resets VALUES (?,?,?,?,NULL)",
                     (token_hash(token), row["user_id"], now.isoformat(timespec="seconds"),
                      (now + pd.Timedelta(minutes=RESET_MINUTES)).isoformat(timespec="seconds")))
    link = f"{base_url(request)}/?reset={token}"
    text = (f"Hi {row['name']},\n\nSomeone asked to reset the password for your FitPlan account.\n"
            f"Open this link within {RESET_MINUTES} minutes to choose a new password:\n{link}\n\n"
            "If you didn't ask for this, ignore this email. Your password stays the same.\n\nFitPlan")
    page = email_page("Reset your FitPlan password",
                      [f"Hi {html.escape(row['name'] or '')}, someone asked to reset the password for your FitPlan account.",
                       f"The button works once, for {RESET_MINUTES} minutes."],
                      (f"Choose a new password", link)) + \
        (f"<p style='font-family:Arial;font-size:12px;color:#5B6B82'>Button not working? Copy this link:<br>{html.escape(link)}</p>"
         "<p style='font-family:Arial;font-size:12px;color:#5B6B82'>If you didn't ask for this, ignore this email.</p>")
    send_in_background(email, "password_reset", "Reset your FitPlan password", text, page)
    return True, same


def check_reset_token(token):
    """Returns (user_id, message). user_id is None when the link can't be used."""
    token = (token or "").strip()
    if "reset=" in token:                       # a whole link was pasted
        token = token.split("reset=", 1)[1].split("&")[0]
    if not token:
        return None, "That reset link is missing its code."
    with db() as conn:
        row = conn.execute("SELECT * FROM password_resets WHERE token_hash=?", (token_hash(token),)).fetchone()
    if not row:
        return None, "That reset link isn't valid. Ask for a new one."
    if row["used_at"]:
        return None, "That reset link was already used. Ask for a new one."
    if row["expires_at"] < datetime.now().isoformat(timespec="seconds"):
        return None, "That reset link has expired. Ask for a new one."
    return row["user_id"], ""


def reset_password(token, password, confirm):
    """Set a new password with a valid link. Returns (ok, message)."""
    uid, err = check_reset_token(token)
    if not uid:
        return False, err
    rules = password_problems(password, confirm)
    if not (rules["length"] and rules["mix"]):
        return False, "Your password needs at least 8 characters, with a letter and a number."
    if not rules["match"]:
        return False, "The two passwords don't match yet."
    salt, pw_hash = hash_password(password)
    now = datetime.now().isoformat(timespec="seconds")
    with db() as conn:
        conn.execute("UPDATE users SET salt=?, pw_hash=?, email_verified=1, verified_at=COALESCE(verified_at, ?) "
                     "WHERE user_id=?", (salt, pw_hash, now, uid))     # the reset link proves they own the inbox
        conn.execute("UPDATE password_resets SET used_at=? WHERE user_id=? AND used_at IS NULL", (now, uid))
        user = conn.execute("SELECT name, email FROM users WHERE user_id=?", (uid,)).fetchone()
    send_in_background(user["email"], "password_changed", "Your FitPlan password was changed",
                       f"Hi {user['name']},\n\nYour FitPlan password was changed on {now.replace('T', ' at ')}.\n"
                       "If this wasn't you, use 'Forgot password?' straight away.\n\nFitPlan",
                       email_page("Your password was changed",
                                  [f"Your FitPlan password was changed on {now.replace('T', ' at ')}.",
                                   "If this wasn't you, use <b>Forgot password?</b> on the sign-in page straight away."]))
    return True, "Your password is changed. Sign in with your new password."


# ---------------- Email check: a 6-digit code ----------------
with db() as conn:
    conn.execute("""CREATE TABLE IF NOT EXISTS email_codes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, code_hash TEXT NOT NULL,
        created_at TEXT NOT NULL, expires_at TEXT NOT NULL, used_at TEXT, tries INTEGER DEFAULT 0)""")


def code_hash(uid, code):
    return hashlib.sha256(f"{uid}:{code}".encode()).hexdigest()


def needs_email_check(uid):
    """True when email works on this FitPlan and the member hasn't confirmed their address yet."""
    if not EMAIL_READY or is_test_member(uid):
        return False
    with db() as conn:
        row = conn.execute("SELECT email_verified FROM users WHERE user_id=?", (uid,)).fetchone()
    return bool(row) and not row["email_verified"]


def send_email_code(uid):
    """Email a new 6-digit code (older unused codes stop working). Returns (ok, message)."""
    user = get_user(uid)
    if not user:
        return False, "That account was not found."
    now = datetime.now()
    with db() as conn:
        recent = conn.execute("SELECT COUNT(*) FROM email_codes WHERE user_id=? AND created_at>?",
                              (uid, (now - timedelta(hours=1)).isoformat(timespec="seconds"))).fetchone()[0]
        if recent >= CODES_PER_HOUR:
            return False, "You asked for a lot of codes. Please wait an hour, or use the last code we sent."
        conn.execute("UPDATE email_codes SET used_at='replaced' WHERE user_id=? AND used_at IS NULL", (uid,))
        code = f"{secrets.randbelow(10 ** 6):06d}"
        conn.execute("INSERT INTO email_codes (user_id, code_hash, created_at, expires_at) VALUES (?,?,?,?)",
                     (uid, code_hash(uid, code), now.isoformat(timespec="seconds"),
                      (now + timedelta(minutes=CODE_MINUTES)).isoformat(timespec="seconds")))
    name = user["name"] or "there"
    text = (f"Hi {name},\n\nYour FitPlan code is {code}\n\nEnter it in FitPlan to confirm your email. It works once, "
            f"for {CODE_MINUTES} minutes.\nIf you didn't sign up for FitPlan, ignore this email.\n\nFitPlan")
    page = email_page(f"Your FitPlan code: {code}",
                      [f"Hi {html.escape(name)}, enter this code in FitPlan to confirm your email:",
                       f"<span style='display:inline-block;font-family:Consolas,monospace;font-size:30px;letter-spacing:6px;"
                       f"background:#EFF6FF;color:#1E3A8A;border-radius:10px;padding:12px 20px'>{code}</span>",
                       f"It works once, for {CODE_MINUTES} minutes. If you didn't sign up for FitPlan, ignore this email."])
    ok, status = send_email(user["email"], "email_code", f"Your FitPlan code: {code}", text, page)
    print(f"  [email] code for {uid}: {'sent' if ok else status} (only its hash is saved, expires in {CODE_MINUTES} min)")
    if not ok:
        return False, "We couldn't send the email just now. Please try again in a minute."
    return True, f"We sent a 6-digit code to {user['email']}."


def verify_email_code(uid, code):
    """Check a code. Returns (ok, message). Wrong codes count as tries."""
    code = re.sub(r"\D", "", code or "")
    if len(code) != 6:
        return False, "Please enter the 6 digits from the email."
    now = datetime.now().isoformat(timespec="seconds")
    with db() as conn:
        row = conn.execute("SELECT * FROM email_codes WHERE user_id=? AND used_at IS NULL ORDER BY id DESC LIMIT 1",
                           (uid,)).fetchone()
        if not row:
            return False, "That code is no longer active. Send a new code."
        if row["expires_at"] < now:
            return False, "That code has expired. Send a new code."
        if row["tries"] >= CODE_TRIES:
            return False, "Too many wrong tries. Send a new code."
        if row["code_hash"] != code_hash(uid, code):
            conn.execute("UPDATE email_codes SET tries=tries+1 WHERE id=?", (row["id"],))
            left = CODE_TRIES - row["tries"] - 1
            return False, f"That code doesn't match. {left} {'try' if left == 1 else 'tries'} left." if left else \
                "That code doesn't match, and that was the last try. Send a new code."
        conn.execute("UPDATE email_codes SET used_at=? WHERE id=?", (now, row["id"]))
        conn.execute("UPDATE users SET email_verified=1, verified_at=? WHERE user_id=?", (now, uid))
    print(f"  [email] {uid} confirmed their email")
    return True, "Your email is verified."


print("Email:", "test mode (emails saved as files)" if EMAIL_TEST_DIR else
      f"ready via {EMAIL_VIA} (sending from {EMAIL_FROM})" if EMAIL_READY else
      "off (optional: add FITPLAN_EMAIL + FITPLAN_EMAIL_PASSWORD to send sign-up and reset emails)")


# ==========================================================================
# Cell 8c - Google Calendar: each member connects their own Google Calendar
# ==========================================================================
# > NEW. "Connect Google Calendar" opens Google's sign-in. FitPlan asks only for the scope
# > calendar.app.created: it can make its own "FitPlan workouts" calendar and change events in
# > THAT calendar only, never the member's other calendars. Each saved plan becomes one event per
# > workout day (at the member's usual workout time, with a reminder 30 minutes before). When a new
# > plan is saved for the same week, the old events are replaced. Disconnect deletes the FitPlan
# > calendar and revokes the access. A random "state" value protects the sign-in from forgery.
# > The member's Google key (refresh token) stays in fitplan_users.db and is never shown.
# > /google/sender (only with the FITPLAN_SETUP_KEY secret) makes the Gmail key for Cell 8b once.
import urllib.parse
from zoneinfo import ZoneInfo

CAL_SCOPE = "https://www.googleapis.com/auth/calendar.app.created"
GMAIL_SCOPE = "https://www.googleapis.com/auth/gmail.send"
CAL_API = "https://www.googleapis.com/calendar/v3"
SETUP_KEY = secret("FITPLAN_SETUP_KEY")
CAL_READY = bool(GOOGLE_FAKE or (GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET))

with db() as conn:
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS google_links (
        user_id TEXT PRIMARY KEY, refresh_token TEXT NOT NULL, calendar_id TEXT, connected_at TEXT,
        last_sync TEXT, last_error TEXT);
    CREATE TABLE IF NOT EXISTS google_events (
        user_id TEXT, plan_id TEXT, week_start TEXT, day_idx INTEGER, event_id TEXT,
        PRIMARY KEY (user_id, plan_id, day_idx));
    CREATE TABLE IF NOT EXISTS oauth_states (
        state TEXT PRIMARY KEY, user_id TEXT, kind TEXT, redirect_uri TEXT, created_at TEXT, used_at TEXT);
    """)


class FakeGoogle:
    """A pretend Google for offline tests: same answers, nothing leaves the computer."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.calendars, self.events, self.sent, self.revoked, self.n = {}, {}, [], [], 0

    def handle(self, method, url, token, form, body):
        self.n += 1
        path = url.split("googleapis.com", 1)[-1]
        if path == "/token":
            if form.get("grant_type") == "authorization_code":
                return {"access_token": "fake-access", "refresh_token": f"fake-refresh-{form['code']}", "expires_in": 3600}
            return {"access_token": "fake-access", "expires_in": 3600}
        if path.startswith("/revoke"):
            self.revoked.append(form.get("token"))
            return {}
        if path.endswith("/messages/send"):
            self.sent.append(body["raw"])
            return {"id": f"msg-{self.n}"}
        if path == "/calendar/v3/calendars" and method == "POST":
            cid = f"fitplan-{self.n}@group.calendar.google.com"
            self.calendars[cid] = body
            return {"id": cid, **body}
        m = re.match(r"/calendar/v3/calendars/([^/]+)(/events(?:/([^/?]+))?)?", path)
        cid = urllib.parse.unquote(m.group(1))
        if not m.group(2):
            self.calendars.pop(cid, None)
            return {}
        if method == "POST":
            eid = f"ev{self.n}"
            self.events[eid] = {**body, "calendar": cid}
            return {"id": eid}
        eid = m.group(3)
        if method == "DELETE":
            self.events.pop(eid, None)
            return {}
        self.events[eid] = {**self.events.get(eid, {}), **body}
        return {"id": eid}


FAKE_GOOGLE = FakeGoogle()


def google_link(uid):
    with db() as conn:
        row = conn.execute("SELECT * FROM google_links WHERE user_id=?", (uid,)).fetchone()
    return dict(row) if row else None


def google_signin_url(uid, redirect_uri, kind="calendar"):
    """Start Google's sign-in. The random state is saved and checked when Google sends the member back."""
    state = secrets.token_urlsafe(24)
    with db() as conn:
        conn.execute("DELETE FROM oauth_states WHERE created_at < ?",
                     ((datetime.now() - timedelta(hours=1)).isoformat(timespec="seconds"),))
        conn.execute("INSERT INTO oauth_states VALUES (?,?,?,?,?,NULL)",
                     (state, uid, kind, redirect_uri, datetime.now().isoformat(timespec="seconds")))
    params = {"client_id": GOOGLE_CLIENT_ID or "fake-client", "redirect_uri": redirect_uri, "response_type": "code",
              "scope": GMAIL_SCOPE if kind == "sender" else CAL_SCOPE, "access_type": "offline",
              "prompt": "consent", "state": state}
    if GOOGLE_FAKE:
        return redirect_uri.rsplit("/google/", 1)[0] + "/google/fake-consent?" + urllib.parse.urlencode(params)
    return "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)


def google_callback(code, state, error=""):
    """Google sends the member back here. Returns (ok, message, kind, extra)."""
    with db() as conn:
        row = conn.execute("SELECT * FROM oauth_states WHERE state=?", (state or "",)).fetchone()
        if not row or row["used_at"]:
            return False, "This sign-in link is not valid any more. Go back to FitPlan and try again.", "", ""
        if row["created_at"] < (datetime.now() - timedelta(minutes=15)).isoformat(timespec="seconds"):
            return False, "This sign-in took too long. Go back to FitPlan and try again.", "", ""
        conn.execute("UPDATE oauth_states SET used_at=? WHERE state=?", (datetime.now().isoformat(timespec="seconds"), state))
    if error or not code:
        return False, "Google sign-in was cancelled. Nothing was connected.", row["kind"], ""
    try:
        tok = google_call("POST", "https://oauth2.googleapis.com/token",
                          form={"code": code, "client_id": GOOGLE_CLIENT_ID, "client_secret": GOOGLE_CLIENT_SECRET,
                                "redirect_uri": row["redirect_uri"], "grant_type": "authorization_code"})
    except Exception as e:
        print(f"  [google] sign-in failed: {str(e)[:200]}")
        return False, "Google didn't accept the sign-in. Please try again.", row["kind"], ""
    if not tok.get("refresh_token"):
        return False, "Google didn't send a long-lasting key. Remove FitPlan at myaccount.google.com/permissions and try again.", row["kind"], ""
    if row["kind"] == "sender":
        print("  [google] Gmail sender key created (shown once on the setup page)")
        return True, "Gmail sender connected.", "sender", tok["refresh_token"]
    uid = row["user_id"]
    with db() as conn:
        conn.execute("INSERT OR REPLACE INTO google_links (user_id, refresh_token, connected_at) VALUES (?,?,?)",
                     (uid, tok["refresh_token"], datetime.now().isoformat(timespec="seconds")))
    print(f"  [calendar] {uid} connected Google Calendar")
    ok, msg = calendar_sync(uid)
    return True, "Google Calendar connected. " + msg, "calendar", uid


def fitplan_calendar(uid, access):
    """The member's 'FitPlan workouts' calendar, made the first time."""
    link = google_link(uid)
    if link.get("calendar_id"):
        return link["calendar_id"]
    tz = (get_profile(uid) or {}).get("timezone") or DEFAULT_TZ
    cal = google_call("POST", f"{CAL_API}/calendars", token=access,
                      body={"summary": "FitPlan workouts", "description": "Made by FitPlan. Your saved training plans.",
                            "timeZone": tz})
    with db() as conn:
        conn.execute("UPDATE google_links SET calendar_id=? WHERE user_id=?", (cal["id"], uid))
    print(f"  [calendar] created calendar \"FitPlan workouts\" for {uid}")
    return cal["id"]


def plan_events(uid, plan):
    """One Google Calendar event per workout day of a saved plan (days already past are skipped)."""
    prof = get_profile(uid) or {}
    tz, at = user_tz(uid), prof.get("workout_time") or DEFAULT_TIME
    minutes = int(prof.get("session_minutes") or 60)
    today = datetime.now(ZoneInfo(tz)).date().isoformat()
    out = []
    for i, d in enumerate(plan["days"]):
        if d["rest"] or d["date"] < today:
            continue
        start = datetime.fromisoformat(f"{d['date']}T{at}:00")
        lines = [it["label"] for it in d["items"]]
        out.append((i, {"summary": f"FitPlan: {d['session']}",
                        "description": "\n".join(lines) + "\n\nTick it off in FitPlan > My calendar" +
                                       (f": {APP_URL}" if APP_URL else "."),
                        "start": {"dateTime": start.isoformat(), "timeZone": tz},
                        "end": {"dateTime": (start + timedelta(minutes=minutes)).isoformat(), "timeZone": tz},
                        "reminders": {"useDefault": False, "overrides": [{"method": "popup", "minutes": 30}]},
                        "colorId": "9"}))
    return out


def calendar_sync(uid):
    """Put every saved plan for this week or later in Google Calendar. Newer plans replace older ones
    for the same week. Returns (ok, message)."""
    link = google_link(uid)
    if not link:
        return False, "Google Calendar isn't connected."
    try:
        access = google_access_token(link["refresh_token"])
        cid = fitplan_calendar(uid, access)
        today = date.today().isoformat()
        claimed, want = set(), {}                           # newest plan wins each date it covers
        for p_ in list_plans(uid):                          # newest first
            if p_["week_end"] < today:
                continue
            for i, ev in plan_events(uid, p_):
                d_ = p_["days"][i]["date"]
                if d_ not in claimed:
                    want[(p_["plan_id"], i)] = (p_, ev)
            claimed |= {d["date"] for d in p_["days"]}
        keep = {k[0] for k in want}
        with db() as conn:
            old = conn.execute("SELECT * FROM google_events WHERE user_id=?", (uid,)).fetchall()
        added = moved = removed = 0
        for r in old:                                       # events of replaced days come out
            if (r["plan_id"], r["day_idx"]) not in want:
                try:
                    google_call("DELETE", f"{CAL_API}/calendars/{urllib.parse.quote(cid)}/events/{r['event_id']}", token=access)
                except RuntimeError:
                    pass                                    # already deleted in Google
                removed += 1
                with db() as conn:
                    conn.execute("DELETE FROM google_events WHERE user_id=? AND plan_id=? AND day_idx=?",
                                 (uid, r["plan_id"], r["day_idx"]))
        have = {(r["plan_id"], r["day_idx"]): r["event_id"] for r in old if (r["plan_id"], r["day_idx"]) in want}
        for (pid, i), (p_, ev) in want.items():
                eid = have.get((pid, i))
                if eid:
                    google_call("PATCH", f"{CAL_API}/calendars/{urllib.parse.quote(cid)}/events/{eid}", token=access, body=ev)
                    moved += 1
                else:
                    eid = google_call("POST", f"{CAL_API}/calendars/{urllib.parse.quote(cid)}/events", token=access, body=ev)["id"]
                    added += 1
                    with db() as conn:
                        conn.execute("INSERT OR REPLACE INTO google_events VALUES (?,?,?,?,?)",
                                     (uid, p_["plan_id"], p_["week_start"], i, eid))
        now = now_for(uid).isoformat(timespec="seconds")
        with db() as conn:
            conn.execute("UPDATE google_links SET last_sync=?, last_error=NULL WHERE user_id=?", (now, uid))
        print(f"  [calendar] synced {uid}: {added} added, {moved} updated, {removed} removed")
        n = added + moved
        return True, (f"{n} workout{'s' if n != 1 else ''} in your Google Calendar, each with a reminder 30 minutes before."
                      if n else "No upcoming workouts to add yet. Save a plan and it appears there.")
    except Exception as e:
        with db() as conn:
            conn.execute("UPDATE google_links SET last_error=? WHERE user_id=?", (str(e)[:200], uid))
        print(f"  [calendar] sync failed for {uid}: {str(e)[:200]}")
        return False, "Google Calendar didn't answer. Try 'Sync now' in a minute, or disconnect and connect again."


def calendar_sync_later(uid):
    """After a plan is saved: update whichever calendar the member connected, in the background."""
    if google_link(uid):
        threading.Thread(target=calendar_sync, args=(uid,), daemon=True).start()
    c = cal_connection(uid)
    if c and c["kind"] == "email":
        threading.Thread(target=email_calendar_sync, args=(uid,), daemon=True).start()


def calendar_disconnect(uid):
    """Delete the FitPlan calendar from the member's Google account and revoke FitPlan's access."""
    link = google_link(uid)
    if not link:
        return True, "Google Calendar was not connected."
    try:
        access = google_access_token(link["refresh_token"])
        if link.get("calendar_id"):
            google_call("DELETE", f"{CAL_API}/calendars/{urllib.parse.quote(link['calendar_id'])}", token=access)
        google_call("POST", "https://oauth2.googleapis.com/revoke", form={"token": link["refresh_token"]})
    except Exception as e:
        print(f"  [calendar] disconnect: Google said {str(e)[:120]} (the link is removed here anyway)")
    with db() as conn:
        conn.execute("DELETE FROM google_links WHERE user_id=?", (uid,))
        conn.execute("DELETE FROM google_events WHERE user_id=?", (uid,))
    print(f"  [calendar] {uid} disconnected Google Calendar")
    return True, "Disconnected. The FitPlan workouts calendar was removed from your Google Calendar."


# ---------------- Live date and time zone, and calendars without Google sign-in ----------------
# > The member's device tells FitPlan its time zone at sign-in, so "today" and "tomorrow" are the member's
# > own, not the server's (Render runs on UTC). Two calendar connections need no Google Cloud at all:
# >   "Send to my email": each workout day is emailed as a calendar invite (Brevo). Gmail, Outlook and Apple
# >     add it to the calendar. Every date keeps the same invite id, so a changed plan UPDATES the event
# >     (sequence + 1) and a removed workout is CANCELLED.
# >   "Calendar link": a private .ics address any calendar app can subscribe to (rest days included).
with db() as conn:
    have = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
    for col, kind in [("tz", "TEXT"), ("cal_prompted", "INTEGER DEFAULT 0")]:
        if col not in have:
            conn.execute(f"ALTER TABLE users ADD COLUMN {col} {kind}")
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS cal_conn (
        user_id TEXT PRIMARY KEY, kind TEXT NOT NULL, email TEXT, feed_token TEXT, connected_at TEXT, last_sync TEXT);
    CREATE TABLE IF NOT EXISTS cal_email_events (
        user_id TEXT, day TEXT, seq INTEGER, fingerprint TEXT, PRIMARY KEY (user_id, day));
    """)


def user_tz(uid):
    with db() as conn:
        row = conn.execute("SELECT tz FROM users WHERE user_id=?", (uid,)).fetchone()
    tz = (row["tz"] if row else None) or (get_profile(uid) or {}).get("timezone") or DEFAULT_TZ
    try:
        ZoneInfo(tz)
        return tz
    except Exception:
        return DEFAULT_TZ


# Some browsers still report old zone names (Chrome in India says "Asia/Calcutta").
OLD_TZ_NAMES = {"Asia/Calcutta": "Asia/Kolkata", "Asia/Katmandu": "Asia/Kathmandu", "Asia/Saigon": "Asia/Ho_Chi_Minh",
                "Asia/Rangoon": "Asia/Yangon", "Europe/Kiev": "Europe/Kyiv", "America/Buenos_Aires": "America/Argentina/Buenos_Aires",
                "US/Central": "America/Chicago", "US/Eastern": "America/New_York", "US/Pacific": "America/Los_Angeles",
                "US/Mountain": "America/Denver", "Pacific/Truk": "Pacific/Chuuk", "Atlantic/Faeroe": "Atlantic/Faroe"}


def set_user_tz(uid, tz):
    """Saved at sign-in from the member's device (e.g. America/Chicago)."""
    tz = OLD_TZ_NAMES.get(tz or "", tz or "")
    try:
        ZoneInfo(tz)
    except Exception:
        return
    if tz:
        with db() as conn:
            conn.execute("UPDATE users SET tz=? WHERE user_id=?", (tz, uid))


def now_for(uid):
    return datetime.now(ZoneInfo(user_tz(uid)))


def today_for(uid):
    return now_for(uid).date()


def cal_connection(uid):
    """The member's calendar connection: google / email / link, or None."""
    if google_link(uid):
        g = google_link(uid)
        return {"kind": "google", "connected_at": g["connected_at"], "last_sync": g.get("last_sync"), "email": None}
    with db() as conn:
        row = conn.execute("SELECT * FROM cal_conn WHERE user_id=?", (uid,)).fetchone()
    return dict(row) if row else None


def day_map(uid):
    """date -> (plan, day index), the newest saved plan wins each date."""
    out = {}
    for p_ in list_plans(uid):                       # newest first
        for i, d in enumerate(p_["days"]):
            out.setdefault(d["date"], (p_, i))
    return out


def _ics_time(day_iso, hhmm, tz, add_min=0):
    local = datetime.fromisoformat(f"{day_iso}T{hhmm}:00").replace(tzinfo=ZoneInfo(tz)) + timedelta(minutes=add_min)
    return local.astimezone(ZoneInfo("UTC")).strftime("%Y%m%dT%H%M%SZ")


def _ics_text(t):
    return str(t).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def ics_vevent(uid, day_iso, d, seq=0, status="CONFIRMED", attendee=None, all_day_rest=False):
    prof = get_profile(uid) or {}
    tz, at, mins = user_tz(uid), prof.get("workout_time") or DEFAULT_TIME, int(prof.get("session_minutes") or 60)
    lines = ["BEGIN:VEVENT", f"UID:fitplan-{uid}-{day_iso}@fitplan", f"DTSTAMP:{datetime.utcnow():%Y%m%dT%H%M%SZ}",
             f"SEQUENCE:{seq}", f"STATUS:{status}"]
    if d is None or (d["rest"] and all_day_rest):
        nxt = (date.fromisoformat(day_iso) + timedelta(days=1)).strftime("%Y%m%d")
        lines += [f"DTSTART;VALUE=DATE:{day_iso.replace('-', '')}", f"DTEND;VALUE=DATE:{nxt}",
                  "SUMMARY:FitPlan: Rest day", "TRANSP:TRANSPARENT"]
    else:
        lines += [f"DTSTART:{_ics_time(day_iso, at, tz)}", f"DTEND:{_ics_time(day_iso, at, tz, mins)}",
                  f"SUMMARY:{_ics_text('FitPlan: ' + re.sub(r'[*]', '', d['session']))}",
                  f"DESCRIPTION:{_ics_text(chr(10).join(it['label'] for it in d['items']) + chr(10) + chr(10) + 'Tick it off in FitPlan > My calendar' + (': ' + APP_URL if APP_URL else '.'))}",
                  "BEGIN:VALARM", "ACTION:DISPLAY", "DESCRIPTION:Workout in 30 minutes", "TRIGGER:-PT30M", "END:VALARM"]
    if attendee:
        lines += [f"ORGANIZER;CN=FitPlan:mailto:{EMAIL_FROM or 'fitplan@example.com'}",
                  f"ATTENDEE;CN=You;ROLE=REQ-PARTICIPANT;PARTSTAT=ACCEPTED;RSVP=FALSE:mailto:{attendee}"]
    return lines + ["END:VEVENT"]


def ics_calendar(events, method=None):
    head = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//FitPlan//ITS58100//EN", "CALSCALE:GREGORIAN",
            "X-WR-CALNAME:FitPlan workouts"] + ([f"METHOD:{method}"] if method else [])
    return "\r\n".join(head + [l for ev in events for l in ev] + ["END:VCALENDAR"]) + "\r\n"


def email_calendar_sync(uid):
    """Send an invite for every new or changed workout day, and a cancel for removed ones. Returns a message."""
    c = cal_connection(uid)
    if not c or c["kind"] != "email":
        return "Email invites are not connected."
    today = today_for(uid).isoformat()
    want = {day: (p_, i) for day, (p_, i) in day_map(uid).items() if day >= today and not p_["days"][i]["rest"]}
    with db() as conn:
        sent = {r["day"]: dict(r) for r in conn.execute("SELECT * FROM cal_email_events WHERE user_id=?", (uid,))}
    new = upd = cancelled = 0
    for day, (p_, i) in sorted(want.items()):
        d = p_["days"][i]
        fp = hashlib.sha256(json.dumps([d["session"], [it["label"] for it in d["items"]],
                                        (get_profile(uid) or {}).get("workout_time"), user_tz(uid)]).encode()).hexdigest()[:16]
        old = sent.get(day)
        if old and old["fingerprint"] == fp:
            continue
        seq = (old["seq"] + 1) if old else 0
        ics = ics_calendar([ics_vevent(uid, day, d, seq, attendee=c["email"])], "REQUEST")
        when = date.fromisoformat(day)
        subject = f"FitPlan: {re.sub(r'[*]', '', d['session'])} · {wshort(when)} {time_label((get_profile(uid) or {}).get('workout_time'))}"
        body = [f"{'Updated' if old else 'New'} workout on {when:%A %d %B}:"] + [html.escape(it["label"]) for it in d["items"]]
        ok, _ = send_email(c["email"], "calendar_invite", subject, "\n".join(body), email_page(subject, body), (ics, "REQUEST"))
        if ok:
            with db() as conn:
                conn.execute("INSERT OR REPLACE INTO cal_email_events VALUES (?,?,?,?)", (uid, day, seq, fp))
            upd += bool(old)
            new += not old
    for day, old in sent.items():
        if day >= today and day not in want:
            ics = ics_calendar([ics_vevent(uid, day, None, old["seq"] + 1, "CANCELLED", attendee=c["email"])], "CANCEL")
            ok, _ = send_email(c["email"], "calendar_cancel", f"FitPlan: workout removed · {wshort(date.fromisoformat(day))}",
                               "This workout is no longer in your plan.", email_page("Workout removed", ["This day is now a rest day."]),
                               (ics, "CANCEL"))
            if ok:
                cancelled += 1
                with db() as conn:
                    conn.execute("DELETE FROM cal_email_events WHERE user_id=? AND day=?", (uid, day))
    with db() as conn:
        conn.execute("UPDATE cal_conn SET last_sync=? WHERE user_id=?", (now_for(uid).isoformat(timespec="seconds"), uid))
    print(f"  [calendar] email invites for {uid}: {new} new, {upd} updated, {cancelled} cancelled")
    return (f"{new} new and {upd} updated workout invite(s) sent to {c['email']}." if new or upd
            else "Your calendar already has every workout.") + (f" {cancelled} removed." if cancelled else "")


def connect_calendar(uid, kind, email=None):
    """Connect one calendar way (the member can only have one at a time). Returns (ok, message)."""
    if kind == "email":
        email = (email or "").strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return False, "Please type a valid email address."
        if not EMAIL_READY:
            return False, "Email isn't set up on this FitPlan, so invites can't be sent."
    if google_link(uid) and kind != "google":
        calendar_disconnect(uid)
    token = secrets.token_urlsafe(18) if kind == "link" else None
    with db() as conn:
        conn.execute("DELETE FROM cal_email_events WHERE user_id=?", (uid,))
        conn.execute("INSERT OR REPLACE INTO cal_conn (user_id, kind, email, feed_token, connected_at) VALUES (?,?,?,?,?)",
                     (uid, kind, email, token, datetime.now().isoformat(timespec="seconds")))
        conn.execute("UPDATE users SET cal_prompted=1 WHERE user_id=?", (uid,))
    print(f"  [calendar] {uid} connected: {kind}")
    if kind == "email":
        return True, email_calendar_sync(uid)
    return True, "Calendar link ready. Add it to your calendar app."


def disconnect_calendar(uid):
    if google_link(uid):
        calendar_disconnect(uid)
    c = cal_connection(uid)
    if c and c["kind"] == "email":
        with db() as conn:
            sent = [r["day"] for r in conn.execute("SELECT day FROM cal_email_events WHERE user_id=? AND day>=?",
                                                    (uid, today_for(uid).isoformat()))]
        for day in sent:                                   # take the future workouts out of their calendar
            ics = ics_calendar([ics_vevent(uid, day, None, 99, "CANCELLED", attendee=c["email"])], "CANCEL")
            send_in_background(c["email"], "calendar_cancel", f"FitPlan: workout removed · {wshort(date.fromisoformat(day))}",
                               "FitPlan was disconnected from your calendar.", email_page("Workout removed", ["FitPlan was disconnected."]),
                               (ics, "CANCEL"))
    with db() as conn:
        conn.execute("DELETE FROM cal_conn WHERE user_id=?", (uid,))
        conn.execute("DELETE FROM cal_email_events WHERE user_id=?", (uid,))
    print(f"  [calendar] {uid} disconnected their calendar")
    return "Disconnected. FitPlan no longer adds workouts to your calendar."


def feed_ics(token):
    """The private calendar link: every planned day from two weeks ago onwards, rest days as all-day events."""
    with db() as conn:
        row = conn.execute("SELECT user_id FROM cal_conn WHERE kind='link' AND feed_token=?", (token or "",)).fetchone()
    if not row:
        return None
    uid = row["user_id"]
    since = (today_for(uid) - timedelta(days=14)).isoformat()
    evs = [ics_vevent(uid, day, p_["days"][i], 0, all_day_rest=True) for day, (p_, i) in sorted(day_map(uid).items()) if day >= since]
    with db() as conn:
        conn.execute("UPDATE cal_conn SET last_sync=? WHERE user_id=?", (now_for(uid).isoformat(timespec="seconds"), uid))
    return ics_calendar(evs, "PUBLISH")



# ---------------- the web addresses Google sends people back to ----------------
def done_page(title, text, ok=True, extra=""):
    col = "#16A34A" if ok else "#DC2626"
    return ("<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>FitPlan</title></head><body style='margin:0;background:#F7F9FC;font-family:Inter,Arial,sans-serif;"
            "color:#0F172A'><div style='max-width:520px;margin:60px auto;background:#fff;border:1px solid #E2E8F0;"
            f"border-radius:16px;padding:28px'><div style='font-size:20px;font-weight:800;color:#2563EB'>FitPlan</div>"
            f"<div style='font-size:24px;font-weight:800;margin:14px 0 8px;color:{col}'>{html.escape(title)}</div>"
            f"<div style='font-size:15px;line-height:1.5'>{html.escape(text)}</div>{extra}"
            "<p style='color:#5B6B82;font-size:14px;margin-top:18px'>You can close this tab and go back to FitPlan.</p>"
            "</div><script>setTimeout(function(){try{if(window.opener){window.close()}}catch(e){}},2500)</script></body></html>")


def add_google_routes(server):
    """Add /google/callback (and the setup and test pages) to the running web server."""
    from fastapi.responses import HTMLResponse, RedirectResponse
    from fastapi import Request

    async def callback(request: Request, code: str = "", state: str = "", error: str = ""):
        ok, msg, kind, extra = await asyncio.to_thread(google_callback, code, state, error)
        if kind == "sender" and ok:
            box_ = ("<p style='font-size:14px'>Copy this key into Render &gt; Environment as <b>GMAIL_REFRESH_TOKEN</b>, "
                    "then remove FITPLAN_SETUP_KEY. It is shown only this once.</p><textarea readonly style='width:100%;"
                    f"height:90px;font-family:monospace'>{html.escape(extra)}</textarea>")
            return HTMLResponse(done_page("Gmail sender connected", "FitPlan can now send emails from this Gmail.", True, box_))
        return HTMLResponse(done_page("Connected" if ok else "Not connected", msg, ok))

    async def sender(request: Request, key: str = ""):
        if not SETUP_KEY or not secrets.compare_digest(key, SETUP_KEY):
            return HTMLResponse(done_page("Not available", "This setup page is switched off.", False), status_code=404)
        return RedirectResponse(google_signin_url("setup", base_url(request) + "/google/callback", "sender"))

    async def fake_consent(request: Request):
        q = dict(request.query_params)
        go = q["redirect_uri"] + "?" + urllib.parse.urlencode({"code": "test-" + secrets.token_hex(3), "state": q["state"]})
        no = q["redirect_uri"] + "?" + urllib.parse.urlencode({"error": "access_denied", "state": q["state"]})
        what = ("Send email on your behalf" if q.get("scope") == GMAIL_SCOPE else
                "Make its own calendar, and add, change and delete events only in that calendar")
        return HTMLResponse("<!doctype html><html><body style='font-family:Arial;background:#F1F5F9'><div style='max-width:460px;"
                            "margin:60px auto;background:#fff;border-radius:12px;padding:26px'><div style='color:#5B6B82'>"
                            "TEST MODE - pretend Google sign-in</div><h2>FitPlan wants to access your Google Account</h2>"
                            f"<ul><li>{what}</li></ul><a id='deny' href='{html.escape(no)}'>Cancel</a> &nbsp; "
                            f"<a id='allow' href='{html.escape(go)}' style='background:#2563EB;color:#fff;padding:10px 18px;"
                            "border-radius:8px;text-decoration:none'>Allow</a></div></body></html>")

    async def feed(token: str):
        from fastapi.responses import Response
        body = await asyncio.to_thread(feed_ics, token.removesuffix(".ics"))
        if body is None:
            return Response("Not found", status_code=404)
        return Response(body, media_type="text/calendar; charset=utf-8",
                        headers={"Content-Disposition": "inline; filename=fitplan.ics", "Cache-Control": "no-cache"})

    routes = [("/google/callback", callback), ("/google/sender", sender), ("/cal/{token}", feed)] + \
        ([("/google/fake-consent", fake_consent)] if GOOGLE_FAKE else [])
    for path, fn in routes:
        server.add_api_route(path, fn, methods=["GET"])
        server.router.routes.insert(0, server.router.routes.pop())     # before the app's own catch-all pages


import asyncio
print("Google Calendar:", "test mode (pretend Google)" if GOOGLE_FAKE else
      "ready" if CAL_READY else "off (add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET to turn it on)")


# ==========================================================================
# Cell 9 - Memory that survives a restart: SQLite store + MemoryGateway with roles
# ==========================================================================
# > NEW. Long-term memory moves from RAM to fitplan_memory.db (LangGraph SqliteStore).
# >   ("athletes", <member id>, "profile")  private memory, one namespace per member
# >   ("shared", "library")                 community workouts, shared by everyone
# >   ("audit", "log")                      every access decision (allowed or denied)
# > Every read and write goes through the MemoryGateway. An "actor" is WHO is asking:
# > the member, or one of the two agents acting FOR the signed-in member.
mem_conn = sqlite3.connect(MEMORY_DB, check_same_thread=False, isolation_level=None)
store = SqliteStore(mem_conn)
store.setup()

ALLOWED_KEYS = {"goal", "training_days", "split", "equipment", "session_minutes",
                "experience_level", "exercise_preferences", "plan_format"}
HEALTH_PATTERN = re.compile(
    r"\b(injur\w*|pain\w*|hurt\w*|aches?|aching|sprain\w*|strain(ed)?|tendinitis|"
    r"surgery|medication\w*|diagnos\w*|asthma|diabet\w*|blood pressure|pregnan\w*|illness)\b", re.IGNORECASE)

# Role-based access: what each kind of actor may do. "own" = only for the signed-in member.
ROLE_RIGHTS = {
    "member":           {"read_private": "own", "write_private": "own", "read_library": True,
                         "propose_share": "own", "decide_share": "own", "update_record": "own"},
    "progress_analyst": {"read_private": "own", "write_private": False, "read_library": True,
                         "propose_share": "own", "decide_share": False, "update_record": False},
    "planner":          {"read_private": "own", "write_private": False, "read_library": True,
                         "propose_share": False, "decide_share": False, "update_record": False},
}
REVIEW_DAYS = 90


class AccessDenied(Exception):
    pass


class MemoryGateway:
    """The only code path that touches long-term memory. Checks the role first, logs every decision."""

    def __init__(self, store):
        self.store = store

    # ---------- helpers ----------
    @staticmethod
    def ns(owner):
        return ("athletes", owner, "profile")

    LIB = ("shared", "library")

    def log(self, actor, action, target, allowed, note=""):
        entry = {"time": datetime.now().isoformat(timespec="seconds"), "role": actor[0], "acting_for": actor[1],
                 "action": action, "target": target, "allowed": allowed, "note": note}
        self.store.put(("audit", "log"), f"{time.time_ns()}", entry)
        print(f"  [gateway] {'ALLOW' if allowed else 'DENIED'} {action} {target} by {actor[0]} for {actor[1]}"
              + (f" - {note}" if note else ""))

    def check(self, actor, right, owner, target):
        role, acting_for = actor
        rule = ROLE_RIGHTS.get(role, {}).get(right, False)
        ok = rule is True or (rule == "own" and acting_for == owner)
        if not ok:
            self.log(actor, right, target, False, "not allowed for this role or member")
            raise AccessDenied(f"{role} acting for {acting_for} may not {right} on {target}")
        return True

    # ---------- private memory ----------
    def read_profile(self, actor, owner):
        self.check(actor, "read_private", owner, f"{owner}/profile")
        return {i.key: i.value for i in self.store.search(self.ns(owner), limit=50)}

    def write_profile(self, actor, owner, key, value, source="member statement"):
        self.check(actor, "write_private", owner, f"{owner}/profile/{key}")
        old = self.store.get(self.ns(owner), key)
        if old and old.value["value"] == value:
            return "unchanged"
        self.store.put(self.ns(owner), key, {"value": value, "previous_value": old.value["value"] if old else None,
                                             "updated_at": datetime.now().isoformat(timespec="seconds"),
                                             "source": source})
        return "corrected" if old else "created"

    # ---------- a member's other private spaces: plans, check-ins, saved workouts ----------
    @staticmethod
    def space(owner, kind):
        return ("athletes", owner, kind)

    def private_put(self, actor, owner, kind, key, value):
        self.check(actor, "write_private", owner, f"{owner}/{kind}/{key}")
        self.store.put(self.space(owner, kind), key, value)

    def private_get(self, actor, owner, kind, key):
        self.check(actor, "read_private", owner, f"{owner}/{kind}/{key}")
        item = self.store.get(self.space(owner, kind), key)
        return item.value if item else None

    def private_list(self, actor, owner, kind):
        self.check(actor, "read_private", owner, f"{owner}/{kind}")
        return [i.value for i in self.store.search(self.space(owner, kind), limit=500)]

    # ---------- shared library ----------
    def _all_records(self):
        return [i.value for i in self.store.search(self.LIB, limit=500)]

    def library_all(self, actor):
        """Everything the actor may see: approved records for all, plus the actor's own pending/old ones."""
        self.check(actor, "read_library", None, "shared/library")
        return [r for r in self._all_records() if r["status"] == "approved" or r["author"] == actor[1]]

    def library_search(self, actor, equipment="any", max_minutes=None):
        """What agents may use in a plan: approved AND current versions only."""
        self.check(actor, "read_library", None, "shared/library")
        self.review_library()                     # flag out-of-date records before anyone uses them
        allowed = _equipment_allowed(equipment) if equipment and equipment != "any" else None
        out = []
        for r in self._all_records():
            if r["status"] != "approved" or r.get("superseded_by"):
                continue
            if allowed and r["equipment"] not in allowed:
                continue
            if max_minutes and r["minutes"] > max_minutes:
                continue
            out.append(r)
        self.log(actor, "read_library", "shared/library", True, f"{len(out)} approved, current records")
        return out

    def library_propose(self, actor, author, rec):
        """An agent (or the member) proposes a record. It is saved as PENDING, never published."""
        self.check(actor, "propose_share", author, "shared/library")
        rid = rec.get("record_id") or f"lib-{secrets.token_hex(2)}"
        now = datetime.now()
        value = {"record_id": rid, "version": 1, "title": rec["title"], "minutes": int(rec["minutes"]),
                 "equipment": rec["equipment"], "level": rec.get("level", "beginner"),
                 "exercises": list(rec["exercises"]), "author": author, "proposed_by": actor[0],
                 "status": "pending", "superseded_by": None, "why": rec.get("why", ""),
                 "notes": rec.get("notes", ""), "performed_on": rec.get("performed_on"),
                 "result": rec.get("result", ""), "plan_day": rec.get("plan_day"), "shared_at": None,
                 "created_at": now.isoformat(timespec="seconds"),
                 "review_after": (now + pd.Timedelta(days=REVIEW_DAYS)).date().isoformat(),
                 "history": [f"{now:%d %b}: proposed by {actor[0].replace('_', ' ')}"]}
        self.store.put(self.LIB, f"{rid}-v1", value)
        self.log(actor, "propose_share", f"{rid} v1", True, "saved as pending, author must approve")
        return rid

    def _get(self, rid, version=None):
        recs = [r for r in self._all_records() if r["record_id"] == rid]
        if version:
            recs = [r for r in recs if r["version"] == version]
        return max(recs, key=lambda r: r["version"]) if recs else None

    def library_decide(self, actor, rid, approve, edits=None):
        """Only the author decides whether a pending record is published. The author may edit the
        title, exercises and add notes for other members before sharing."""
        rec = self._get(rid)
        if not rec:
            return "missing"
        self.check(actor, "decide_share", rec["author"], f"{rid} v{rec['version']}")
        if approve:
            changed = {k: v for k, v in (edits or {}).items() if k in ("title", "exercises", "notes") and v and v != rec.get(k)}
            if changed:
                rec.update(changed)
                rec["history"].append(f"{datetime.now():%d %b}: edited by the author before sharing ({', '.join(changed)})")
            rec["status"] = "approved"
            rec["shared_at"] = datetime.now().isoformat(timespec="seconds")
            rec["history"].append(f"{datetime.now():%d %b}: approved by the author")
            self.store.put(self.LIB, f"{rid}-v{rec['version']}", rec)
            self.log(actor, "decide_share", f"{rid} v{rec['version']}", True, "approved -> published")
            return "approved"
        self.store.delete(self.LIB, f"{rid}-v{rec['version']}")
        self.log(actor, "decide_share", f"{rid} v{rec['version']}", True, "rejected -> deleted, nothing shared")
        return "rejected"

    def library_update(self, actor, rid, changes, note):
        """Only the author corrects a record. A new version is written; the old one is marked superseded."""
        old = self._get(rid)
        self.check(actor, "update_record", old["author"] if old else None, f"{rid}")
        new = {**old, **changes, "version": old["version"] + 1, "status": "approved", "superseded_by": None,
               "review_after": (datetime.now() + pd.Timedelta(days=REVIEW_DAYS)).date().isoformat(),
               "history": old["history"] + [f"{datetime.now():%d %b}: corrected by the author - {note}"]}
        old["superseded_by"] = new["version"]
        old["status"] = "superseded"
        old["history"] = old["history"] + [f"{datetime.now():%d %b}: replaced by version {new['version']}"]
        self.store.put(self.LIB, f"{rid}-v{old['version']}", old)
        self.store.put(self.LIB, f"{rid}-v{new['version']}", new)
        self.log(actor, "update_record", f"{rid} v{old['version']} -> v{new['version']}", True, note)
        return new["version"]

    def review_library(self):
        """Code check (no LLM): mark approved records outdated when they use an exercise that is no longer
        in the library, clash with the author's current preferences, or are past their review date."""
        lib = set(pd.read_csv(LIB_PATH)["exercise"])
        flagged = []
        for r in self._all_records():
            if r["status"] != "approved" or r.get("superseded_by"):
                continue
            reason = ""
            missing = [e for e in r["exercises"] if e.split(" x")[0].strip() not in lib]
            prefs = (self.store.get(self.ns(r["author"]), "exercise_preferences") or None)
            avoid = (prefs.value["value"].lower() if prefs else "")
            clash = [e for e in r["exercises"] if any(w in avoid for w in [f"no {e.split(' x')[0].strip()}",
                                                                           f"no {e.split(' x')[0].strip()}s"])]
            if missing:
                reason = f"uses exercises no longer in the library: {', '.join(missing)}"
            elif clash:
                reason = f"clashes with the author's current preferences ({avoid})"
            elif r.get("review_after") and r["review_after"] < date.today().isoformat():
                reason = "older than the 90-day review date"
            if reason:
                r["status"] = "outdated"
                r["history"].append(f"{datetime.now():%d %b}: marked out of date - {reason}")
                self.store.put(self.LIB, f"{r['record_id']}-v{r['version']}", r)
                self.log(("member", "system"), "review_library", f"{r['record_id']} v{r['version']}", True,
                         f"outdated: {reason}")
                flagged.append((r["record_id"], reason))
        return flagged


gateway = MemoryGateway(store)


def check_memory_candidate(key, value):
    """Policy check in code: is this safe and useful to keep long term?"""
    if key not in ALLOWED_KEYS:
        return False, f"'{key}' is not a profile field we keep"
    if not value or len(str(value).strip()) < 2:
        return False, "empty value"
    if HEALTH_PATTERN.search(str(value)):
        return False, "health detail - never stored"
    return True, "ok"


def sync_profile(uid):
    """Copy profile-form fields that memory does not have yet (chat corrections are never overwritten)."""
    me = ("member", uid)
    mems = gateway.read_profile(me, uid)
    prof = get_profile(uid) or {}
    for k in PROFILE_TO_MEMORY:
        if k not in mems and prof.get(k) not in (None, ""):
            gateway.write_profile(me, uid, k, str(prof[k]), source="profile form")


def member_details(uid):
    """What the agents may see from the profile form: body details only with consent; never name or email."""
    prof = get_profile(uid)
    if not prof:
        return {}
    if not prof["consent_llm"]:
        return {"note": "member did not allow body details to be shared with the AI"}
    return {"age": calc_age(prof["dob"]), "sex": prof["sex"], "height_cm": prof["height_cm"], "weight_kg": prof["weight_kg"]}


@tool
def search_library(equipment: str = "full gym", max_minutes: int = 0) -> list:
    """Community workouts other members chose to share (approved, current versions only).

    equipment: what the member has, e.g. 'full gym', 'dumbbells', 'bodyweight'.
    max_minutes: longest workout that fits (0 = any length).
    """
    actor = CURRENT_ACTOR.get("planner") or ("planner", "unknown")
    recs = gateway.library_search(actor, equipment, max_minutes or None)
    return [{k: r[k] for k in ["record_id", "version", "title", "minutes", "equipment", "level", "exercises"]} | {"shared_by": r["author"]}
            for r in recs]


CURRENT_ACTOR = {}      # set by the planner node: the tool runs FOR the signed-in member

print("Memory store:", MEMORY_DB)
try:
    gateway.read_profile(("planner", "test-member-B"), "test-member-A")
except AccessDenied as e:
    print("Access check works:", e)


# ==========================================================================
# Cell 10 - Workflow state
# ==========================================================================
# > One conversation's state, saved per thread_id by the SQLite checkpointer.
class PlanState(TypedDict, total=False):
    session_user: str
    athlete_id: str
    request: str
    member: dict
    memories: dict
    understanding: dict
    memory_log: list
    history: dict
    recovery: dict
    route: str
    progress_report: dict          # NEW: the Progress Checker's hand-off to the Plan Coach
    share_rid: str                 # NEW: a community workout the Progress Checker proposed
    messages: Annotated[list, add_messages]
    plan: str
    plan_issues: list
    plan_fixes: int
    approved: bool
    feedback: str
    revisions: int
    status: str
    share_status: str
    reply: str
    work_order: list               # NEW: the Coordinator's remaining steps (which agent works next)
    coordinator_log: list          # NEW: every assignment and report-back the Coordinator made
    last_step: str                 # NEW: which agent just reported back to the Coordinator
    next_step: str                 # NEW: where the Coordinator sends the work next
    plan_start: str                # NEW: first day of the plan (ISO date), from the message (or given by the app)
    plan_end: str                  # NEW: last day of the plan (ISO date)
    plan_dates_note: dict          # NEW: why the dates could not be used (past, too long...) and the question to ask
    plan_offer: dict               # NEW: dates the Coordinator offers ("Did you mean...?"), used when the member says yes
    date_answer: str               # NEW: the member's reply to the date question
    today: str                     # NEW: today's date in the member's own time zone (from their device)


# ==========================================================================
# Cell 10b - Plan dates: which days the plan covers
# ==========================================================================
# > NEW. The member says the dates in the message ("plan from tomorrow for one week", "from next Monday",
# > "2 Dec to 15 Dec", "one month from 1 December", "the next 10 days"). CODE reads them first, so the
# > common phrasings work the same every time; wording the code does not know is read by the LLM and then
# > checked by the same code rules. Rules: a start date
# > alone gives 7 days; a length alone starts tomorrow; an end date alone starts tomorrow; "next week" is
# > next Monday to Sunday. A plan is 1 to 31 days, cannot start in the past or more than 60 days ahead.
# > When a plan is wanted but no dates are given, the Coordinator ASKS the member instead of guessing.
MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
WEEKDAYS = [d.lower() for d in DAYS]
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14, "twenty": 20, "thirty": 30}
MAX_PLAN_DAYS, MAX_DAYS_AHEAD = 31, 60


def next_monday(today=None):
    t = today or date.today()
    return t + timedelta(days=7 - t.weekday())
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAY = r"(mon|tue|wed|thu|fri|sat|sun)(?:day|s|sday|nesday|r|rs|rsday|urday)?\b"
DATE_PATTERNS = [
    ("iso", re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")),
    ("dm", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}(?:\s+(\d{{4}}))?")),
    ("md", re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?")),
    ("slash", re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")),
    ("rel", re.compile(r"\b(day after tomorrow|today|tomorrow)\b")),
    ("wd", re.compile(rf"\b(?:(next|this|coming)\s+)?{_DAY}\b")),
]


def add_months(d, n=1):
    m = d.month - 1 + n
    y, m = d.year + m // 12, m % 12 + 1
    for day in (d.day, 30, 29, 28):
        try:
            return d.replace(year=y, month=m, day=day)
        except ValueError:
            continue


def _future_year(month, day, today):
    """'2 Dec' means the next 2 December from today (this year, or next year if it has passed)."""
    d = date(today.year, month, day)
    return d if d >= today - timedelta(days=MAX_DAYS_AHEAD) else date(today.year + 1, month, day)


def find_dates(text, today):
    """Every date mentioned, in the order written: [(position, date, explicit_year)]."""
    found, taken = [], []
    for kind, pat in DATE_PATTERNS:
        for m in pat.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            try:
                if kind == "iso":
                    d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                elif kind == "dm":
                    d = date(int(m.group(3)), MONTHS[m.group(2)[:3]], int(m.group(1))) if m.group(3) else \
                        _future_year(MONTHS[m.group(2)[:3]], int(m.group(1)), today)
                elif kind == "md":
                    d = date(int(m.group(3)), MONTHS[m.group(1)[:3]], int(m.group(2))) if m.group(3) else \
                        _future_year(MONTHS[m.group(1)[:3]], int(m.group(2)), today)
                elif kind == "slash":                       # US style: month/day
                    y = m.group(3)
                    d = date((2000 + int(y)) if y and len(y) == 2 else int(y), int(m.group(1)), int(m.group(2))) if y else \
                        _future_year(int(m.group(1)), int(m.group(2)), today)
                elif kind == "rel":
                    d = today + timedelta(days={"today": 0, "tomorrow": 1, "day after tomorrow": 2}[m.group(1)])
                else:
                    # a weekday counts as a date only in date words ("from Monday", "next Friday"), so
                    # "I train Monday, Tuesday and Saturday" is read as training days, not as dates
                    if not m.group(1) and not re.search(r"\b(from|starting|start|starts|beginning|begin|on|until|till|"
                                                        r"til|to|through|thru|by|ending|after)\s+$", text[:m.start()]):
                        continue
                    wd = [w[:3] for w in WEEKDAYS].index(m.group(2))
                    if m.group(1) == "next":                 # "next Friday" = the Friday of next week
                        d = today + timedelta(days=7 - today.weekday() + wd)
                    elif m.group(1) == "this":               # "this Friday" = this week's Friday (can be today)
                        d = today + timedelta(days=(wd - today.weekday()) % 7)
                    else:                                    # a bare "Monday" = the next Monday after today
                        d = today + timedelta(days=((wd - today.weekday()) % 7) or 7)
            except (ValueError, KeyError):
                continue
            found.append((m.start(), d))
            taken.append((m.start(), m.end()))
    return sorted(found)


def find_length(text):
    """'for 2 weeks', 'one month', 'next 10 days', '3-day' -> number of days (a month is a calendar month)."""
    m = re.search(r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fourteen|twenty|thirty)"
                  r"[\s-]*(day|days|week|weeks|month|months)\b(?!\s*(?:a|per|each|every)\s+(?:week|month))", text)
    if not m:
        if re.search(r"\b(fortnight)\b", text):
            return ("days", 14)
        return None
    n = int(m.group(1)) if m.group(1).isdigit() else NUMBER_WORDS[m.group(1)]
    unit = m.group(2).rstrip("s")
    return ("months", n) if unit == "month" else ("days", n * (7 if unit == "week" else 1))


def short(d):
    return f"{d.day} {d:%b}"


def wshort(d):
    return f"{d:%a} {d.day} {d:%b}"


def parse_plan_dates(text, today=None):
    """The dates a plan should cover. Returns None (no dates given), a problem
    {"error": <the coach's question>, "kind": past|too_long|reversed|day_only|too_far, "offer": {...} or None},
    or {"start", "end", "days", "label"} with ISO dates."""
    today = today or date.today()
    t = " " + (text or "").lower().replace("’", "'") + " "
    dates = find_dates(t, today)
    length = find_length(t)
    start = end = None
    if dates:
        if len(dates) >= 2:
            start, end = dates[0][1], dates[1][1]
        else:
            pos, d = dates[0]
            before = t[:pos]
            if re.search(r"\b(until|till|til|to|through|thru|ending|ends|end on|up to|before)\s*(the\s+)?$", before):
                start, end = today + timedelta(days=1), d
            else:
                start = d
    if start is None and re.search(r"\bnext week\b", t):
        start = today + timedelta(days=(7 - today.weekday()) or 7)
        if not length and end is None:
            end = start + timedelta(days=6)
    if start is None and re.search(r"\bthis week\b", t):
        start, end = today, today + timedelta(days=6 - today.weekday())
    if start is None and re.search(r"\b(this |the )?weekend\b", t):
        sat = today + timedelta(days=(5 - today.weekday()) % 7)
        start, end = (today, today) if today.weekday() == 6 else (max(sat, today), sat + timedelta(days=1))
    if start is None:
        m = re.search(r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)\b", t)
        if m and 1 <= int(m.group(1)) <= 31:                       # "from the 7th": which month? ask
            n, d = int(m.group(1)), None
            for k in range(0, 3):
                try:
                    c = add_months(today.replace(day=1), k).replace(day=n)
                except ValueError:
                    continue
                if c >= today:
                    d = c
                    break
            if d:
                e = d + timedelta(days=(length[1] if length and length[0] == "days" else 7) - 1)
                return {"error": f"Do you mean {wshort(d)}? If yes, I'll plan {range_label(d, e)}. "
                                 "Reply \u201cyes\u201d, or type the date you meant.", "kind": "day_only",
                        "offer": {"start": d.isoformat(), "end": e.isoformat()}}
    if start is None and (length or end):
        start = today + timedelta(days=1)
    if start is None:
        return None
    if end is None:
        if length and length[0] == "months":
            end = add_months(start, length[1]) - timedelta(days=1)
        else:
            end = start + timedelta(days=(length[1] if length else 7) - 1)
    days = (end - start).days + 1
    if start < today:
        return {"error": f"{short(start)} has already passed (today is {wshort(today)}). When should the plan start? "
                         f"For example \u201cfrom tomorrow\u201d or \u201cfrom {short(next_monday(today))}\u201d.",
                "kind": "past", "offer": None}
    if days < 1:
        ok = (start - end).days + 1 <= MAX_PLAN_DAYS and end >= today
        return {"error": f"The end date ({short(end)}) is before the start date ({short(start)}). "
                         + (f"Did you mean {short(end)} \u2013 {short(start)}? Reply \u201cyes\u201d, or type the dates again."
                            if ok else "Please type the dates again."),
                "kind": "reversed", "offer": {"start": end.isoformat(), "end": start.isoformat()} if ok else None}
    if (start - today).days > MAX_DAYS_AHEAD:
        return {"error": f"{short(start)} is more than {MAX_DAYS_AHEAD} days away. Please pick a start date within the "
                         "next two months.", "kind": "too_far", "offer": None}
    if days > MAX_PLAN_DAYS:
        e1 = add_months(start, 1) - timedelta(days=1)
        return {"error": f"That's about {days} days, and a plan can be up to one month. Shall I plan the first month, "
                         f"{range_label(start, e1)}? Reply \u201cyes\u201d, or type other dates.",
                "kind": "too_long", "offer": {"start": start.isoformat(), "end": e1.isoformat()}}
    return {"start": start.isoformat(), "end": end.isoformat(), "days": days, "label": range_label(start, end)}


YES_WORDS = {"yes", "y", "yeah", "yep", "yup", "ok", "okay", "sure", "correct", "right", "yes please", "please do", "do it"}


def is_yes(text):
    return re.sub(r"[^a-z ]", "", (text or "").lower()).strip() in YES_WORDS


def ask_dates_text(note, answer="", today=None):
    """What the Coordinator says when it still needs dates (it keeps asking until they are clear)."""
    today = today or date.today()
    if note and note.get("error"):
        return note["error"]
    a = (answer or "").strip()
    if a and len(re.findall(r"[a-z0-9]+", a.lower())) <= 2:
        return ("I still need a date to plan from. When should it start? You can say \u201ctomorrow\u201d, "
                f"\u201cnext Monday\u201d or a date like \u201c{short(next_monday(today))}\u201d.")
    if a:
        return (f"I couldn't find a date in \u201c{a}\u201d. When should the plan start? For example "
                f"\u201cfrom {short(today + timedelta(days=13))}\u201d or \u201cfrom next Monday\u201d.")
    return ASK_DATES


def confirm_dates_text(start, end, today=None):
    today = today or date.today()
    return (f"Got it. Today is {wshort(today)}, so I'll plan {range_label(start, end)}. Your team is starting now. "
            "The plan appears below for your OK.")


def range_label(start, end):
    s, e = (date.fromisoformat(x) if isinstance(x, str) else x for x in (start, end))
    days = (e - s).days + 1
    return f"{s:%a} {s.day} {s:%b} – {e:%a} {e.day} {e:%b %Y} ({days} day{'s' if days != 1 else ''})"


def plan_dates_list(start, end):
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    return [s + timedelta(days=i) for i in range((e - s).days + 1)]


ASK_DATES = ("Sure! Which dates should the plan cover? Tell me a start date and how long, for example "
             "\u201cfrom 7 Dec for one week\u201d or \u201c7 Dec to 20 Dec\u201d. A plan can be up to one month.")


def follow_up_request(previous, answer):
    """The member answers the date question: the answer is read together with the earlier request."""
    return f"{previous.rstrip()} {answer.strip()}"
_demo_today = date(2026, 11, 30)
print("Plan dates ready. Examples (today = Mon 30 Nov 2026):")
for _t in ["Plan from tomorrow for one week", "Plan from 2 Dec to 15 Dec", "Plan my workouts"]:
    print(f"   {_t!r:40} -> {parse_plan_dates(_t, _demo_today)}")


# ==========================================================================
# Cell 11 - Nodes 1-3: load memory, understand the request, update memory
# ==========================================================================
def load_memory(state: PlanState) -> PlanState:
    uid = state["athlete_id"]
    me = ("member", state["session_user"])
    if state["session_user"] == uid:
        sync_profile(uid)
    mems = gateway.read_profile(me, uid)
    print(f"  [load_memory] {len(mems)} private records for {uid}")
    return {"memories": mems, "member": member_details(uid), "plan": "", "status": "", "reply": "",
            "plan_issues": [], "plan_fixes": 0, "progress_report": {}, "share_rid": "", "share_status": "",
            "work_order": None, "coordinator_log": [], "last_step": "", "next_step": "",
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]}


UNDERSTAND_PROMPT = """
You read one message from a gym member to their training coach.

Today is {today}.
Profile already stored: {profile}
Message: {request}

Return JSON only, no code fence:
{{"wants_plan": true, "asks_question": false, "topic": "training", "pain_or_injury": false,
  "this_week_notes": "", "profile_updates": [{{"key": "...", "value": "..."}}],
  "plan_start": "", "plan_end": ""}}

Rules:
- wants_plan: true if they ask for a training plan, a change to one, or how they are progressing.
- asks_question: true if they ask for advice or information that is NOT a training plan: a meal plan,
  what to eat, protein, sleep, recovery, technique, motivation, or anything else.
- topic: "training", "nutrition", "recovery" or "other" (for questions not about fitness or health habits).
- pain_or_injury: true if they mention pain, injury, illness or a medical condition.
- this_week_notes: constraints for next week only. Empty if none.
- profile_updates: lasting facts the member stated about themselves, using ONLY these keys:
  goal, training_days, split, equipment, session_minutes, experience_level, exercise_preferences, plan_format.
  If they correct a stored fact, give the new full value. Never put health details here.
- plan_start, plan_end: the first and last date (YYYY-MM-DD) the plan should cover, if the message says when
  it starts, ends or how long it runs ("from tomorrow", "for two weeks", "2 Dec to 15 Dec"). A start with no
  length means 7 days. Leave both empty when the message gives no dates. Training days are NOT plan dates.
"""


def parse_json(text):
    raw = (text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except Exception:
            return {}


def state_today(state):
    try:
        return date.fromisoformat(state.get("today") or "")
    except ValueError:
        return date.today()


def understand_request(state: PlanState) -> PlanState:
    profile = {k: v["value"] for k, v in state.get("memories", {}).items()}
    today = state_today(state)
    u = parse_json(llm.invoke(UNDERSTAND_PROMPT.format(profile=json.dumps(profile), request=state["request"],
                                                       today=f"{today:%A %d %B %Y}")).content)
    llm_dates = (str(u.get("plan_start") or ""), str(u.get("plan_end") or ""))
    u = {"wants_plan": bool(u.get("wants_plan", True)), "pain_or_injury": bool(u.get("pain_or_injury", False)),
         "asks_question": bool(u.get("asks_question", False)), "topic": str(u.get("topic") or "training"),
         "this_week_notes": str(u.get("this_week_notes", "") or ""), "profile_updates": u.get("profile_updates", []) or []}
    print(f"  [understand_request] wants_plan={u['wants_plan']} question={u['asks_question']} topic={u['topic']} "
          f"pain={u['pain_or_injury']} updates={len(u['profile_updates'])}")
    if state.get("plan_start") and state.get("plan_end"):          # dates given directly by the app
        got = parse_plan_dates(f"from {state['plan_start']} to {state['plan_end']}", today)
    else:                                                          # read from the message: code first
        got = parse_plan_dates(state["request"], today)
        if got is None and all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", x) for x in llm_dates):
            got = parse_plan_dates(f"from {llm_dates[0]} to {llm_dates[1]}", today)  # wording the code did not know
            if got and "error" not in got:
                print("  [plan_dates] dates read by the LLM and checked by the same code rules")
    if got and "error" not in got:
        print(f"  [plan_dates] {got['label']}")
        return {"understanding": u, "plan_start": got["start"], "plan_end": got["end"], "plan_dates_note": {},
                "plan_offer": {}}
    note = got or {}
    print(f"  [plan_dates] {'not usable (' + note['kind'] + ')' if note else 'no dates given'}")
    return {"understanding": u, "plan_start": "", "plan_end": "", "plan_dates_note": note,
            "plan_offer": note.get("offer") or {}}


def update_memory(state: PlanState) -> PlanState:
    me, uid, log = ("member", state["session_user"]), state["athlete_id"], []
    for upd in state["understanding"]["profile_updates"]:
        k, v = str(upd.get("key", "")).strip(), str(upd.get("value", "")).strip()
        ok, why = check_memory_candidate(k, v)
        res = gateway.write_profile(me, uid, k, v) if ok else f"refused ({why})"
        log.append({"key": k, "value": v, "result": res})
        print(f"  [update_memory] {k} = '{v}' -> {res}")
    if state["understanding"]["pain_or_injury"]:
        print("  [update_memory] health detail mentioned -> not stored (policy)")
    return {"memory_log": log, "memories": gateway.read_profile(me, uid)}


# ==========================================================================
# Cell 12 - Route 1: what kind of request is this?
# ==========================================================================
# > pain or a medical condition -> safety reply | a question (meal plan, sleep, recovery...) -> coach
# > answer | no plan wanted -> acknowledge | no history -> starter week | otherwise -> the Progress
# > Checker. Decided BEFORE any data is read.
def route_request(state: PlanState) -> Literal["safety_response", "coach_answer", "acknowledge", "starter_setup",
                                               "progress_analyst"]:
    u = state["understanding"]
    if u["pain_or_injury"]:
        route = "safety_response"
    elif not u["wants_plan"] and u.get("asks_question"):
        route = "coach_answer"
    elif not u["wants_plan"]:
        route = "acknowledge"
    else:
        h = get_training_history.invoke({"athlete_id": state["athlete_id"]})
        route = "progress_analyst" if h["has_history"] else "starter_setup"
    print(f"  [route 1] -> {route}")
    return route


def safety_response(state: PlanState) -> PlanState:
    msg = ("You mentioned pain, an injury or a medical condition, so I won't plan or advise around it. Please check "
           "with a doctor, physiotherapist or registered dietitian first, then tell me what you are cleared to do "
           "and I'll plan from there.")
    print("  [safety_response] fixed safety reply")
    return {"status": "safety_stop", "route": "safety_response", "reply": msg}


def acknowledge(state: PlanState) -> PlanState:
    changed = [m for m in state.get("memory_log", []) if m.get("result") in ("created", "corrected")]
    print("  [acknowledge] " + ("profile updated, no plan requested" if changed else "nothing to do"))
    return {"status": "profile_updated", "route": "acknowledge",
            "reply": ("Got it, I've updated your profile. Ask me whenever you want next week's plan." if changed else
                      "Got it. Ask me for next week's plan, a meal plan, or how you're progressing.")}


COACH_PROMPT = """You are FitPlan's coach. A gym member asked a question that is not a training-plan request.
Answer it helpfully and briefly (under 220 words), in plain words, using markdown bullets or a small table if useful.

What you know about the member (use it to personalise):
Profile: {profile}
Body details (only if the member allowed it): {member}
Training last week: {training}

Rules:
- You may answer about nutrition and meal plans, protein, hydration, sleep, recovery, warm-ups, technique,
  motivation and general fitness. A meal plan = one example day (breakfast, lunch, dinner, snacks) with
  everyday foods and rough portions, matched to their goal.
- Never give medical advice, never suggest extreme diets, fasting protocols, supplements beyond basics
  (protein powder, creatine), or calorie targets below what a healthy adult needs. Never comment on body weight.
- If the question mentions a medical condition, allergy, pregnancy, medication or disordered eating, say kindly
  that a doctor or registered dietitian should guide this, and keep any tips general.
- If the question is not about fitness, food, sleep or health habits, reply in one sentence that you are a
  fitness coach and suggest what you can help with.
- End with one short line offering a related next step in FitPlan (for example, planning next week).

Question: {question}"""


def coach_answer(state: PlanState) -> PlanState:
    """Questions that are not plan requests: meal plans, protein, sleep, recovery, general fitness."""
    uid = state["athlete_id"]
    profile = {k: v["value"] for k, v in state.get("memories", {}).items()}
    with contextlib.redirect_stdout(io.StringIO()):
        h = get_training_history.invoke({"athlete_id": uid})
    training = {k: h.get(k) for k in ["sessions_planned", "sessions_completed", "volume_last_week_kg"]} if h.get("has_history") else "none logged"
    text = llm.invoke(COACH_PROMPT.format(profile=json.dumps(profile), member=json.dumps(state.get("member") or {}),
                                          training=json.dumps(training), question=state["request"])).content
    print(f"  [coach_answer] topic={state['understanding'].get('topic')} -> answered ({len(text.split())} words), nothing stored")
    return {"status": "answered", "route": "coach_answer", "reply": text.strip(), "last_step": "coach_answer"}


def starter_setup(state: PlanState) -> PlanState:
    print("  [starter_setup] no history -> beginner starter week (no progress report)")
    u = dict(state["understanding"])
    u["this_week_notes"] = (u.get("this_week_notes", "") + " No training history: build a beginner starter week "
                            "with light weights, 2-3 sets, technique focus.").strip()
    report = {"summary": "No workouts logged yet, so this is a gentle starter week.", "findings": [],
              "adherence": "-", "readiness": None, "zone": None}
    return {"understanding": u, "route": "starter_setup", "progress_report": report, "last_step": "starter_setup",
            "history": {"has_history": False}, "recovery": get_recovery_status.invoke({"athlete_id": state["athlete_id"]})}


# ==========================================================================
# Cell 13 - AGENT 1: the Progress Checker (progress_analyst)
# ==========================================================================
# > Its job: understand how training went. It reads three tools, then the LLM writes a
# > structured ProgressReport. That report is the HAND-OFF to the Plan Coach.
# > It may also propose ONE of the member's steady sessions for the community library;
# > the proposal is saved as pending and the member decides later (approve_share).
ANALYST_PROMPT = """You are the Progress Checker in a two-agent gym coaching team.
Your job is ONLY to analyse how the member's training went. You do not write plans.

Data from the tools:
{data}

Return JSON only, no code fence:
{{"summary": "one friendly sentence",
  "findings": [{{"id": "R1", "topic": "short name", "finding": "what the data shows, with numbers",
                "action": "what the Plan Coach should do"}}],
  "share_suggestion": null}}

Rules:
- 4 to 6 findings. Cover attendance, workload, readiness, and every lift whose target is
  "hold" or "deload", plus the lifts ready to go up. Use only numbers present in the data.
- Readiness yellow -> action: lighter first day, no max attempts. Red -> recovery first day.
- A missed session -> action: do not add it on top of next week.
- share_suggestion: if sharing_allowed is true and steady_session is not null, return
  {{"title": "a clear name", "why": "one sentence"}}; otherwise null.
- Never give medical advice."""


def steady_session(uid):
    """A session the member completed every week (code finds it; the agent decides whether to suggest it)."""
    log = pd.read_csv(LOG_PATH)
    df = log[log["athlete_id"] == uid]
    if df.empty:
        return None
    df = _with_weeks(df)
    best = None
    for (sess, dow), g in df.groupby([df["session"], df["date"].dt.weekday]):
        weeks = g.groupby("week_start")["completed"].all()
        if len(weeks) >= 3 and weeks.all():
            rpe = g["rpe"].mean()
            if best is None or rpe < best[0]:
                best = (rpe, sess, g)
    if not best:
        return None
    _, sess, g = best
    lib = pd.read_csv(LIB_PATH).set_index("exercise")
    exs = g.drop_duplicates("exercise")
    items = [f"{r.exercise} x {int(g[g.exercise == r.exercise]['set_no'].max())}x{int(r.target_reps)}" for r in exs.itertuples()]
    eq = sorted({lib.loc[e, "equipment"] for e in exs["exercise"] if e in lib.index})
    equipment = "dumbbell" if eq and set(eq) <= {"dumbbell", "bodyweight"} else ("bodyweight" if eq == ["bodyweight"] else "machine")
    return {"session": sess, "exercises": items, "minutes": 7 * len(items) + 5, "equipment": equipment}


def progress_analyst(state: PlanState) -> PlanState:
    uid = state["athlete_id"]
    actor = ("progress_analyst", state["session_user"])
    history = get_training_history.invoke({"athlete_id": uid})
    recovery = get_recovery_status.invoke({"athlete_id": uid})
    targets = get_progression_targets.invoke({"athlete_id": uid})
    print(f"  [progress_analyst] tools: get_training_history, get_recovery_status, get_progression_targets "
          f"({len(targets)} lifts)")
    prof = get_profile(uid) or {}
    steady = steady_session(uid)
    existing = {r["title"].lower() for r in gateway.library_all(actor)}
    data = {"profile": {k: v["value"] for k, v in state.get("memories", {}).items()},
            "last_week": {k: history.get(k) for k in ["sessions_planned", "sessions_completed", "missed_sessions",
                                                      "volume_last_week_kg", "volume_change_pct"]},
            "readiness": {k: recovery.get(k) for k in ["readiness", "zone", "guidance"]},
            "targets": targets, "sharing_allowed": bool(prof.get("share_suggestions")),
            "steady_session": steady}
    rep = parse_json(llm.invoke(ANALYST_PROMPT.format(data=json.dumps(data))).content)
    findings = [f for f in rep.get("findings", []) if isinstance(f, dict) and f.get("finding")]
    if not findings:          # invalid model output -> safe report built in code, noted in the trace
        print("  [progress_analyst] model output not usable -> code-built report")
        findings = [{"id": f"R{i + 1}", "topic": t["exercise"], "finding": t["reason"], "action": f"use {t['next_kg']} kg"}
                    for i, t in enumerate(targets[:5])]
    report = {"summary": rep.get("summary") or "Here is how last week went.",
              "adherence": f"{history['sessions_completed']}/{history['sessions_planned']}",
              "volume_change_pct": history.get("volume_change_pct"), "readiness": recovery.get("readiness"),
              "zone": recovery.get("zone"), "findings": findings[:6], "version": 1,
              "written_by": "progress_analyst", "written_at": datetime.now().isoformat(timespec="seconds")}
    share_rid = ""
    sug = rep.get("share_suggestion")
    if sug and steady and data["sharing_allowed"] and str(sug.get("title", "")).lower() not in existing:
        share_rid = gateway.library_propose(actor, uid, {"title": sug.get("title") or f"{steady['session']} session",
                                                         "minutes": steady["minutes"], "equipment": steady["equipment"],
                                                         "level": prof.get("experience_level", "beginner").lower(),
                                                         "exercises": steady["exercises"], "why": sug.get("why", "")})
    print(f"  [progress_analyst] reports back to the Coordinator: ProgressReport v1 ({len(report['findings'])} findings)")
    return {"progress_report": report, "history": history, "recovery": recovery, "route": "progress_analyst",
            "share_rid": share_rid, "last_step": "progress_analyst"}


# ==========================================================================
# Cell 14 - AGENT 2: the Plan Coach (planner) + code plan check
# ==========================================================================
# > Its job: turn the ProgressReport into next week's plan. It must use every finding,
# > calls its own tools (progression targets, exercise search, community library),
# > and the plan check in code makes sure it followed the tools and the profile.
PLANNER_SYSTEM = """You are the Plan Coach in a two-agent gym coaching team.
The Progress Checker has already analysed the member's training and handed you a ProgressReport.
Write the training plan for exactly the dates listed in the brief (one table row per date, in order).

Use your tools:
- get_progression_targets for the weight of every lift the member already does.
- search_exercises for any new or replacement exercise; use only exercises it returns.
- search_library for community workouts other members shared; you may add ONE that fits
  as a finisher or a whole session, naming it as "Library: <title> v<version>".

Rules:
- Act on EVERY finding in the ProgressReport and cite its id (R1, R2...) in the table.
- Train only on the member's training days and follow their split. Other days are rest days.
- Respect exercise_preferences. Keep each session within session_minutes (about 6-8 minutes per exercise).
- Never give medical advice or comment on body weight.

Format:
1. One line: "Readiness today: <score>/100 (<zone>) - <what you changed>".
2. A markdown table: Date | Session | Exercises (sets x reps @ kg) | Report
   The Date cell is the short date from the brief, e.g. "Tue 1 Dec". Days that are not training days are Rest.
3. One line starting "Why this plan:" that mentions the goal and at least one number."""

plan_tools = [get_progression_targets, search_exercises, search_library]
planner_llm = llm.bind_tools(plan_tools)
MAX_TOOL_ROUNDS = 4
MAX_PLAN_FIXES = 1
DAY_NAMES = [d.lower() for d in DAYS]


def parse_days(text):
    t = (text or "").lower()
    found = [d for d in DAY_NAMES if re.search(rf"\b{d[:3]}[a-z]*\b", t)]
    hit = re.search(r"\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*\s*(?:-|to|through)\s*(mon|tue|wed|thu|fri|sat|sun)", t)
    if hit and len(found) == 2:
        a, b = [d[:3] for d in DAY_NAMES].index(hit.group(1)), [d[:3] for d in DAY_NAMES].index(hit.group(2))
        found = DAY_NAMES[a:b + 1]
    return set(found)


def plan_rows(plan_md):
    rows = []
    for line in (plan_md or "").splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [re.sub(r"<br\s*/?>", "; ", c, flags=re.I).strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and not set(cells[0]) <= set("-: ") and cells[0].lower().strip("* ") not in ("day", "date"):
            rows.append(cells + [""] * (4 - len(cells)))
    return rows


def check_plan(plan_md, targets, profile):
    issues, rows = [], plan_rows(plan_md)
    if not rows:
        return ["the plan has no Day | Session | Exercises table"]
    names = sorted((t["exercise"] for t in targets), key=len, reverse=True)
    limit = {t["exercise"]: t["next_kg"] for t in targets}
    allowed = parse_days(profile.get("training_days", ""))
    mins = re.findall(r"\d+", str(profile.get("session_minutes", "")))
    max_ex = int(mins[0]) // 6 if mins else None
    for day, session, exercises, *_ in rows:
        rest = re.search(r"\b(rest|off)\b", f"{session} {exercises}".lower()) or exercises.strip() in ("", "-", "—")
        d = next((x for x in DAY_NAMES if day.lower().strip("* ").startswith(x[:3])), None)
        if allowed and d and not rest and d not in allowed:
            issues.append(f"{d.title()} has a session but is not one of the training days")
        if rest:
            continue
        n_ex = len(re.findall(r"\d+\s*[x×]\s*\d+", exercises))
        if max_ex and n_ex > max_ex:
            issues.append(f"{day.strip('* ')}: {n_ex} exercises will not fit in {mins[0]} minutes (max {max_ex})")
        for item in re.split(r"\s*[;•·\n]\s*", exercises):
            low = item.lower()
            name = next((n for n in names if n in low), None)
            kgs = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*kg", low)]
            if name and kgs and max(kgs) > limit[name] + 0.01:
                issues.append(f"{day.strip('* ')}: {name} at {max(kgs):g} kg is above the target of {limit[name]:g} kg")
    return issues


def quiet_targets(uid):
    with contextlib.redirect_stdout(io.StringIO()):
        return get_progression_targets.invoke({"athlete_id": uid})


def saved_for_planner(state):
    """The member's own saved copies of community workouts (the planner reads them FOR the member)."""
    try:
        recs = gateway.private_list(("planner", state["session_user"]), state["athlete_id"], "saved_workouts")
    except AccessDenied:
        return []
    return [{"title": r["title"], "exercises": r["exercises"], "notes": r.get("my_notes") or r.get("notes", "")}
            for r in recs][:5]


def planner(state: PlanState) -> PlanState:
    CURRENT_ACTOR["planner"] = ("planner", state["session_user"])
    msgs, new = state.get("messages", []), []
    if not msgs:
        profile = {k: v["value"] for k, v in state.get("memories", {}).items()}
        brief = (f"Member id: {state['athlete_id']}\n"
                 f"Long-term profile (memory): {json.dumps(profile)}\n"
                 f"Member details (shared with consent): {json.dumps(state.get('member') or {})}\n"
                 f"ProgressReport from the Progress Checker: {json.dumps(state.get('progress_report') or {})}\n"
                 f"Community workouts the member saved to their profile: {json.dumps(saved_for_planner(state))}\n"
                 f"Today (member's time): {state_today(state):%A %d %B %Y}\n"
                 f"Plan these dates ({len(plan_dates_list(state['plan_start'], state['plan_end']))} days): "
                 f"{', '.join(f'{d:%a} {d.day} {d:%b}' for d in plan_dates_list(state['plan_start'], state['plan_end']))}\n"
                 f"Notes for this plan only: {state['understanding']['this_week_notes'] or 'none'}\n"
                 f"Member's message: {state['request']}")
        new = [SystemMessage(PLANNER_SYSTEM), HumanMessage(brief)]
        msgs = new
        print("  [planner] received ProgressReport with "
              f"{len((state.get('progress_report') or {}).get('findings', []))} findings")
    rounds = sum(1 for m in msgs if isinstance(m, AIMessage) and m.tool_calls)
    reply = (planner_llm if rounds < MAX_TOOL_ROUNDS else llm).invoke(msgs)
    if reply.tool_calls:
        print(f"  [planner] calls tool(s): {[c['name'] for c in reply.tool_calls]}")
        return {"messages": new + [reply]}
    print("  [planner] plan drafted")
    profile = {k: v["value"] for k, v in state.get("memories", {}).items()}
    issues = check_plan(reply.content, quiet_targets(state["athlete_id"]), profile)
    fixes = state.get("plan_fixes", 0)
    if not issues:
        print("  [plan_check] passed: loads, training days and session length")
        return {"messages": new + [reply], "plan": reply.content, "plan_issues": [], "last_step": "planner"}
    for i in issues:
        print(f"  [plan_check] {i}")
    if fixes < MAX_PLAN_FIXES:
        fix = HumanMessage("Your plan breaks these rules:\n- " + "\n- ".join(issues) + "\nFix only these and return the full plan.")
        return {"messages": new + [reply, fix], "plan": reply.content, "plan_issues": issues, "plan_fixes": fixes + 1}
    return {"messages": new + [reply], "plan": reply.content, "plan_issues": issues, "last_step": "planner"}


def route_after_planner(state: PlanState) -> Literal["tools", "planner", "coordinator"]:
    """ROUTE 2: call tools, fix a failed plan check, or report the finished plan back to the Coordinator."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    if isinstance(last, HumanMessage):
        return "planner"
    return "coordinator"


# ==========================================================================
# Cell 15 - Human approval, revise, save, and the share approval
# ==========================================================================
CALENDAR = {}            # SIMULATION of the member's calendar
MAX_REVISIONS = 2


def human_approval(state: PlanState) -> PlanState:
    ans = interrupt({"kind": "plan", "question": "Save this plan to your calendar?", "athlete_id": state["athlete_id"],
                     "plan": state["plan"], "plan_check": state.get("plan_issues") or "passed",
                     "report": state.get("progress_report") or {},
                     "dates": range_label(state["plan_start"], state["plan_end"]) if state.get("plan_start") else ""})
    approved, feedback = bool(ans.get("approved")), str(ans.get("feedback", "") or "")
    print(f"  [human_approval] approved={approved}" + (f" feedback='{feedback}'" if feedback else ""))
    return {"approved": approved, "feedback": feedback}


def route_after_approval(state: PlanState) -> Literal["save_plan", "revise", "not_saved"]:
    """ROUTE 3: the member's decision."""
    if state["approved"]:
        return "save_plan"
    if state.get("feedback") and state.get("revisions", 0) < MAX_REVISIONS:
        return "revise"
    return "not_saved"


def revise(state: PlanState) -> PlanState:
    n = state.get("revisions", 0) + 1
    print(f"  [revise] revision {n}: feedback to the Plan Coach (the ProgressReport is reused, not recomputed)")
    return {"revisions": n, "plan_fixes": 0, "plan_issues": [], "last_step": "revise",
            "messages": [HumanMessage(f"The member rejected this plan. Feedback: {state['feedback']}. "
                                      "Revise it, keep the same format and still act on the ProgressReport.")]}


def save_plan(state: PlanState) -> PlanState:
    CALENDAR[state["athlete_id"]] = {"saved_at": datetime.now().isoformat(timespec="seconds"), "plan": state["plan"]}
    store.put(("calendar", state["athlete_id"]), "next_week", CALENDAR[state["athlete_id"]])
    rec = make_plan_record(state["plan"], state.get("plan_start"), state.get("plan_end"))   # the dated days to check off
    gateway.private_put(("member", state["session_user"]), state["athlete_id"], "plans", rec["plan_id"], rec)
    print(f"  [save_plan] plan {rec['plan_id']} for {range_label(rec['week_start'], rec['week_end'])} saved to My calendar")
    if cal_connection(state["athlete_id"]):
        print(f"  [save_plan] a calendar is connected: adding the workouts there in the background")
        calendar_sync_later(state["athlete_id"])
    return {"status": "saved"}


def not_saved(state: PlanState) -> PlanState:
    print("  [not_saved] nothing written to the calendar")
    return {"status": "not_saved"}


def route_after_plan(state: PlanState) -> Literal["approve_share", "finalize"]:
    return "approve_share" if state.get("share_rid") else "finalize"


def approve_share(state: PlanState) -> PlanState:
    """SECOND human approval: nothing reaches the community library without the author's yes."""
    rec = gateway._get(state["share_rid"])
    ans = interrupt({"kind": "share", "question": "Share this workout with the community?", "record": rec,
                     "shared_fields": ["title", "minutes", "equipment", "exercises (sets x reps, no weights)"],
                     "private_fields": ["goal", "body details", "readiness", "weights you lifted"]})
    res = gateway.library_decide(("member", state["session_user"]), state["share_rid"], bool(ans.get("approved")))
    print(f"  [approve_share] {res}")
    return {"share_status": res}


def finalize(state: PlanState) -> PlanState:
    print(f"  [finalize] status = {state.get('status')}" + (f", share = {state.get('share_status')}" if state.get("share_rid") else ""))
    return {}


# ==========================================================================
# Cell 15b - My calendar: daily check-in, the day's result, sharing a day, saving community workouts
# ==========================================================================
# > NEW. A saved plan becomes 7 dated days in the member's private space ("athletes", id, "plans").
# > Each day the member checks in (sleep, soreness, effort) and ticks every exercise done or not done.
# > FitPlan writes those sets to the workout log (so next week's Progress Checker sees them), works out
# > the day's rest score, and shows the result. The Progress Checker then PROPOSES sharing the workout;
# > the member can edit it and add notes before it is published. Other members can save a shared
# > workout into their own private space ("athletes", id, "saved_workouts") and edit their copy.
import sys
from datetime import timedelta

LIB_NAMES = sorted(pd.read_csv(LIB_PATH)["exercise"], key=len, reverse=True)
SETS_REPS = re.compile(r"(\d+)\s*[x×]\s*(\d+)")
KG = re.compile(r"@\s*(\d+(?:\.\d+)?)\s*kg", re.I)
ECHO_LOGS = True             # also write agent steps to the server log (Render / Colab output)


def server_log(text, prefix=""):
    """Write captured agent steps to the real server log, even while the app captures stdout."""
    if not ECHO_LOGS or not text:
        return
    for line in str(text).strip().splitlines():
        if line.strip():
            print(f"{prefix}{line}", file=sys.__stdout__, flush=True)


def parse_item(text):
    """'Barbell bench press 3x6 @ 85 kg' -> name, sets, reps, kg (name matched to the exercise library)."""
    t = re.sub(r"[*_`]", "", str(text)).strip(" -•·")
    low = t.lower()
    if low.startswith("library:"):
        return {"label": t, "name": t, "sets": None, "reps": None, "kg": None, "library": True}
    m, kg = SETS_REPS.search(low), KG.search(low)
    name = next((n for n in LIB_NAMES if n in low), (low[:m.start()] if m else low).strip(" :-–—,"))
    return {"label": t, "name": name, "sets": int(m.group(1)) if m else None, "reps": int(m.group(2)) if m else None,
            "kg": float(kg.group(1)) if kg else None, "library": False}


def next_monday(today=None):
    t = today or date.today()
    return t + timedelta(days=7 - t.weekday())


def make_plan_record(plan_md, start=None, end=None, today=None):
    """The approved plan as dated days. Without dates (older callers), next Monday to Sunday."""
    if not start:
        s0 = next_monday(today)
        start, end = s0.isoformat(), (s0 + timedelta(days=6)).isoformat()
    dates = plan_dates_list(start, end)
    rows = plan_rows(plan_md)
    def row_for(i, d):
        key = f"{d.day} {d:%b}".lower()
        for cells in rows:
            c = re.sub(r"[*]", "", cells[0]).lower()
            if re.search(rf"\b{key}\b", c) or d.isoformat() in c:
                return cells
        if len(rows) == len(dates):                       # same number of rows: take them in order
            return rows[i]
        if len(dates) <= 7:                               # a 7-day table that names weekdays only
            return next((cells for cells in rows if cells[0].lower().strip("* ").startswith(f"{d:%a}".lower())), None)
        return None
    days = []
    for i, d in enumerate(dates):
        cells = row_for(i, d)
        session, ex, report = (cells[1], cells[2], cells[3]) if cells else ("Rest", "", "")
        rest = (not cells) or bool(re.search(r"\b(rest|off)\b", session.lower())) or ex.strip() in ("", "-", "—")
        items = [] if rest else [parse_item(x) for x in re.split(r"\s*[;•·\n]\s*", ex) if x.strip() not in ("", "-", "—")]
        days.append({"day": f"{d:%A}", "date": d.isoformat(), "session": session,
                     "rest": rest, "items": items, "report": report, "checkin": None})
    now = datetime.now()
    return {"plan_id": f"plan-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}", "saved_at": now.isoformat(timespec="microseconds"),
            "week_start": start, "week_end": end, "days": days, "plan_md": plan_md}


def list_plans(uid):
    plans = gateway.private_list(("member", uid), uid, "plans")
    return sorted(plans, key=lambda p: p["saved_at"], reverse=True)


def readiness_on(uid, day_iso):
    """The rest score for one day, against the member's own earlier days."""
    m = pd.read_csv(METRICS_PATH)
    m = m[m["athlete_id"] == uid].sort_values("date")
    row = m[m["date"] == day_iso]
    if row.empty:
        return None, None
    base = m[m["date"] < day_iso].tail(28)
    base = base if not base.empty else row
    score = readiness_score(row.iloc[-1], _num(base["hrv_ms"].mean()), _num(base["resting_hr"].mean()))
    return score, ("green" if score >= 67 else "yellow" if score >= 34 else "red")


def complete_day(uid, plan_id, idx, done_labels, sleep, soreness, rhr=None, hrv=None, rpe=8):
    """Save a day's check-in and ticks. Returns (result, proposed record id or None, message)."""
    me = ("member", uid)
    plan = gateway.private_get(me, uid, "plans", plan_id)
    if not plan:
        return None, None, "That plan was not found."
    day = plan["days"][idx]
    try:
        sleep, soreness, rpe = float(sleep), float(soreness), float(rpe)
    except (TypeError, ValueError):
        return None, None, "Please enter your sleep hours and soreness."
    if not (0 <= sleep <= 16) or not (1 <= soreness <= 5):
        return None, None, "Sleep should be 0-16 hours and soreness 1-5."
    done_labels = [l for l in (done_labels or []) if any(l == it["label"] for it in day["items"])]
    m = pd.read_csv(METRICS_PATH)
    m = m[~((m["athlete_id"] == uid) & (m["date"] == day["date"]))]
    pd.concat([m, pd.DataFrame([{"date": day["date"], "athlete_id": uid, "sleep_hours": sleep, "soreness_1_5": soreness,
                                 "resting_hr": _num(rhr), "hrv_ms": _num(hrv)}])], ignore_index=True).to_csv(METRICS_PATH, index=False)
    log = pd.read_csv(LOG_PATH)
    log = log[~((log["athlete_id"] == uid) & (log["date"] == day["date"]))]
    sets_rows = []
    for it in day["items"]:
        done = it["label"] in done_labels
        if it["sets"] and it["reps"]:
            for s_ in range(1, it["sets"] + 1):
                sets_rows.append({"date": day["date"], "athlete_id": uid, "session": re.sub(r"\s*\(.*?\)", "", day["session"]),
                                  "exercise": it["name"], "set_no": s_, "target_reps": it["reps"],
                                  "reps": it["reps"] if done else 0, "weight_kg": it["kg"] or 0.0,
                                  "rpe": rpe if done else None, "completed": done})
    pd.concat([log, pd.DataFrame(sets_rows)], ignore_index=True).to_csv(LOG_PATH, index=False)
    score, zone = readiness_on(uid, day["date"])
    d0, total = date.fromisoformat(day["date"]), len(day["items"])
    result = {"date": day["date"], "weekday": day["day"], "nice_date": d0.strftime("%A %d %B %Y"),
              "iso_week": d0.isocalendar()[1], "plan_week": plan["week_start"], "readiness": score, "zone": zone,
              "done": len(done_labels), "total": total, "pct": round(100 * len(done_labels) / total) if total else 0,
              "done_labels": done_labels, "sleep": sleep, "soreness": soreness, "rpe": rpe,
              "saved_at": now_for(uid).isoformat(timespec="seconds")}
    day["checkin"] = result
    gateway.private_put(me, uid, "plans", plan_id, plan)
    gateway.log(me, "daily_checkin", f"{uid}/plans/{day['date']}", True,
                f"{len(done_labels)}/{total} done, readiness {score}, {len(sets_rows)} sets logged")
    rid = None
    if done_labels and (get_profile(uid) or {}).get("share_suggestions"):
        rid = suggest_day_share(uid, plan_id, idx, "progress_analyst")
    return result, rid, ""


DAY_SHARE_PROMPT = """You are the Progress Checker in a gym coaching team. A member just finished this workout:
session: {session}; date: {date}; exercises done: {exercises}; result: {result}.
Suggest sharing it with the community. Return JSON only, no code fence:
{{"title": "a short, clear workout name (max 6 words)", "why": "one friendly sentence on why others might like it"}}"""


def suggest_day_share(uid, plan_id, idx, role="progress_analyst"):
    """The Progress Checker (or the member) proposes the day's workout for the community: saved as PENDING."""
    plan = gateway.private_get(("member", uid), uid, "plans", plan_id)
    day, key = plan["days"][idx], f"{plan_id}:{idx}"
    for r in gateway.library_all(("member", uid)):
        if r.get("plan_day") == key and r["status"] in ("pending", "approved"):
            return r["record_id"]
    ck = day.get("checkin") or {}
    done = [it for it in day["items"] if it["label"] in ck.get("done_labels", []) and not it.get("library")]
    if not done:
        return None
    exercises = [f"{it['name']} x {it['sets']}x{it['reps']}" if it["sets"] else it["name"] for it in done]
    result = f"{ck.get('done')} of {ck.get('total')} exercises done, rest score {ck.get('readiness')}"
    out = parse_json(llm.invoke(DAY_SHARE_PROMPT.format(session=day["session"], date=day["date"],
                                                        exercises="; ".join(exercises), result=result)).content)
    title = str(out.get("title") or f"{re.sub(r'[(].*?[)]', '', day['session']).strip()} workout").strip()[:60]
    lib = pd.read_csv(LIB_PATH).set_index("exercise")
    eq = sorted({lib.loc[it["name"], "equipment"] for it in done if it["name"] in lib.index})
    equipment = "bodyweight" if eq == ["bodyweight"] else "dumbbell" if eq and set(eq) <= {"dumbbell", "bodyweight"} else "machine"
    prof = get_profile(uid) or {}
    rid = gateway.library_propose((role, uid), uid, {
        "title": title, "minutes": 7 * len(done) + 5, "equipment": equipment,
        "level": str(prof.get("experience_level") or "beginner").lower(), "exercises": exercises,
        "why": str(out.get("why") or "finished it today"), "performed_on": day["date"], "result": result, "plan_day": key})
    print(f"  [progress_analyst] suggested sharing {day['day']}'s workout as '{title}' ({rid}, pending)")
    return rid


def save_copy(uid, rid):
    """A member saves someone else's shared workout into their OWN private space. The original is unchanged."""
    me = ("member", uid)
    rec = next((r for r in gateway.library_search(me, "any") if r["record_id"] == rid), None)
    if not rec:
        return "That workout can't be saved: it is not ready to use (out of date or not shared)."
    if rec["author"] == uid:
        return "This is your own workout. It is already yours."
    copy = {"record_id": rid, "title": rec["title"], "exercises": list(rec["exercises"]), "notes": rec.get("notes", ""),
            "author": rec["author"], "source_version": rec["version"], "my_version": 1, "my_notes": "",
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "history": [f"{datetime.now():%d %b}: saved from {member_name(rec['author'])}'s version {rec['version']}"]}
    gateway.private_put(me, uid, "saved_workouts", rid, copy)
    gateway.log(me, "save_copy", f"{rid} v{rec['version']} -> {uid}/saved_workouts", True, "private copy; original unchanged")
    return f"Saved “{rec['title']}” to your workouts. Your AI team can now use it in your plans."


def update_copy(uid, rid, exercises, my_notes):
    """The member edits THEIR copy; each edit is a new version of the copy."""
    me = ("member", uid)
    copy = gateway.private_get(me, uid, "saved_workouts", rid)
    if not copy:
        return "That saved workout was not found."
    exs = [l.strip() for l in (exercises or "").splitlines() if l.strip()]
    if not exs:
        return "Please list at least one exercise."
    copy.update(exercises=exs, my_notes=(my_notes or "").strip(), my_version=copy["my_version"] + 1)
    copy["history"].append(f"{datetime.now():%d %b}: you edited your copy (version {copy['my_version']})")
    gateway.private_put(me, uid, "saved_workouts", rid, copy)
    gateway.log(me, "update_copy", f"{uid}/saved_workouts/{rid}", True, f"my version {copy['my_version']}")
    return f"Saved your version {copy['my_version']}. The original in the community did not change."


def list_copies(uid):
    return sorted(gateway.private_list(("member", uid), uid, "saved_workouts"), key=lambda c: c["saved_at"], reverse=True)


def load_sample_history(uid):
    """Give a NEW member 4 weeks of invented workouts and check-ins that end last week."""
    log = pd.read_csv(LOG_PATH)
    if (log["athlete_id"] == uid).any():
        return "You already have workouts, so no sample data was added."
    prof = get_profile(uid) or {}
    advanced = str(prof.get("experience_level", "")).lower() in ("intermediate", "advanced")
    start = date.today() - timedelta(days=date.today().weekday()) - timedelta(weeks=WEEKS)
    start = pd.Timestamp(start)
    new = program_rows(uid, PROGRAM_A if advanced else PROGRAM_B, MISSED_A if advanced else set(), start)
    pd.concat([log, pd.DataFrame(new)], ignore_index=True).to_csv(LOG_PATH, index=False)
    m = pd.read_csv(METRICS_PATH)
    m = m[m["athlete_id"] != uid]
    pd.concat([m, pd.DataFrame(sample_metrics(uid, start, bool(prof.get("has_watch"))))], ignore_index=True).to_csv(METRICS_PATH, index=False)
    gateway.log(("member", uid), "load_sample_history", f"{uid}/workouts", True, f"{len(new)} invented sets")
    return f"Added 4 weeks of sample workouts ({len(new)} sets, all made up) ending last week."


print("My calendar ready. Plan parsing example:", parse_item("Barbell Bench Press 3x6 @ 85 kg"))


# ==========================================================================
# Cell 15c - AGENT 3: the Coordinator (decides which agent works on what)
# ==========================================================================
# > NEW (professor's feedback). The Coordinator sits in the middle of the team:
# >   1. It reads each request and ASSIGNS the work: which agents, in which order, and why
# >      (an LLM decision, checked by code rules).
# >   2. Every agent REPORTS BACK to the Coordinator when it finishes.
# >   3. The Coordinator then DISPATCHES the next step: it hands the Progress Checker's
# >      ProgressReport to the Plan Coach, sends a finished plan to the member for approval,
# >      or ends the run. Every decision is printed and kept in state["coordinator_log"].
# > Safety stays in code: pain or a medical condition always goes to the safety reply.
AGENTS = {"progress_analyst": "Progress Checker", "planner": "Plan Coach", "coach_answer": "Coach",
          "safety_response": "Safety reply", "acknowledge": "Profile update", "starter_setup": "Starter week",
          "human_approval": "Member approval", "finalize": "Finish", "ask_dates": "Ask for the plan dates"}
ASSIGNABLE = ["coach_answer", "progress_analyst", "planner", "acknowledge"]

COORDINATOR_PROMPT = """You are the Coordinator of FitPlan, a team of AI agents that help a gym member.
Decide which agents must work on this request, and in what order.

Agents you can assign:
- "progress_analyst" (Progress Checker): reviews the member's recent training, rest score and every lift and
  writes a ProgressReport. Needed before any new plan, and alone for questions like "how am I progressing?".
- "planner" (Plan Coach): writes next week's training plan from the ProgressReport. Use it when the member
  wants a training plan or a change to their plan.
- "coach_answer" (Coach): answers questions that are not a training plan: meal plans, food, protein, sleep,
  recovery, technique, motivation, or anything else.
- "acknowledge": nothing to do except confirm a profile update the member gave.

Message: {request}
What the reader found: {understanding}
The member has training history: {has_history}

Return JSON only, no code fence: {{"steps": ["..."], "why": "one short sentence"}}
Rules: use only the names above; the Plan Coach always comes after the Progress Checker; when the message
also asks a question, put "coach_answer" first."""


def fallback_steps(u):
    """Code rules used when the model's answer can't be used (the same rules as Project 1's Route 1)."""
    steps = ["coach_answer"] if u.get("asks_question") else []
    if u.get("wants_plan"):
        steps += ["progress_analyst", "planner"]
    return steps or ["acknowledge"]


def plan_work(state):
    """The Coordinator's assignment: (steps, why, decided_by)."""
    u = state["understanding"]
    if u.get("pain_or_injury"):
        return ["safety_response"], "the member mentioned pain or a medical condition, so the safety rule applies", "safety rule (code)"
    with contextlib.redirect_stdout(io.StringIO()):
        has_history = get_training_history.invoke({"athlete_id": state["athlete_id"]})["has_history"]
    out = parse_json(llm.invoke(COORDINATOR_PROMPT.format(
        request=state["request"], has_history=has_history,
        understanding=json.dumps({k: u.get(k) for k in ["wants_plan", "asks_question", "topic"]}))).content)
    steps = [str(x) for x in (out.get("steps") or []) if str(x) in ASSIGNABLE] if isinstance(out, dict) else []
    why, by = str(out.get("why") or "").strip() if isinstance(out, dict) else "", "Coordinator (LLM)"
    if not steps:
        steps, why, by = fallback_steps(u), "the model's answer could not be used, so the code rules decided", "code rules"
    steps = list(dict.fromkeys(steps))                       # checks in code on the LLM's choice:
    if "acknowledge" in steps and len(steps) > 1:
        steps.remove("acknowledge")                          # real work beats a plain acknowledgement
    if "planner" in steps and "progress_analyst" not in steps:
        steps.insert(steps.index("planner"), "progress_analyst")   # no plan without a ProgressReport
    if "coach_answer" in steps:
        steps = ["coach_answer"] + [x for x in steps if x != "coach_answer"]
    if not has_history and "progress_analyst" in steps:
        steps = [("starter_setup" if x == "progress_analyst" else x) for x in steps if not (x == "progress_analyst" and "planner" not in steps)]
        why += " (no workouts logged yet, so a starter week replaces the review)"
    if "planner" in steps and not state.get("plan_start"):         # a plan, but no usable dates: ask, don't guess
        steps = [x for x in steps if x not in ("progress_analyst", "starter_setup", "planner")] + ["ask_dates"]
        kind = (state.get("plan_dates_note") or {}).get("kind")
        why = ("the member wants a plan but " + ({"past": "the start date has passed", "too_long": "asked for more than a month",
                                                  "reversed": "the end is before the start", "day_only": "gave only a day number",
                                                  "too_far": "the start is too far ahead"}.get(kind, "gave no clear dates")) +
               ", so the Coordinator asks before any agent works")
    return steps or ["acknowledge"], why or "matches the request", by


def team_log(state, event, details):
    """Saves one Coordinator decision in the audit log, so the Team log on My data survives a restart."""
    store.put(("audit", "log"), f"{time.time_ns()}",
              {"time": datetime.now().isoformat(timespec="seconds"), "role": "coordinator",
               "acting_for": state["athlete_id"], "action": event, "target": details, "allowed": True,
               "note": (state.get("request") or "")[:80]})


def coordinator(state: PlanState) -> PlanState:
    log = list(state.get("coordinator_log") or [])
    order, last, upd = state.get("work_order"), state.get("last_step") or "", {}
    if order is None:                                        # a new request: assign the work
        order, why, by = plan_work(state)
        print(f"  [coordinator] assigns: {' -> '.join(AGENTS[x] for x in order)}  ({by}: {why})")
        log.append({"event": "assign", "steps": order, "why": why, "by": by})
        team_log(state, "Assigned", f"{' -> '.join(AGENTS[x] for x in order)} (why: {why})")
    else:                                                    # an agent reported back
        rep_ = state.get("progress_report") or {}
        note = {"progress_analyst": f"Progress Checker reported back with a ProgressReport ({len(rep_.get('findings', []))} findings)",
                "starter_setup": "Starter week prepared (no workouts to review yet)",
                "planner": "Plan Coach reported back: plan ready" + (f", {len(state['plan_issues'])} plan-check issue(s)"
                                                                     if state.get("plan_issues") else ", plan check passed"),
                "coach_answer": "Coach reported back: question answered",
                "revise": "Member asked for changes: only the Plan Coach reworks the plan, with the same ProgressReport"}.get(last, f"{last} finished")
        print(f"  [coordinator] {note}")
        log.append({"event": "report_back", "from": last, "note": note})
        team_log(state, "Report back", note)
        if last == "revise":
            order = ["planner"] + list(order)
    if order and order[0] == "ask_dates":                            # ask the member which dates to plan
        ask = ask_dates_text(state.get("plan_dates_note") or {}, state.get("date_answer") or "", state_today(state))
        prev = state.get("reply") or ""
        upd = {"reply": (prev + "\n\n---\n\n" + ask) if prev else ask, "status": "needs_dates"}
        print(f"  [coordinator] asks the member for the plan dates")
        order = list(order[1:])
    if order:
        nxt, rest = order[0], list(order[1:])
        if nxt == "planner" and last in ("progress_analyst", "starter_setup"):
            n = len((state.get("progress_report") or {}).get("findings", []))
            print(f"  [handoff] coordinator: progress_analyst -> planner : ProgressReport v1 ({n} findings)")
    else:
        rest = []
        if state.get("plan") and last == "planner":
            nxt = "human_approval"
        elif state.get("progress_report", {}).get("findings") and not state.get("plan"):
            rep_ = state["progress_report"]                # progress question only: the report is the answer
            lines = "\n".join(f"- **{f.get('topic')}:** {f.get('finding')} → {f.get('action')}" for f in rep_["findings"])
            upd = {"reply": f"{rep_.get('summary', '')}\n\n{lines}", "status": "reviewed"}
            nxt = "finalize"
        else:
            nxt = "finalize"
    print(f"  [coordinator] next: {AGENTS.get(nxt, nxt)}")
    log.append({"event": "dispatch", "to": nxt})
    return {**upd, "work_order": rest, "next_step": nxt, "coordinator_log": log}


def route_from_coordinator(state: PlanState) -> Literal["safety_response", "coach_answer", "acknowledge", "starter_setup",
                                                        "progress_analyst", "planner", "human_approval", "finalize"]:
    """The Coordinator's dispatch decides where the graph goes next."""
    return state["next_step"]


print("Coordinator ready. Example (no model call): fallback for a plan + meal question ->",
      fallback_steps({"wants_plan": True, "asks_question": True}))


# ==========================================================================
# Cell 16 - Build the graph with the SQLite checkpointer
# ==========================================================================
# > 17 nodes. The Coordinator (Agent 3) assigns work and every agent reports back to it; conditional
# > routes: Coordinator dispatch, planner loop, member decision, share needed?. Conversations are checkpointed in fitplan_checkpoints.db.
def build_app(checkpoint_path=CHECKPOINT_DB, the_store=None):
    b = StateGraph(PlanState)
    for name, fn in [("load_memory", load_memory), ("understand_request", understand_request),
                     ("update_memory", update_memory), ("coordinator", coordinator), ("safety_response", safety_response),
                     ("acknowledge", acknowledge), ("coach_answer", coach_answer), ("starter_setup", starter_setup),
                     ("progress_analyst", progress_analyst), ("planner", planner), ("tools", ToolNode(plan_tools)),
                     ("human_approval", human_approval), ("revise", revise), ("save_plan", save_plan),
                     ("not_saved", not_saved), ("approve_share", approve_share), ("finalize", finalize)]:
        b.add_node(name, fn)
    b.add_edge(START, "load_memory")
    b.add_edge("load_memory", "understand_request")
    b.add_edge("understand_request", "update_memory")
    b.add_edge("update_memory", "coordinator")                # every request goes to the Coordinator first
    b.add_conditional_edges("coordinator", route_from_coordinator,
                            ["safety_response", "coach_answer", "acknowledge", "starter_setup", "progress_analyst",
                             "planner", "human_approval", "finalize"])
    for agent in ["progress_analyst", "starter_setup", "coach_answer", "revise"]:
        b.add_edge(agent, "coordinator")                       # agents report back to the Coordinator
    b.add_conditional_edges("planner", route_after_planner, ["tools", "planner", "coordinator"])
    b.add_edge("tools", "planner")
    b.add_conditional_edges("human_approval", route_after_approval, ["save_plan", "revise", "not_saved"])
    b.add_conditional_edges("save_plan", route_after_plan, ["approve_share", "finalize"])
    b.add_conditional_edges("not_saved", route_after_plan, ["approve_share", "finalize"])
    b.add_edge("approve_share", "finalize")
    for n in ["safety_response", "acknowledge"]:
        b.add_edge(n, "finalize")
    b.add_edge("finalize", END)
    saver = SqliteSaver(sqlite3.connect(checkpoint_path, check_same_thread=False))
    return b.compile(checkpointer=saver, store=the_store or store)


app = build_app()
print("Graph compiled:", len(app.get_graph().nodes) - 2, "nodes; checkpoints in", CHECKPOINT_DB)


# ==========================================================================
# Cell 17 - Test members and test library records (created for the tests, removed after)
# ==========================================================================
# > There are no demo accounts. The tests create two TEST members with invented training
# > data and four library records made through the SAME gateway rules the app uses:
# > proposed -> approved -> corrected (v2), one flagged out of date, one waiting for approval.
# > remove_test_members() deletes all of it again (Cell 22), so only real members remain.
TEST_LIB = ["test-lib-001", "test-lib-002", "test-lib-003", "test-lib-004"]


def seed_test_library():
    if gateway._get("test-lib-001"):
        return "test records already there"
    A, B = "test-member-A", "test-member-B"
    with contextlib.redirect_stdout(io.StringIO()):
        r1 = gateway.library_propose(("member", B), B, {"record_id": "test-lib-001", "title": "3-day full-body starter (test)",
             "minutes": 40, "equipment": "machine", "level": "beginner",
             "exercises": ["goblet squat x 3x10", "dumbbell bench press x 3x10", "lat pulldown x 3x10", "plank x 3x30s"],
             "why": "member B's own beginner routine"})
        gateway.library_decide(("member", B), r1, True)
        r2 = gateway.library_propose(("progress_analyst", A), A, {"record_id": "test-lib-002", "title": "Dumbbell upper circuit (test)",
             "minutes": 45, "equipment": "dumbbell", "level": "intermediate",
             "exercises": ["dumbbell bench press x 4x10", "one-arm dumbbell row x 4x10",
                           "seated dumbbell shoulder press x 4x15", "hammer curl x 4x12"],
             "why": "member A finished it every week while travelling"})
        gateway.library_decide(("member", A), r2, True)
        gateway.library_update(("member", A), r2, {"exercises": ["dumbbell bench press x 4x10", "one-arm dumbbell row x 4x10",
                               "seated dumbbell shoulder press x 4x10", "hammer curl x 4x12"]},
                               "shoulder press 15 -> 10 reps, rest 60 s between rounds")
        r3 = gateway.library_propose(("member", A), A, {"record_id": "test-lib-003", "title": "Leg day with smith machine squat (test)",
             "minutes": 50, "equipment": "machine", "level": "intermediate",
             "exercises": ["smith machine squat x 4x8", "leg press x 3x12", "seated leg curl x 3x12"],
             "why": "member A's older leg day"})
        gateway.library_decide(("member", A), r3, True)
        gateway.review_library()            # smith machine squat is not in the exercise library -> out of date
        gateway.library_propose(("progress_analyst", A), A, {"record_id": "test-lib-004", "title": "Hotel-room bodyweight session (test)",
             "minutes": 30, "equipment": "bodyweight", "level": "beginner",
             "exercises": ["push-up x 3x12", "split squat x 3x10", "glute bridge x 3x15", "plank x 3x40s"],
             "why": "used twice while travelling, finished both times"})
    return "4 test records (1 corrected to v2, 1 out of date, 1 waiting for approval)"


def remove_test_members():
    """Delete every trace of the test members: accounts, memory, library records, log rows, conversations."""
    ids = TEST_IDS + ["test-member-C"]
    with db() as conn:
        for t in ["password_resets", "email_codes", "google_links", "google_events", "oauth_states", "cal_conn",
                  "cal_email_events", "profiles", "users"]:
            conn.execute(f"DELETE FROM {t} WHERE user_id LIKE 'test-member-%'")
        conn.execute("DELETE FROM emails WHERE to_email LIKE '%@fitplan.test'")
    for uid in ids:
        for kind in ["profile", "plans", "saved_workouts"]:
            for item in store.search(("athletes", uid, kind), limit=1000):
                store.delete(("athletes", uid, kind), item.key)
        store.delete(("calendar", uid), "next_week")
    for item in store.search(("shared", "library"), limit=1000):
        if is_test_member(item.value.get("author")):
            store.delete(("shared", "library"), item.key)
    for item in store.search(("audit", "log"), limit=100000):
        if is_test_member(item.value.get("acting_for")) or str(item.value.get("target", "")).startswith("test-lib"):
            store.delete(("audit", "log"), item.key)
    with sqlite3.connect(CHECKPOINT_DB) as c:
        try:
            tids = [r[0] for r in c.execute("SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE 'test-%'")]
        except sqlite3.OperationalError:
            tids = []
    for t in tids:
        app.checkpointer.delete_thread(t)
    for path in [LOG_PATH, METRICS_PATH]:
        df = pd.read_csv(path)
        df[~df["athlete_id"].astype(str).str.startswith("test-member-")].to_csv(path, index=False)
    return f"removed test members, their records and {len(tids)} test conversations"


# ==========================================================================
# Cell 17b - Restart check helpers
# ==========================================================================
# > memory_counts() reads the files from THIS process; fresh_process_counts() starts a
# > brand-new Python process that opens only the saved files. Used by test P2-T8 and the app.
import sys
import subprocess

RESTART_SCRIPT = r"""
import json, os, sqlite3, sys
from langgraph.store.sqlite import SqliteStore
from langgraph.checkpoint.sqlite import SqliteSaver
mem, ck, tid, me = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
st = SqliteStore(sqlite3.connect(mem, isolation_level=None))
out = {"pid": os.getpid()}
spaces = [ns for ns in st.list_namespaces(prefix=("athletes",), limit=10000) if ns[-1] == "profile"]
out["members"] = len(spaces)
out["private_items"] = sum(len(st.search(ns, limit=1000)) for ns in spaces)
out["me"] = len(st.search(("athletes", me, "profile"), limit=1000))
lib = [i.value for i in st.search(("shared", "library"), limit=1000)]
out["library"] = len(lib)
out["versions"] = sorted(f"{r['record_id']} v{r['version']} {r['status']}" for r in lib)
out["paused"] = None
if tid:
    t = SqliteSaver(sqlite3.connect(ck)).get_tuple({"configurable": {"thread_id": tid}})
    out["paused"] = bool(t and any(w[1] == "__interrupt__" for w in (t.pending_writes or [])))
print(json.dumps(out))
"""
RESTART_KEYS = ["me", "members", "private_items", "library", "versions", "paused"]


def memory_counts(tid, uid):
    """What THIS process sees in the saved files."""
    out = {"pid": os.getpid()}
    spaces = [ns for ns in store.list_namespaces(prefix=("athletes",), limit=10000) if ns[-1] == "profile"]
    out["members"] = len(spaces)
    out["private_items"] = sum(len(store.search(ns, limit=1000)) for ns in spaces)
    out["me"] = len(store.search(("athletes", uid, "profile"), limit=1000))
    lib = [i.value for i in store.search(("shared", "library"), limit=1000)]
    out["library"] = len(lib)
    out["versions"] = sorted(f"{r['record_id']} v{r['version']} {r['status']}" for r in lib)
    out["paused"] = bool(app.get_state({"configurable": {"thread_id": tid}}).next) if tid else None
    return out


def fresh_process_counts(tid, uid):
    """Start a NEW Python process that opens only the saved files and reports what it finds."""
    r = subprocess.run([sys.executable, "-c", RESTART_SCRIPT, MEMORY_DB, CHECKPOINT_DB, tid or "", uid or ""],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-400:])
    return json.loads(r.stdout.strip().splitlines()[-1])


# ==========================================================================
# Cell 30 - Interface: look and feel (Ocean Blue)
# ==========================================================================
# > A light, friendly theme. Plain words on screen; technical names only behind
# > "Behind the scenes" switches for the instructor.
import gradio as gr

THEME = gr.themes.Base(primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate,
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
    body_background_fill="#F7F9FC", body_background_fill_dark="#F7F9FC",
    body_text_color="#0F172A", body_text_color_dark="#0F172A",
    body_text_color_subdued="#5B6B82", body_text_color_subdued_dark="#5B6B82",
    background_fill_primary="#FFFFFF", background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#F7F9FC", background_fill_secondary_dark="#F7F9FC",
    block_background_fill="#FFFFFF", block_background_fill_dark="#FFFFFF",
    block_border_color="#E2E8F0", block_border_color_dark="#E2E8F0",
    border_color_primary="#CBD5E1", border_color_primary_dark="#CBD5E1",
    block_label_text_color="#0F172A", block_label_text_color_dark="#0F172A",
    block_title_text_color="#0F172A", block_title_text_color_dark="#0F172A",
    input_background_fill="#FFFFFF", input_background_fill_dark="#FFFFFF",
    input_border_color="#CBD5E1", input_border_color_dark="#CBD5E1",
    button_primary_background_fill="#2563EB", button_primary_background_fill_dark="#2563EB",
    button_primary_background_fill_hover="#1D4ED8", button_primary_background_fill_hover_dark="#1D4ED8",
    button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_dark="#FFFFFF",
    button_secondary_text_color="#0F172A", button_secondary_text_color_dark="#0F172A",
    button_secondary_border_color="#CBD5E1", button_secondary_border_color_dark="#CBD5E1",
    checkbox_background_color_selected="#2563EB", checkbox_background_color_selected_dark="#2563EB",
    slider_color="#2563EB", slider_color_dark="#2563EB",
    color_accent="#2563EB", color_accent_soft="#EFF6FF", color_accent_soft_dark="#EFF6FF",
)

CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important}
footer {display: none !important}
.topbar {display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
         background:#FFFFFF; border:1px solid #E2E8F0; border-radius:14px; padding:12px 18px}
.logo {display:flex; align-items:center; gap:10px; font-size:20px; font-weight:800; color:#0F172A}
.logo .mark {width:36px; height:36px; border-radius:10px; background:#2563EB; color:#fff;
             display:flex; align-items:center; justify-content:center}
.signed {font-size:14px; color:#5B6B82} .signed b {color:#0F172A}
/* sign-in page */
.brand {background:#2563EB !important; border-radius:18px !important; padding:40px 44px !important; color:#fff}
.brand * {color:#fff}
.brand h1 {font-size:34px; line-height:1.15; margin:18px 0 12px; font-weight:800}
.brand p {color:#DCE7FE !important; font-size:16px; line-height:1.55}
.brand ul {list-style:none; padding-left:0} .brand li {margin:8px 0; font-size:15.5px}
.team {background:#1D4ED8; border-radius:14px; padding:16px 18px; margin-top:26px}
.team .t {font-size:12.5px; font-weight:700; letter-spacing:.08em; color:#DCE7FE !important}
.agent {display:flex; align-items:center; gap:12px; margin-top:12px}
.agent .av {width:38px; height:38px; border-radius:50%; background:#fff; display:flex; align-items:center; justify-content:center}
.agent .nm {font-weight:700} .agent .sb {font-size:13.5px; color:#DCE7FE !important}
.agent .ok {margin-left:auto; font-size:13px; font-weight:600}
.agent .ok i {display:inline-block; width:8px; height:8px; border-radius:50%; background:#86EFAC; margin-right:6px}
.formcol {padding:12px 28px !important}
.h2 {font-size:30px; font-weight:800; color:#0F172A; margin:6px 0 2px}
.sub {color:#5B6B82; font-size:15px; margin-bottom:6px}
.hintbox {background:#ECFDF5; border:1px solid #A7E3CF; color:#0F5132; border-radius:10px; padding:11px 14px; font-size:14px}
.okbox {background:#EFF6FF; border:1px solid #BFD3FB; color:#1E3A8A; border-radius:10px; padding:11px 14px; font-size:14px}
.errbox {background:#FEF2F2; border:1px solid #F8C9C9; color:#991B1B; border-radius:10px; padding:11px 14px; font-size:14px}
.warnbox {background:#FFFBEB; border:1px solid #F5D48A; color:#7A4B00; border-radius:12px; padding:13px 16px; font-size:14px; line-height:1.5}
.tip {text-align:center; font-size:13px; color:#5B6B82}
.pw {position:relative}
.pw .eye {position:absolute !important; right:10px; top:38px; z-index:5; min-width:0 !important; width:auto !important;
          height:34px !important; padding:0 10px !important; font-size:13px !important; font-weight:600 !important;
          color:#2563EB !important; background:#FFFFFF !important; border:0 !important; box-shadow:none !important}
.pw input {padding-right:80px !important}
.rules {display:flex; flex-wrap:wrap; gap:6px 16px; font-size:13px; margin-top:-4px}
.rules span.ok {color:#15803D} .rules span.no {color:#5B6B82}
.linkbtn, button.linkbtn {align-self:flex-end; width:auto !important; min-width:0 !important; background:none !important;
          border:0 !important; box-shadow:none !important; color:#2563EB !important; font-weight:600 !important; padding:2px 4px !important}
.big button, button.big {height:48px !important; font-size:15px !important; font-weight:700 !important}
/* profile wizard */
.steps {display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:10px; margin:8px 0 4px}
.steps div {display:flex; flex-direction:column; gap:8px; font-size:13px; font-weight:600; color:#5B6B82}
.steps div span {height:6px; border-radius:999px; background:#E2E8F0}
.steps div.on span {background:#2563EB} .steps div.cur {color:#0F172A}
.card {background:#FFFFFF !important; border:1px solid #E2E8F0 !important; border-radius:16px !important; padding:22px !important}
.choice label {border:1px solid #CBD5E1 !important; border-radius:10px !important; padding:10px 14px !important;
               background:#FFFFFF !important; min-height:44px; box-sizing:border-box}
.choice label.selected {border:2px solid #2563EB !important; background:#EFF6FF !important}
.summary {display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:6px 20px; font-size:14px}
.summary span {color:#5B6B82}
.done {display:flex; flex-direction:column; gap:12px}
.done .tick {width:56px; height:56px; border-radius:50%; background:#DCFCE7; color:#16A34A; display:flex;
             align-items:center; justify-content:center; font-size:28px; font-weight:800}
"""

LOGO = ("<div class='logo'><div class='mark'><svg width='22' height='22' viewBox='0 0 24 24' fill='none' "
        "stroke='currentColor' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
        "<path d='M6.5 6.5v11M17.5 6.5v11M3 9.5v5M21 9.5v5M6.5 12h11'/></svg></div>FitPlan</div>")


def esc(t):
    return html.escape(str(t))


def topbar(uid=None):
    who = ""
    if uid:
        prof, acct = get_profile(uid) or {}, get_user(uid) or {}
        who = f"<div class='signed'>Signed in as <b>{esc(prof.get('display_name') or acct.get('name') or uid)}</b></div>"
    return f"<div class='topbar'>{LOGO}{who}</div>"


BRAND = """
<div>
  <h1>Your personal training team, powered by AI.</h1>
  <p>Tell FitPlan what you want to achieve. It looks at your workouts and how rested you are,
  then plans your week with you.</p>
  <ul>
    <li>&#10003;&nbsp; Plans built from what you actually lifted</li>
    <li>&#10003;&nbsp; Lighter days when you need more rest</li>
    <li>&#10003;&nbsp; Nothing is saved until you say yes</li>
  </ul>
  <div class='team'><div class='t'>YOUR AI TEAM</div>
    <div class='agent'><div class='av' style='color:#0D9488'>&#8599;</div><div><div class='nm'>Progress Checker</div>
      <div class='sb'>Reviews your last week</div></div><div class='ok'><i></i>Ready</div></div>
    <div class='agent'><div class='av' style='color:#2563EB'>&#9638;</div><div><div class='nm'>Plan Coach</div>
      <div class='sb'>Builds your next 7 days</div></div><div class='ok'><i></i>Ready</div></div>
  </div>
</div>"""

# Eye button: switches a password box between hidden and visible in the browser
# (no server call, so the password never leaves the page for this).
EYE_JS = """(...args) => {
  const ids = %s;
  let show = false;
  ids.forEach((id) => { const i = document.querySelector('#' + id + ' input');
    if (i) { show = i.type === 'password'; i.type = show ? 'text' : 'password'; } });
  document.querySelectorAll(%s).forEach((b) => { b.innerText = show ? 'Hide' : 'Show';
    b.setAttribute('aria-label', show ? 'Hide password' : 'Show password'); });
  return [];
}"""


def eye_js(input_ids, button_selector):
    return EYE_JS % (json.dumps(input_ids), json.dumps(button_selector))


def rules_html(pw, pw2):
    r = password_problems(pw, pw2)
    item = lambda ok, text: f"<span class='{'ok' if ok else 'no'}'>{'&#10003;' if ok else '&#8226;'} {text}</span>"
    return ("<div class='rules'>" + item(r["length"], "At least 8 characters") +
            item(r["mix"], "A letter and a number") + item(r["match"], "Both passwords match") + "</div>")


def box(kind, text):
    return f"<div class='{kind}' role='{'alert' if kind == 'errbox' else 'status'}'>{text}</div>" if text else ""


def steps_html(n):
    labels = ["1. About you", "2. Your training", "3. Privacy"]
    return "<div class='steps' aria-label='Progress'>" + "".join(
        f"<div class='{'on ' if i + 1 <= n else ''}{'cur' if i + 1 == n else ''}'><span></span>{l}</div>"
        for i, l in enumerate(labels)) + "</div>"


GOALS = [("Build muscle  ·  grow size and shape", "Build muscle"),
         ("Get stronger  ·  lift heavier weights", "Get stronger"),
         ("Lose fat  ·  keep strength while leaning out", "Lose fat"),
         ("General fitness  ·  feel fit and healthy", "General fitness"),
         ("Improve endurance  ·  last longer, recover faster", "Improve endurance")]
LEVELS = [("Beginner  ·  new, or under 6 months", "Beginner"),
          ("Intermediate  ·  6 months to 2 years", "Intermediate"),
          ("Advanced  ·  more than 2 years", "Advanced")]
EQUIPMENT = [("Full gym  ·  barbells, machines, cables", "Full gym"),
             ("Home, dumbbells  ·  dumbbells and a bench", "Home, dumbbells"),
             ("No equipment  ·  bodyweight only", "No equipment")]
SPLITS = ["Let the coach decide", "Full body", "Upper and lower", "Push, pull, legs"]
print("Interface theme ready.")


# ==========================================================================
# Cell 31 - Interface: dashboard pieces (your AI team at work)
# ==========================================================================
# > The dashboard streams the graph step by step (app.stream), so the member SEES the
# > Progress Checker work, the report being handed over, and the Plan Coach work.
DASH_CSS = """
.greet {display:flex; flex-wrap:wrap; gap:14px; align-items:stretch}
.greet .hello {flex:2 1 380px} .greet .hello h1 {margin:0; font-size:28px; font-weight:800}
.greet .hello p {margin:6px 0 0; color:#5B6B82}
.tile {flex:1 1 220px; background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:14px 16px;
       display:flex; align-items:center; gap:14px}
.ring {width:60px; height:60px; border-radius:50%; display:flex; align-items:center; justify-content:center;
       font-weight:800; font-size:18px; flex-shrink:0; border:6px solid #E2E8F0}
.tile .k {font-weight:700} .tile .s {color:#5B6B82; font-size:13.5px}
.team2 {display:flex; flex-wrap:wrap; gap:12px; align-items:stretch}
.acard {flex:1 1 320px; background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:18px; display:flex; flex-direction:column; gap:10px}
.acard.work {border:2px solid #2563EB}
.acard .head {display:flex; align-items:center; gap:12px}
.acard .ic {width:46px; height:46px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:800; flex-shrink:0}
.acard .nm {font-weight:800; font-size:17px} .acard .rl {font-size:13.5px; color:#5B6B82}
.acard .st {margin-left:auto; font-size:13px; font-weight:700; border-radius:999px; padding:5px 10px}
.acard .now {background:#F7F9FC; border-radius:10px; padding:11px 13px; font-size:14px; color:#334155}
.st.ready {background:#F1F5F9; color:#475569} .st.working {background:#DBEAFE; color:#1E40AF}
.st.done {background:#DCFCE7; color:#166534} .st.waiting {background:#FEF3C7; color:#92400E}
@keyframes fp-pulse {0%{box-shadow:0 0 0 0 rgba(37,99,235,.45)} 70%{box-shadow:0 0 0 12px rgba(37,99,235,0)} 100%{box-shadow:0 0 0 0 rgba(37,99,235,0)}}
@keyframes fp-blink {0%,80%,100%{opacity:.25} 40%{opacity:1}}
.acard.work .ic {animation:fp-pulse 1.4s infinite}
.dots i {display:inline-block; width:6px; height:6px; border-radius:50%; background:#2563EB; margin-left:3px; animation:fp-blink 1.2s infinite}
.dots i:nth-child(2){animation-delay:.2s} .dots i:nth-child(3){animation-delay:.4s}
.hand {flex:0 1 140px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:6px; font-size:13px; font-weight:700; text-align:center}
.team2.three .acard {flex:1 1 230px; min-width:0} .team2.three .hand {flex:0 0 64px; font-size:12px}
.acard.skip {opacity:.5} .st.skip {background:#F1F5F9; color:#475569}
.jobtag {font-size:12.5px; font-weight:700; color:#1E3A8A} .jobtag.off {color:#8A97AB}
.cobar {display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:#EEF2FF; border:1px solid #C7D2FE;
        border-left:6px solid #1E3A8A; border-radius:14px; padding:14px 18px; margin-bottom:12px}
.cobar .coic {width:40px; height:40px; border-radius:50%; background:#1E3A8A; color:#fff; display:flex; align-items:center;
              justify-content:center; flex-shrink:0}
.cobar.work .coic {animation:fp-pulse 1.4s infinite}
.cobar .cotx {flex:1 1 420px; min-width:0; font-size:15px} .cobar .cotx span {color:#334155}
.cobar .cowhy {font-size:13.5px; color:#475569; font-style:italic; margin-top:2px}
.cobar .dots i {background:#1E3A8A}
.cost {font-size:13px; font-weight:700; border-radius:999px; padding:5px 10px; background:#fff; color:#475569}
.cost.working {background:#1E3A8A; color:#fff} .cost.done {background:#DCFCE7; color:#166534}
.panel {background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:18px 20px}
.panel h3 {margin:0 0 10px; font-size:18px}
.feed {list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:11px}
.feed li {display:flex; gap:11px; align-items:flex-start}
.feed .m {width:24px; height:24px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:12px; font-weight:800; flex-shrink:0}
.feed .t {font-size:14px; font-weight:600} .feed .w {font-size:12.5px; color:#5B6B82}
.feed .x {font-family:ui-monospace,monospace; font-size:12px; color:#1E3A8A; margin-top:2px}
.rep li {margin:8px 0; font-size:14px; line-height:1.45}
.rep .tag {font-size:12.5px; font-weight:700; color:#0F766E; background:#F0FDFA; border-radius:999px; padding:4px 10px}
.days {display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:10px}
.dcard {border:1px solid #E2E8F0; border-radius:12px; padding:12px 14px; background:#fff}
.dcard.rest {background:#F7F9FC; border-color:#EEF2F6}
.dcard .d {display:flex; justify-content:space-between; font-weight:700}
.dcard .d span {font-size:12.5px; color:#1D4ED8} .dcard .ss {font-weight:600; margin-top:4px}
.dcard .ex {font-size:13.5px; color:#5B6B82; line-height:1.55; margin-top:4px}
.why {background:#F0FDFA; border:1px solid #99E2D6; border-radius:12px; padding:12px 14px; font-size:14px; color:#134E4A; margin-top:10px}
.pstatus {font-size:13px; font-weight:700; border-radius:999px; padding:6px 12px}
.pstatus.wait {background:#FEF3C7; color:#92400E} .pstatus.saved {background:#DCFCE7; color:#166534} .pstatus.no {background:#FEE2E2; color:#991B1B}
.sharebox {background:#FFFBEB; border:2px solid #F5D48A; border-radius:16px; padding:18px 20px}
.sharebox .cols {display:flex; flex-wrap:wrap; gap:12px; margin-top:10px}
.sharebox .cols div {flex:1 1 260px; background:#fff; border-radius:12px; padding:12px 14px; font-size:14px; line-height:1.55}
.nav button {font-weight:600 !important}
.nav button.on {color:#2563EB !important; border-color:#2563EB !important; background:#EFF6FF !important}
"""

AGENT_TEXT = {
    "idle": ("Waiting for your request", "Waiting for your request"),
}


def greet_html(uid):
    prof = get_profile(uid) or {}
    r = get_recovery_status.invoke({"athlete_id": uid})
    h = get_training_history.invoke({"athlete_id": uid})
    hour = now_for(uid).hour                         # the member's own clock, not the server's
    hello = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    if r.get("has_data"):
        col = {"green": "#16A34A", "yellow": "#D97706", "red": "#DC2626"}[r["zone"]]
        words = {"green": "Well rested. Train as planned.", "yellow": "A bit tired. Take it easier on day one.",
                 "red": "Tired today. Start with recovery."}[r["zone"]]
        ring = f"<div class='ring' style='border-color:{col}'>{r['readiness']}</div>"
    else:
        ring, words = "<div class='ring'>--</div>", "No check-in yet."
    last = f"{h['sessions_completed']} of {h['sessions_planned']}" if h.get("has_history") else "—"
    saved = "Yes" if store.get(("calendar", uid), "next_week") else "Not yet"
    return (f"<div class='greet'><div class='hello'><h1>{hello}, {esc(prof.get('display_name', ''))}</h1>"
            "<p>Your AI team is ready. Just ask, e.g. <i>plan from tomorrow for one week</i>, and watch them work it out together.</p></div>"
            f"<div class='tile'>{ring}<div><div class='k'>Rest score today</div><div class='s'>{words}</div></div></div>"
            f"<div class='tile'><div><div class='s'>Last week</div><div class='k' style='font-size:20px'>{last}</div>"
            f"<div class='s'>Plan saved this week: <b>{saved}</b></div></div></div></div>")


def team_html(checker="ready", coach="ready", checker_now="Waiting for your request",
              coach_now="Waiting for your request", handed=False, co=None, order=None, qa=None):
    """The AI team: the Coordinator bar on top, then the agent cards it assigned (Option 1 design)."""
    lab = {"ready": "Ready", "working": "Working", "done": "Done", "waiting": "Waiting", "skip": "Not needed"}
    dots = "<span class='dots'><i></i><i></i><i></i></span>"
    jobs = [x for x in (order or []) if x in ("coach_answer", "progress_analyst", "starter_setup", "planner")]

    def tag(keys):
        if order is None:
            return "", False
        n = next((jobs.index(k) for k in keys if k in jobs), -1)
        if n < 0:
            return "<div class='jobtag off'>Not needed for this request</div>", True
        return f"<div class='jobtag'>Job {n + 1} of {len(jobs)} &middot; assigned by Coordinator</div>", False

    def card(state, name, role, now, icon, bg, fg, keys):
        t, skip = tag(keys)
        if skip and state in ("ready", "waiting"):
            state, now = "skip", "Not needed this time"
        return (f"<div class='acard {'work' if state == 'working' else ''} {'skip' if state == 'skip' else ''}'><div class='head'>"
                f"<div class='ic' style='background:{bg};color:{fg}'>{icon}</div>"
                f"<div><div class='nm'>{name}</div><div class='rl'>{role}</div></div>"
                f"<span class='st {state}'>{lab[state]}</span></div>"
                f"<div class='now' role='status'>{esc(now)}{dots if state == 'working' else ''}</div>{t}</div>")

    def arrow(on, words=""):
        c = "#2563EB" if on else "#CBD5E1"
        return (f"<div class='hand' style='color:{c}'><svg width='44' height='24' viewBox='0 0 44 24' fill='none' "
                f"stroke='{c}' stroke-width='2.4' stroke-linecap='round' aria-hidden='true'><path d='M2 12h38M30 3l10 9-10 9'/></svg>"
                f"{words}</div>")
    co_state, co_now, co_why = co or ("ready", "Waiting for your message", "")
    co_lab = {"ready": "Ready", "working": "Deciding", "watching": "Watching", "done": "Done"}[co_state]
    bar = (f"<div class='cobar {'work' if co_state == 'working' else ''}'><div class='coic'>"
           "<svg width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.2' "
           "stroke-linecap='round' aria-hidden='true'><circle cx='12' cy='5' r='2.5'/><circle cx='5' cy='19' r='2.5'/>"
           "<circle cx='19' cy='19' r='2.5'/><path d='M12 7.5v4M12 11.5l-5.5 5M12 11.5l5.5 5'/></svg></div>"
           f"<div class='cotx'><div><b>Coordinator</b> <span>&middot; {esc(co_now)}</span>{dots if co_state == 'working' else ''}</div>"
           + (f"<div class='cowhy'>Why: {esc(co_why)}</div>" if co_why else "") +
           f"</div><span class='cost {co_state}'>{co_lab}</span></div>")
    cards = ""
    if qa:
        cards += card(qa[0], "Coach", "Answers food and training questions", qa[1], "?", "#FFF7ED", "#C2410C", ["coach_answer"])
        cards += arrow(qa[0] == "done")
    cards += card(checker, "Progress Checker", "Looks at how your training went", checker_now, "&#8599;", "#F0FDFA", "#0D9488",
                  ["progress_analyst", "starter_setup"])
    cards += arrow(handed, "Report handed over" if handed else "Hand-off")
    cards += card(coach, "Plan Coach", "Turns the report into your week", coach_now, "&#9638;", "#EFF6FF", "#2563EB", ["planner"])
    return f"{bar}<div class='team2 {'three' if qa else ''}'>{cards}</div>"


def feed_html(feed, tech):
    if not feed:
        return "<div class='panel'><h3>What your AI team did</h3><div class='s' style='color:#5B6B82'>Nothing yet. Ask for a plan and each step appears here.</div></div>"
    items = ""
    for f in feed:
        style = {"done": "background:#DCFCE7;color:#166534", "now": "background:#DBEAFE;color:#1E40AF",
                 "wait": "background:#FEF3C7;color:#92400E", "stop": "background:#FEE2E2;color:#991B1B"}[f["kind"]]
        mark = {"done": "&#10003;", "now": "&#8230;", "wait": "!", "stop": "&#10005;"}[f["kind"]]
        x = f"<div class='x'>{esc(f['tech'])}</div>" if tech and f.get("tech") else ""
        items += (f"<li><span class='m' style='{style}'>{mark}</span><div><div class='t'>{esc(f['text'])}</div>"
                  f"<div class='w'>{esc(f['who'])}</div>{x}</div></li>")
    return f"<div class='panel'><h3>What your AI team did</h3><ol class='feed'>{items}</ol></div>"


def report_html(rep):
    if not rep:
        return ("<div class='panel rep'><h3>Weekly progress report</h3><div style='color:#5B6B82;font-size:14px'>"
                "The Progress Checker writes this report, then hands it to the Plan Coach.</div></div>")
    items = "".join(f"<li><b>{esc(f.get('topic', ''))}:</b> {esc(f.get('finding', ''))} &rarr; <i>{esc(f.get('action', ''))}</i> "
                    f"<span style='color:#5B6B82;font-size:12px'>({esc(f.get('id', ''))})</span></li>"
                    for f in rep.get("findings", []))
    return (f"<div class='panel rep'><div style='display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap'>"
            f"<h3>Weekly progress report</h3><span class='tag'>From Progress Checker &rarr; Plan Coach</span></div>"
            f"<div style='font-size:14px;color:#334155'>{esc(rep.get('summary', ''))}</div><ul style='padding-left:18px'>{items}</ul></div>")


def plan_html(plan_md, status, feedback="", dates=""):
    if not plan_md:
        return ""
    rows = plan_rows(plan_md)
    why = next((l.split(":", 1)[-1].strip() for l in plan_md.splitlines() if l.lower().strip("* ").startswith("why this plan")), "")
    ready = next((l.strip("*# ") for l in plan_md.splitlines() if l.lower().strip("*# ").startswith("readiness")), "")
    cards = ""
    for day, sess, ex, rep in rows:
        rest = bool(re.search(r"\brest\b", sess.lower())) or ex.strip() in ("", "-")
        items = "<br>".join(esc(p.strip()) for p in re.split(r"\s*;\s*", ex) if p.strip() and p.strip() != "-")
        cards += (f"<div class='dcard {'rest' if rest else ''}'><div class='d'>{esc(day)}<span>{'' if rest else esc(rep)}</span></div>"
                  f"<div class='ss'>{esc(sess)}</div><div class='ex'>{items or 'Recover, walk, stretch'}</div></div>")
    if not rows:
        cards = f"<div style='white-space:pre-wrap'>{esc(plan_md)}</div>"
    st = {"pending": ("wait", "Waiting for your OK"), "saved": ("saved", "Saved to your calendar"),
          "not_saved": ("no", "Not saved")}.get(status, ("wait", "Waiting for your OK"))
    fb = (f"<div class='okbox' style='margin-bottom:10px'>Updated with your request: &ldquo;{esc(feedback)}&rdquo;</div>"
          if feedback else "")
    return (f"<div class='panel' style='border:2px solid {'#16A34A' if status == 'saved' else '#F5D48A'}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px'>"
            f"<h3 style='margin:0'>Your plan{': ' + esc(dates) if dates else ''}</h3><span class='pstatus {st[0]}'>{st[1]}</span></div>"
            f"<div style='color:#B45309;font-size:13.5px;margin-bottom:10px'>{esc(ready)}</div>{fb}<div class='days'>{cards}</div>"
            + (f"<div class='why'><b>Why this plan:</b> {esc(why)}</div>" if why else "") + "</div>")


def share_html(rec):
    if not rec:
        return ""
    ex = ", ".join(e.replace(" x ", " ") for e in rec["exercises"])
    return ("<div class='sharebox'><div style='font-weight:800;font-size:18px'>Share your &ldquo;" + esc(rec["title"]) +
            "&rdquo; with the community?</div><div style='color:#7A4B00;font-size:14px;margin-top:4px'>Suggested by your "
            "Progress Checker: " + esc(rec.get("why") or "you completed it every week.") + "</div><div class='cols'>"
            f"<div style='border:1px solid #A7E3CF'><b style='color:#166534'>Others will see</b><br>{esc(rec['title'])}, "
            f"about {rec['minutes']} minutes: {esc(ex)}. Shared by you.</div>"
            "<div style='border:1px solid #F3B4B4'><b style='color:#991B1B'>Stays private</b><br>Your goal, body details, "
            "rest scores and the weights you lifted.</div></div></div>")


# Friendly words for each step of the graph (the "Behind the scenes" switch shows the technical name)
STEP_WORDS = {
    "load_memory": ("Loaded what your coach remembers about you", "FitPlan"),
    "understand_request": ("Understood your request", "FitPlan"),
    "update_memory": ("Updated your profile where needed", "FitPlan"),
    "progress_analyst": ("Read your workouts, rest score and every lift, then wrote your progress report", "Progress Checker"),
    "planner": ("Planned your week from the report", "Plan Coach"),
    "tools": ("Looked up your targets and the community library", "Plan Coach"),
    "safety_response": ("Paused planning because you mentioned pain", "Safety"),
    "acknowledge": ("Saved your update. No plan needed", "FitPlan"),
    "coach_answer": ("Answered your question", "Coach"),
    "starter_setup": ("No workouts yet, so a gentle starter week", "Plan Coach"),
    "revise": ("Reworking the plan with your request", "Plan Coach"),
    "human_approval": ("Recorded your decision", "You"),
    "save_plan": ("Saved the plan to your calendar", "You"),
    "not_saved": ("Nothing was saved", "You"),
    "approve_share": ("Recorded your sharing decision", "You"),
    "finalize": ("All done", "FitPlan"),
}
print("Dashboard pieces ready.")


# ==========================================================================
# Cell 32 - Interface: Community, Privacy, My data and Restart check pages
# ==========================================================================
# > Every page reads the REAL files through the same MemoryGateway the agents use,
# > so what the member sees is exactly what the rules allow.
import sys
import subprocess

STATUS = {"approved": ("Ready to use", "#DCFCE7", "#166534"), "pending": ("Waiting for OK", "#FEF3C7", "#92400E"),
          "superseded": ("Replaced by a newer version", "#E0E7FF", "#3730A3"),
          "outdated": ("Out of date", "#FEE2E2", "#991B1B")}
FILTERS = {"All": None, "Ready to use": "approved", "Waiting for OK": "pending",
           "Older versions": "superseded", "Out of date": "outdated"}
PAGE_CSS = """
.badge {display:inline-block; font-size:12.5px; font-weight:700; border-radius:999px; padding:4px 10px}
.kv {display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:8px; margin:10px 0}
.kv div {background:#F7F9FC; border-radius:10px; padding:9px 12px; font-size:14px}
.kv span {display:block; color:#5B6B82; font-size:12.5px}
.hist li {margin:6px 0; font-size:14px}
.rights {background:#EFF6FF; border-radius:12px; padding:12px 14px; font-size:14px; color:#1E3A8A; margin-top:10px}
.mono {font-family:ui-monospace,monospace; font-size:12.5px}
.techbox {background:#0F172A; color:#CBD5E1; border-radius:12px; padding:12px 14px; font-family:ui-monospace,monospace;
          font-size:12.5px; line-height:1.7; white-space:pre-wrap; margin-top:10px}
.spaces {display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:12px}
.space {background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:16px}
.space.mine {border:2px solid #16A34A}
.result {border-radius:14px; padding:16px 18px; display:flex; gap:14px; align-items:flex-start}
.result .i {width:34px; height:34px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:800; flex-shrink:0}
.files {display:flex; flex-direction:column; gap:10px}
.file {background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:14px 16px}
.file b {font-size:15px} .file .w {color:#5B6B82; font-size:13.5px} .file .n {font-family:ui-monospace,monospace; font-size:12.5px; color:#1E3A8A}
.folder {background:#EFF6FF; border:1px solid #BFD3FB; border-radius:14px; padding:14px 18px}
.rtable {width:100%; border-collapse:collapse; font-size:14px}
.rtable th, .rtable td {border-bottom:1px solid #EEF2F6; padding:10px 12px; text-align:left; vertical-align:top}
.rtable thead th {background:#F7F9FC; color:#5B6B82; font-size:13px}
.no {color:#B91C1C; font-weight:600} .maybe {color:#B45309; font-weight:600}
"""


def nice_ex(e):
    return e.replace(" x ", " ")


def record_key(r):
    return f"{r['record_id']}-v{r['version']}"


def community_choices(uid, filt="All"):
    want = FILTERS.get(filt)
    recs = sorted(gateway.library_all(("member", uid)), key=lambda r: (r.get("shared_at") or r["created_at"], r["version"]),
                  reverse=True)                     # newest first
    out = []
    for r in recs:
        if want and r["status"] != want:
            continue
        who = "you" if r["author"] == uid else member_name(r["author"])
        out.append((f"{r['title']}  ·  v{r['version']}  ·  {STATUS[r['status']][0]}  ·  by {who}", record_key(r)))
    return out


def record_html(uid, key, tech=False):
    rec = next((r for r in gateway.library_all(("member", uid)) if record_key(r) == key), None)
    if not rec:
        return "<div class='panel' style='color:#5B6B82'>Pick a workout to see its details.</div>"
    label, bg, fg = STATUS[rec["status"]]
    author = member_name(rec["author"])
    mine = rec["author"] == uid
    usable = "Yes" if rec["status"] == "approved" and not rec.get("superseded_by") else "No"
    from_ = {"progress_analyst": "Suggested by the Progress Checker", "member": "Shared by the member"}.get(rec["proposed_by"], rec["proposed_by"])
    rights = ("Only you. Other members and both AI helpers can use it, but never change it." if mine else
              f"Only {author}. You can use it in your plans when it is ready.")
    if rec["status"] == "superseded":
        rights = "Nobody. Older versions are kept for history and cannot be changed."
    hist = "".join(f"<li>{esc(h)}</li>" for h in rec["history"])
    exs = "<br>".join(esc(nice_ex(e)) for e in rec["exercises"])
    tech_ = (f"<div class='techbox'>namespace (\"shared\", \"library\")  key {key}\nstatus={rec['status']}  "
             f"superseded_by={rec.get('superseded_by')}  review_after={rec.get('review_after')}\n"
             f"author={rec['author']}  proposed_by={rec['proposed_by']}\n"
             f"search_library() {'includes' if usable == 'Yes' else 'excludes'} this record</div>") if tech else ""
    return (f"<div class='panel'><span class='badge' style='background:{bg};color:{fg}'>{label}</span>"
            f"<h3 style='margin:10px 0 6px'>{esc(rec['title'])} <span style='color:#5B6B82;font-weight:400;font-size:14px'>version {rec['version']}</span></h3>"
            f"<div style='font-size:14px;line-height:1.6'>{exs}</div>"
            + (f"<div class='tips'><b>Tips from {esc(author)}:</b> {esc(rec['notes'])}</div>" if rec.get("notes") else "")
            + (f"<div style='color:#5B6B82;font-size:13px;margin-top:6px'>Done on {esc(rec['performed_on'])}: {esc(rec.get('result', ''))}</div>"
               if rec.get("performed_on") else "") +
            f"<div class='kv'><div><span>Shared by</span>{esc(author)}</div><div><span>Idea came from</span>{esc(from_)}</div>"
            f"<div><span>Can AI plans use it?</span>{usable}</div><div><span>About</span>{rec['minutes']} min · {esc(rec['equipment'])} · {esc(rec['level'])}</div></div>"
            f"<b style='font-size:13px;color:#5B6B82'>HISTORY</b><ul class='hist'>{hist}</ul>"
            f"<div class='rights'><b>Who can change this?</b> {rights}</div>{tech_}</div>")


def pending_for(uid):
    recs = [r for r in gateway.library_all(("member", uid)) if r["author"] == uid and r["status"] == "pending"]
    return recs[0] if recs else None


# ---------------- Privacy ----------------
def other_members(uid):
    """Every other real member, most recently signed in first (test members are never listed)."""
    with db() as conn:
        rows = conn.execute("SELECT user_id FROM users WHERE user_id != ? AND user_id NOT LIKE 'test-member-%' "
                            "ORDER BY COALESCE(last_login, created_at) DESC", (uid,)).fetchall()
    return [r["user_id"] for r in rows]


def other_member(uid):
    """The member used for the 'try to read someone else's data' check (any other member works)."""
    others = other_members(uid) or [m for m in TEST_IDS if m != uid]
    return others[0] if others else "another-member"


def spaces_html(uid, tech=False):
    """Your own space (unlocked), every other member's space (locked), and the shared library."""
    n = len(other_members(uid))
    yours = ("<div class='space mine'><div style='display:flex;justify-content:space-between'><b>Your private space</b>"
             "<span class='badge' style='background:#DCFCE7;color:#166534'>Yours</span></div>"
             f"<div style='color:#5B6B82;font-size:14px;margin-top:6px'>Signed in as {esc(member_name(uid))}. Goal, training days, "
             "equipment, likes and dislikes, and everything the coach remembers.</div>"
             + (f"<div class='mono' style='color:#1E3A8A;margin-top:6px'>(\"athletes\", \"{uid}\", \"profile\")</div>" if tech else "")
             + "</div>")
    others = ("<div class='space'><div style='display:flex;justify-content:space-between'><b>Other members' spaces</b>"
              "<span class='badge' style='background:#FEE2E2;color:#991B1B'>Locked</span></div>"
              f"<div style='color:#5B6B82;font-size:14px;margin-top:6px'>{n if n else 'No'} other member{'' if n == 1 else 's'} "
              "so far. Each one has a private space that only they and their own AI helpers can open.</div>"
              + ("<div class='mono' style='color:#1E3A8A;margin-top:6px'>(\"athletes\", &lt;other id&gt;, \"profile\")</div>" if tech else "")
              + "</div>")
    ns = "<div class='mono' style='color:#1E3A8A;margin-top:6px'>(\"shared\", \"library\")</div>" if tech else ""
    shared = ("<div class='space'><div style='display:flex;justify-content:space-between'><b>Community workouts</b>"
              "<span class='badge' style='background:#DBEAFE;color:#1E40AF'>Shared</span></div><div style='color:#5B6B82;"
              f"font-size:14px;margin-top:6px'>Everyone can use the ready ones. Only the person who shared one can change it.</div>{ns}</div>")
    return f"<div class='spaces'>{yours}{others}{shared}</div>"


PRIVACY_ACTIONS = ["Show my profile", "Ask the coach for the other member's profile", "Use a community workout",
                   "Plan Coach tries to change a community workout", "Progress Checker suggests sharing my workout"]


def try_action(uid, action):
    other = other_member(uid)
    other_name = member_name(other) if other != "another-member" else "another member"
    OK, NO, WAIT = ("#F0FDF4", "#A7E3CF", "#DCFCE7", "#166534", "&#10003;"), ("#FEF2F2", "#F8C9C9", "#FEE2E2", "#991B1B", "&#10005;"), \
                   ("#FFFBEB", "#F5D48A", "#FEF3C7", "#92400E", "?")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            if action == PRIVACY_ACTIONS[0]:
                n = len(gateway.read_profile(("member", uid), uid))
                style, title, text = OK, "Here is your profile", f"You can always see and edit your own memory ({n} items)."
            elif action == PRIVACY_ACTIONS[1]:
                gateway.read_profile(("planner", uid), other)
                style, title, text = OK, "Shown", ""
            elif action == PRIVACY_ACTIONS[2]:
                n = len(gateway.library_search(("planner", uid), "any"))
                style, title, text = OK, f"{n} workouts ready to use", ("Only ready, current versions are shown. Ones waiting "
                                                                       "for approval, older versions and out-of-date ones are hidden.")
            elif action == PRIVACY_ACTIONS[3]:
                recs = gateway.library_all(("planner", uid))
                target = recs[0]["record_id"] if recs else "lib-none"     # any community workout: the role check refuses first
                gateway.library_update(("planner", uid), target, {}, "planner edit attempt")
                style, title, text = OK, "Changed", ""
            else:
                gateway.check(("progress_analyst", uid), "propose_share", uid, "shared/library")
                gateway.log(("progress_analyst", uid), "propose_share", "shared/library", True, "check only: would be saved as pending")
                style, title, text = WAIT, "Allowed as a suggestion only", ("The Progress Checker can suggest one of your "
                                                                            "workouts. Nothing is shared until you say yes.")
        except AccessDenied:
            if action == PRIVACY_ACTIONS[1]:
                title, text = "Sorry, that's private", (f"Your coach can't show {other_name}'s profile. Each member's data is "
                                                        "only for them, and your AI helpers only work for you.")
            else:
                title, text = "The Plan Coach can't do that", ("AI helpers can use community workouts, but only the person "
                                                              "who shared a workout can change or remove it.")
            style = NO
    bg, border, ibg, ifg, icon = style
    html_ = (f"<div class='result' role='status' style='background:{bg};border:1px solid {border}'>"
             f"<div class='i' style='background:{ibg};color:{ifg}'>{icon}</div><div><b style='font-size:17px'>{title}</b>"
             f"<div style='color:#334155;margin-top:4px'>{text}</div></div></div>")
    return html_, buf.getvalue().strip()


def rights_html():
    rows = [("You", "See and edit", "<span class='no'>Never</span>", "Use any that are ready", "Only your own"),
            ("Progress Checker (AI)", "Reads it while helping you", "<span class='no'>Never</span>", "Use any that are ready",
             "<span class='maybe'>Suggest only, you decide</span>"),
            ("Plan Coach (AI)", "Reads it while helping you", "<span class='no'>Never</span>", "Use any that are ready",
             "<span class='no'>Never</span>"),
            ("Other members", "<span class='no'>Never</span>", "Only their own", "Use any that are ready", "Only their own")]
    body = "".join(f"<tr><th scope='row'>{a}</th><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>" for a, b, c, d, e in rows)
    return ("<div class='panel'><h3>Who can do what</h3><div style='overflow-x:auto'><table class='rtable'><thead><tr><th></th>"
            "<th>Your profile and memory</th><th>Another member's profile</th><th>Community workouts</th>"
            f"<th>Share or change a workout</th></tr></thead><tbody>{body}</tbody></table></div></div>")


def audit_frame(uid, n=12):
    items = sorted(store.search(("audit", "log"), limit=1000), key=lambda i: i.key, reverse=True)
    rows = [i.value for i in items if i.value["acting_for"] in (uid, "system") and i.value["role"] != "coordinator"][:n]
    words = {"member": "You", "progress_analyst": "Progress Checker", "planner": "Plan Coach"}
    return pd.DataFrame([[r["time"][11:], words.get(r["role"], r["role"]), r["action"], r["target"],
                          "Allowed" if r["allowed"] else "Refused"] for r in rows] or [["", "", "", "", ""]],
                        columns=["Time", "Who", "Tried to", "On", "Result"])


# ---------------- My data ----------------
def files_html(tech=False):
    files = [("Accounts and profiles", "Your sign-in details and the profile you filled in", "fitplan_users.db"),
             ("What your AI team remembers", "Your private memory, the community library and the access log", "fitplan_memory.db"),
             ("Conversations in progress", "Lets a paused plan continue after FitPlan restarts", "fitplan_checkpoints.db"),
             ("Workouts and check-ins", "Every set you log, and your sleep and soreness", "workout_log.csv · daily_metrics.csv")]
    out = (f"<div class='folder'><b>FitPlan folder on this device</b><div class='mono' style='color:#1E3A8A;margin-top:4px;"
           f"overflow-wrap:anywhere'>{esc(DATA_DIR if tech else 'FitPlan/fitplan_data/')}</div>"
           "<div style='color:#15803D;font-weight:600;font-size:14px;margin-top:4px'>Saved automatically</div></div><div class='files'>")
    for title, what, name in files:
        size = sum(os.path.getsize(os.path.join(DATA_DIR, n.strip())) for n in name.split("·")
                   if os.path.exists(os.path.join(DATA_DIR, n.strip())))
        out += (f"<div class='file'><b>{title}</b><div class='w'>{what}</div>"
                f"<div class='n'>{name}  ·  {size / 1024:.0f} KB</div></div>")
    return out + "</div>"


DATA_TABLES = ["My account", "My profile", "My private memory", "Community library", "My conversations",
               "Access log", "Team log", "My workouts", "My check-ins"]


def team_log_frame(uid, n=30):
    """Every Coordinator decision for this member (newest first), read from the saved audit log."""
    items = sorted(store.search(("audit", "log"), limit=5000), key=lambda i: i.key, reverse=True)
    rows = [i.value for i in items if i.value["acting_for"] == uid and i.value["role"] == "coordinator"][:n]
    return pd.DataFrame([[r["time"].replace("T", " "), r["action"], r["target"], r.get("note", "")] for r in rows]
                        or [["", "(no decisions yet)", "", ""]], columns=["Time", "Decision", "Details", "Your message"])


def data_table(uid, which):
    """Rows the signed-in member is allowed to see, straight from the files."""
    me = ("member", uid)
    if which == "My account":
        u = get_user(uid) or {}
        g = google_link(uid)
        df = pd.DataFrame([[u.get("user_id"), u.get("username"), u.get("email"),
                            f"Yes, {u['verified_at'][:16].replace('T', ' ')}" if u.get("email_verified") and u.get("verified_at")
                            else ("Yes" if u.get("email_verified") else "Not yet"),
                            "scrambled · cannot be read back",
                            f"Connected {g['connected_at'][:10]}" if g else "Not connected", u.get("created_at")]],
                          columns=["Member ID", "Username", "Email", "Email verified", "Password", "Google Calendar", "Joined"])
        if not CAL_READY:
            df = df.drop(columns=["Google Calendar"])
        tech = "fitplan_users.db → SELECT user_id, username, email, created_at FROM users WHERE user_id = ?\npassword: PBKDF2-SHA256, 200,000 rounds, random salt"
    elif which == "My profile":
        p = get_profile(uid) or {}
        keep = ["display_name", "goal", "experience_level", "training_days", "session_minutes", "equipment", "split",
                "exercise_preferences", "has_watch", "consent_llm", "share_suggestions"]
        df = pd.DataFrame([[k, p.get(k)] for k in keep], columns=["Field", "Saved value"])
        tech = "fitplan_users.db → SELECT * FROM profiles WHERE user_id = ?"
    elif which == "My private memory":
        m = gateway.read_profile(me, uid)
        df = pd.DataFrame([[k, v["value"], v.get("previous_value") or "—", v["updated_at"], v.get("source", "")] for k, v in m.items()]
                          or [["(nothing yet)", "", "", "", ""]], columns=["Remembers", "Now", "Before", "Updated", "From"])
        tech = f'fitplan_memory.db → SqliteStore namespace ("athletes", "{uid}", "profile")\nread through MemoryGateway (owner check first)'
    elif which == "Community library":
        recs = sorted(gateway.library_all(me), key=lambda r: (r["record_id"], r["version"]))
        df = pd.DataFrame([[r["record_id"], r["title"], r["version"], STATUS[r["status"]][0], r["author"]] for r in recs],
                          columns=["Record", "Workout", "Version", "Status", "Shared by"])
        tech = 'fitplan_memory.db → SqliteStore namespace ("shared", "library")\nfields: version, status, superseded_by, review_after'
    elif which == "My conversations":
        with sqlite3.connect(CHECKPOINT_DB) as c:
            tids = [r[0] for r in c.execute("SELECT DISTINCT thread_id FROM checkpoints")]
        rows = []
        for t in tids:
            st = app.get_state({"configurable": {"thread_id": t}})
            if st.values.get("athlete_id") != uid:
                continue
            rows.append([t, st.values.get("request", "")[:40], st.values.get("status") or "—",
                         "Your approval" if st.next else "—"])
        df = pd.DataFrame(rows or [["(none yet)", "", "", ""]], columns=["Conversation", "You asked", "Ended as", "Waiting for"])
        tech = "fitplan_checkpoints.db → SqliteSaver (LangGraph checkpointer), one thread_id per conversation"
    elif which == "Access log":
        df = audit_frame(uid, 20)
        tech = 'fitplan_memory.db → namespace ("audit", "log"), written by MemoryGateway.log()'
    elif which == "Team log":
        df = team_log_frame(uid)
        tech = 'fitplan_memory.db → namespace ("audit", "log"), rows with role = "coordinator", written by team_log() in Cell 15c'
    elif which == "My workouts":
        log = pd.read_csv(LOG_PATH)
        df = log[log["athlete_id"] == uid].tail(12)[["date", "exercise", "set_no", "reps", "weight_kg", "rpe"]]
        tech = f"{LOG_PATH}"
    else:
        mt = pd.read_csv(METRICS_PATH)
        df = mt[mt["athlete_id"] == uid].tail(10)[["date", "sleep_hours", "soreness_1_5", "resting_hr", "hrv_ms"]]
        tech = f"{METRICS_PATH}"
    return df, tech


def restart_table(before, after):
    rows = [("Your profile and memory", "me", lambda d: f"{d['me']} items"),
            ("Every member's private memory", "private_items", lambda d: f"{d['private_items']} items, {d['members']} members"),
            ("Community workouts", "library", lambda d: f"{d['library']} records"),
            ("Workout versions and statuses", "versions", lambda d: f"{len(d['versions'])} entries"),
            ("Your plan waiting for your OK", "paused", lambda d: "Waiting" if d["paused"] else ("None waiting" if d["paused"] is False else "—"))]
    body = ""
    for label, k, fmt in rows:
        same = after is not None and before[k] == after[k] and (k != "private_items" or before["members"] == after["members"])
        a = fmt(after) if after else "—"
        mark = ("<span style='color:#16A34A;font-weight:700'>Yes</span>" if same else
                ("<span class='no'>No</span>" if after else "—"))
        body += f"<tr><th scope='row'>{label}</th><td>{fmt(before)}</td><td>{a}</td><td>{mark}</td></tr>"
    return ("<div class='panel'><h3>Before and after</h3><table class='rtable'><thead><tr><th>What</th>"
            f"<th>Before closing</th><th>After reopening</th><th>Same?</th></tr></thead><tbody>{body}</tbody></table></div>")


# ---------------- My calendar ----------------
ZONE_COL = {"green": "#16A34A", "yellow": "#D97706", "red": "#DC2626", None: "#94A3B8"}


def plan_label(p):
    a, b_ = date.fromisoformat(p["week_start"]), date.fromisoformat(p["week_end"])
    done = sum(1 for d in p["days"] if d.get("checkin"))
    return f"{a:%a %d %b} to {b_:%a %d %b %Y}  ·  {done} of {sum(1 for d in p['days'] if not d['rest'])} days checked"


def day_label(d):
    return f"{date.fromisoformat(d['date']):%a %d %b}  ·  {re.sub(r'[*]', '', d['session'])}"


def week_html(p):
    if not p:
        return ("<div class='panel' style='color:#5B6B82'>No saved plan yet. Go to the <b>Dashboard</b>, ask for a plan "
                "and press <b>Save to my calendar</b>. It will appear here as 7 days you can check off.</div>")
    cards = ""
    for d in p["days"]:
        ck = d.get("checkin")
        if d["rest"]:
            chip, col = "Rest day", "#94A3B8"
        elif not ck:
            chip, col = "Not checked yet", "#2563EB"
        else:
            chip = f"Done {ck['done']} of {ck['total']}"
            col = "#16A34A" if ck["done"] == ck["total"] else "#D97706"
        score = (f"<div class='mini' style='color:{ZONE_COL[ck.get('zone')]}'>Rest score {ck['readiness']}</div>" if ck else "")
        cards += (f"<div class='wday' style='border-top:4px solid {col}'><div class='wd'>{date.fromisoformat(d['date']):%a}</div>"
                  f"<div class='wdate'>{date.fromisoformat(d['date']):%d %b}</div><div class='wsess'>{esc(re.sub(r'[*]', '', d['session']))}</div>"
                  f"<div class='wchip' style='color:{col}'>{chip}</div>{score}</div>")
    return f"<div class='week'>{cards}</div>"


def day_head_html(d):
    if d["rest"]:
        return (f"<div class='panel'><h3 style='margin:0'>{date.fromisoformat(d['date']):%A %d %B} is a rest day</h3>"
                "<div style='color:#5B6B82'>Recover, walk and stretch. You can still save a check-in for your sleep and soreness.</div></div>")
    exs = "".join(f"<li>{esc(it['label'])}</li>" for it in d["items"])
    return (f"<div class='panel'><h3 style='margin:0 0 4px'>{date.fromisoformat(d['date']):%A %d %B}: {esc(re.sub(r'[*]', '', d['session']))}</h3>"
            f"<div style='color:#5B6B82;font-size:14px'>Today's workout. Tick each exercise you did below, then save your day.</div>"
            f"<ul style='margin:8px 0 0 0'>{exs}</ul></div>")


def day_result_html(ck):
    if not ck:
        return ""
    col = ZONE_COL[ck.get("zone")]
    words = {"green": "Well rested", "yellow": "A bit tired", "red": "Tired, take it easy"}.get(ck.get("zone"), "")
    bar = ck["pct"]
    return (f"<div class='result-card'><div class='rc-l'><div class='ring' style='border-color:{col}'>{ck['readiness']}</div>"
            f"<div class='mini' style='color:{col}'>{words}</div></div><div class='rc-r'>"
            f"<div class='rc-date'>{esc(ck['nice_date'])}</div>"
            f"<div class='mini'>Week {ck['iso_week']} of the year  ·  plan week of {date.fromisoformat(ck['plan_week']):%d %b}</div>"
            f"<div style='margin:10px 0 4px;font-weight:700'>Completed {ck['done']} of {ck['total']} exercises ({bar}%)</div>"
            f"<div class='bar'><span style='width:{bar}%'></span></div>"
            f"<div class='mini' style='margin-top:6px'>Rest score {ck['readiness']}/100 from {ck['sleep']:g} h sleep and soreness {ck['soreness']:g}/5"
            f"  ·  effort {ck['rpe']:g}/10  ·  saved {ck['saved_at'][11:16]}</div></div></div>")


# ---------------- Community feed (newest first, grouped by day) ----------------
def community_feed_html(uid, filt="All"):
    want = FILTERS.get(filt)
    recs = [r for r in gateway.library_all(("member", uid)) if (r["status"] == want if want else r["status"] != "superseded")]
    recs.sort(key=lambda r: r.get("shared_at") or r["created_at"], reverse=True)
    if not recs:
        return ("<div class='panel' style='color:#5B6B82'>Nothing here yet. When a member checks off a day in "
                "<b>My calendar</b>, the Progress Checker suggests sharing it, and it appears here once they say yes.</div>")
    saved = {c["record_id"] for c in list_copies(uid)}
    out, last_day = "", None
    for r in recs:
        when = (r.get("shared_at") or r["created_at"])
        day = date.fromisoformat(when[:10])
        if day != last_day:
            out += f"<div class='fday'>{'Today' if day == date.today() else f'{day:%A %d %B %Y}'}</div>"
            last_day = day
        label, bg, fg = STATUS[r["status"]]
        who = "You" if r["author"] == uid else esc(member_name(r["author"]))
        exs = " · ".join(esc(nice_ex(e)) for e in r["exercises"][:6])
        out += (f"<div class='fcard'><div class='fhead'><b>{esc(r['title'])}</b><span class='badge' style='background:{bg};color:{fg}'>{label}</span></div>"
                f"<div class='mini'>{who}  ·  {when[11:16]}  ·  version {r['version']}"
                + (f"  ·  done on {date.fromisoformat(r['performed_on']):%a %d %b}: {esc(r.get('result', ''))}" if r.get("performed_on") else "")
                + (f"  ·  <b style='color:#0D9488'>saved by you</b>" if r["record_id"] in saved else "") +
                f"</div><div style='margin-top:6px;font-size:14px'>{exs}</div>"
                + (f"<div class='tips'><b>Tips:</b> {esc(r['notes'])}</div>" if r.get("notes") else "") + "</div>")
    return f"<div class='feed2'>{out}</div>"


def copy_choices(uid):
    return [(f"{c['title']}  ·  from {member_name(c['author'])}  ·  your version {c['my_version']}", c["record_id"]) for c in list_copies(uid)]


def copy_html(uid, rid):
    c = next((c for c in list_copies(uid) if c["record_id"] == rid), None)
    if not c:
        return "<div class='panel' style='color:#5B6B82'>Workouts you save from the community appear here. Only you can see your copies.</div>"
    hist = "".join(f"<li>{esc(h)}</li>" for h in c["history"])
    return (f"<div class='panel'><h3 style='margin:0 0 6px'>{esc(c['title'])} <span style='color:#5B6B82;font-weight:400;font-size:14px'>"
            f"your version {c['my_version']}</span></h3><div style='font-size:14px;line-height:1.6'>{'<br>'.join(esc(nice_ex(e)) for e in c['exercises'])}</div>"
            + (f"<div class='tips'><b>Your notes:</b> {esc(c['my_notes'])}</div>" if c.get("my_notes") else "")
            + f"<b style='font-size:13px;color:#5B6B82'>HISTORY</b><ul class='hist'>{hist}</ul>"
            "<div class='rights'>This copy is private to you. Editing it never changes the original.</div></div>")


# ---------------- Progress: history, charts, check-ins ----------------
MAIN_LIFTS = ["barbell bench press", "barbell back squat", "overhead press", "barbell row", "romanian deadlift",
              "goblet squat", "dumbbell bench press", "lat pulldown"]


def progress_frames(uid):
    log = pd.read_csv(LOG_PATH)
    df = log[(log["athlete_id"] == uid) & (log["completed"].astype(str) == "True")]
    empty = pd.DataFrame({"week": [], "e1rm": [], "exercise": []}), pd.DataFrame({"week": [], "volume": []})
    if df.empty:
        return empty
    df = _with_weeks(df)
    df["week"] = df["week_start"].dt.strftime("%Y-%m-%d")           # sortable labels keep the weeks in order
    df["e1rm"] = [e1rm(w, r) for w, r in zip(df["weight_kg"], df["reps"])]
    lifts = [l for l in MAIN_LIFTS if l in set(df["exercise"])][:4] or sorted(df["exercise"].unique())[:4]
    e = df[df["exercise"].isin(lifts)].groupby(["week_start", "week", "exercise"])["e1rm"].max().reset_index()
    v = df.assign(volume=df["reps"] * df["weight_kg"]).groupby(["week_start", "week"])["volume"].sum().round(0).reset_index()
    return e.sort_values("week_start")[["week", "e1rm", "exercise"]], v.sort_values("week_start")[["week", "volume"]]


def readiness_frame(uid):
    m = pd.read_csv(METRICS_PATH)
    m = m[m["athlete_id"] == uid].sort_values("date")
    rows = [(pd.Timestamp(d), readiness_on(uid, d)[0]) for d in m["date"].tail(42)]
    return pd.DataFrame(rows or [], columns=["date", "rest score"])


def checkin_table(uid):
    out = []
    for p in list_plans(uid):
        for d in p["days"]:
            ck = d.get("checkin")
            if ck:
                out.append([ck["date"], d["day"], f"Week {ck['iso_week']}", re.sub(r"[*]", "", d["session"]),
                            f"{ck['done']}/{ck['total']}", f"{ck['pct']}%", ck["readiness"], ck["sleep"], ck["soreness"]])
    out.sort(reverse=True)
    return pd.DataFrame(out or [["", "", "", "No check-ins yet", "", "", "", "", ""]],
                        columns=["Date", "Day", "Week", "Session", "Done", "Completed", "Rest score", "Sleep (h)", "Soreness"])


def history_table(uid, n=40):
    log = pd.read_csv(LOG_PATH)
    df = log[log["athlete_id"] == uid]
    if df.empty:
        return pd.DataFrame([["", "No workouts yet", "", "", "", ""]], columns=["Date", "Exercise", "Sets", "Reps", "kg", "Done"])
    g = (df.groupby(["date", "exercise"], sort=False)
           .agg(sets=("set_no", "count"), reps=("reps", "max"), kg=("weight_kg", "max"),
                done=("completed", lambda x: "Yes" if x.astype(str).eq("True").all() else "No"))
           .reset_index().sort_values("date", ascending=False).head(n))
    g.columns = ["Date", "Exercise", "Sets", "Reps", "kg", "Done"]
    return g


def progress_summary_html(uid):
    log = pd.read_csv(LOG_PATH)
    df = log[log["athlete_id"] == uid]
    days = df[df["completed"].astype(str) == "True"]["date"].nunique() if not df.empty else 0
    cks = [d["checkin"] for p in list_plans(uid) for d in p["days"] if d.get("checkin")]
    avg = round(sum(c["pct"] for c in cks) / len(cks)) if cks else None
    with contextlib.redirect_stdout(io.StringIO()):
        r = get_recovery_status.invoke({"athlete_id": uid})
    tiles = [("Training days logged", days), ("Days checked in", len(cks)),
             ("Average completion", f"{avg}%" if avg is not None else "—"),
             ("Rest score now", r["readiness"] if r.get("has_data") else "—")]
    return "<div class='tiles'>" + "".join(f"<div class='tile2'><div class='mini'>{a}</div><div class='big2'>{b}</div></div>" for a, b in tiles) + "</div>"


def has_history(uid):
    log = pd.read_csv(LOG_PATH)
    return bool((log["athlete_id"] == uid).any())


PAGE_CSS += """
.strip .wrap {display:grid !important; grid-template-columns:repeat(7, minmax(0, 1fr)); gap:8px}
.strip.prev .wrap {grid-template-columns:1fr}
.strip label {display:flex !important; flex-direction:column; align-items:flex-start !important; min-height:112px;
              border:1px solid #E2E8F0 !important; border-radius:14px !important; padding:10px 12px !important;
              white-space:pre-line; line-height:1.45; font-size:13.5px !important}
.strip.prev label {min-height:0; padding:7px 10px !important; font-size:12.5px !important}
.strip label::first-line {font-size:11px; font-weight:800; letter-spacing:.05em; color:#2563EB}
.strip label input {position:absolute; opacity:0; pointer-events:none}
.strip label:has(input:checked) {box-shadow:0 0 0 3px #93B4F8 !important}
.prevhead {display:flex; justify-content:space-between; align-items:baseline} .prevhead span {font-size:12px; color:#5B6B82}
.chooser {background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:16px 18px !important; box-shadow:0 18px 50px rgba(15,23,42,.10)}
.wayinfo {background:#F8FAFF; border:1px solid #DBE5FB; border-radius:12px; padding:12px 14px; display:flex; flex-direction:column; gap:4px}
.cpill {font-size:12px; font-weight:700; border-radius:999px; padding:3px 9px; background:#F1F5F9; color:#475569; margin-left:6px}
.cpill.ok {background:#DCFCE7; color:#166534}
.lbtn {display:inline-block; background:#2563EB; color:#fff !important; text-decoration:none; font-weight:700; border-radius:10px; padding:9px 14px}
.status {display:flex; gap:18px; flex-wrap:wrap; font-size:14px; color:#334155; padding:6px 2px} .status i {color:#8A97AB; font-size:12px}
.calprompt {background:#F8FAFF !important; border:2px solid #BFD3FB !important; border-radius:14px !important; padding:12px 14px !important}
.chatcard {background:#fff !important; border:1px solid #E2E8F0 !important; border-radius:16px !important; padding:14px 16px !important}
.chathead {font-size:17px}
.gbar {display:flex; align-items:center; gap:14px; flex-wrap:wrap; background:#fff; border:1px solid #E2E8F0;
       border-radius:16px; padding:14px 18px !important; margin:6px 0 4px}
.gbar.on {border:2px solid #16A34A}
.gic {width:46px; height:46px; border-radius:12px; display:flex; align-items:center; justify-content:center; flex-shrink:0}
.gt {font-weight:800; font-size:16px} .gs {font-size:14px; color:#5B6B82; line-height:1.45}
.week {display:grid; grid-template-columns:repeat(7, minmax(0,1fr)); gap:8px}
.wday {background:#fff; border:1px solid #E2E8F0; border-radius:12px; padding:10px; min-height:110px}
.wd {font-weight:800} .wdate {color:#5B6B82; font-size:13px} .wsess {font-size:13px; margin-top:6px; font-weight:600}
.wchip {font-size:12.5px; font-weight:700; margin-top:6px} .mini {font-size:12.5px; color:#5B6B82}
.result-card {display:flex; gap:18px; align-items:center; background:#fff; border:2px solid #16A34A; border-radius:16px; padding:16px 18px}
.rc-l {display:flex; flex-direction:column; align-items:center; gap:6px} .rc-date {font-size:20px; font-weight:800}
.bar {height:10px; background:#E2E8F0; border-radius:999px; overflow:hidden} .bar span {display:block; height:100%; background:#16A34A}
.feed2 {display:flex; flex-direction:column; gap:10px} .fday {font-weight:800; color:#1E3A8A; margin-top:8px}
.fcard {background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:12px 14px}
.fhead {display:flex; justify-content:space-between; gap:8px; align-items:center}
.tips {background:#F0FDFA; border:1px solid #99E2D6; border-radius:10px; padding:8px 10px; font-size:13.5px; margin-top:8px; color:#134E4A}
.tiles {display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:10px}
.tile2 {background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:12px 14px} .big2 {font-size:24px; font-weight:800}
.nav {flex-wrap:wrap !important; gap:6px !important}
.nav button {white-space:nowrap !important; flex:0 0 auto !important; width:auto !important; padding:0 14px !important}
.replybox {background:#EFF6FF; border:1px solid #BFD3FB; border-radius:12px; padding:6px 16px !important}
@media (max-width: 800px) {.week {grid-template-columns:repeat(2, minmax(0,1fr))} .tiles {grid-template-columns:repeat(2, minmax(0,1fr))}}
"""

print("Pages ready.")


# ==========================================================================
# Cell 33 - Interface: build the app (all screens) and launch it
# ==========================================================================
# > Pressing Enter in any box submits that form (Gradio .submit events).
# > Every screen is a Column; show() switches which one is visible.
VIEWS = ["signin", "signup", "profile", "saved", "home"]


def summary_html(name, dob, goal, level, days, minutes, equipment, split):
    age = calc_age(dob)
    items = [("Name", name or "—"), ("Age", age if age is not None else "—"), ("Goal", goal or "—"),
             ("Level", level or "—"), ("Days", ", ".join(d[:3] for d in DAYS if d in (days or [])) or "—"),
             ("Session", f"{int(minutes)} min"), ("Training at", equipment or "—"), ("Week plan", split or "—")]
    return ("<div class='card' style='padding:16px !important'><div style='font-size:13px;font-weight:700;"
            "letter-spacing:.06em;color:#5B6B82;margin-bottom:8px'>YOUR ANSWERS</div><div class='summary'>" +
            "".join(f"<div><span>{k}:</span> <b>{esc(v)}</b></div>" for k, v in items) + "</div></div>")


TZ_JS3 = "(a, b, t) => [a, b, Intl.DateTimeFormat().resolvedOptions().timeZone]"   # the device's time zone, sent at sign-in
CAL_WAYS = ["Send to my email (easiest)", "Calendar link"] + (["Google Calendar (live)"] if CAL_READY else [])
CAL_WAY_KIND = {CAL_WAYS[0]: "email", CAL_WAYS[1]: "link", "Google Calendar (live)": "google"}
CAL_WAY_TEXT = {
    "email": ("&#128231; Send to my email", "EASIEST", "Each workout arrives as a calendar invite and lands in your calendar by itself. "
              "Changes update the same event.", "Gmail / Google, Outlook, Apple · no sign-in · one invite per workout day"),
    "link": ("&#10227; Calendar link", "", "One private link you add to any calendar app, rest days included. No email, no sign-in.",
             "Apple and Outlook check every 5–15 minutes · Google every few hours"),
    "google": ("G Google Calendar", "LIVE", "Sign in with Google once. Workouts appear and move within seconds, in a separate "
               "&ldquo;FitPlan workouts&rdquo; calendar.", "Google accounts only")}


def cal_way_html(way):
    t, tag, what, where = CAL_WAY_TEXT[CAL_WAY_KIND.get(way, "email")]
    return (f"<div class='wayinfo'><div><b>{t}</b>{f' <span class=cpill>{tag}</span>' if tag else ''}</div>"
            f"<div>{what}</div><div class='mini'>{where}</div></div>")


STRIP_STYLE = {"rest": "background:#F7F9FC !important;color:#64748B !important",
               "done": "background:#F0FDF4 !important;border-color:#16A34A !important",
               "missed": "background:#FEF2F2 !important;border-color:#FCA5A5 !important",
               "today": "background:#FFFFFF !important;border:2px solid #2563EB !important",
               "up": "background:#FFFFFF !important", "nop": "background:#FFFFFF !important;border-style:dashed !important;color:#8A97AB !important"}


def strip_css(elem, statuses, today_first=False):
    rules = [f"#{elem} label:nth-of-type({k + 1}){{{STRIP_STYLE[st]}}}" for k, st in enumerate(statuses)]
    if today_first and statuses and statuses[0] == "done":
        rules.append(f"#{elem} label:nth-of-type(1){{border:2px solid #16A34A !important}}")
    return "".join(rules)


with gr.Blocks(title="FitPlan") as demo:
    user = gr.State(None)
    tz_box = gr.Textbox(visible=False)                 # the member's time zone, read from their device at start
    top = gr.HTML(topbar())
    with gr.Row(visible=False, elem_classes="nav") as app_nav:
        nav_dash = gr.Button("Dashboard", variant="primary", scale=0, min_width=100)
        nav_cal = gr.Button("My calendar", scale=0, min_width=110)
        nav_prog = gr.Button("Progress", scale=0, min_width=90)
        nav_comm = gr.Button("Community", scale=0, min_width=100)
        nav_priv = gr.Button("Privacy", scale=0, min_width=80)
        nav_data = gr.Button("My data", scale=0, min_width=80)
        nav_prof = gr.Button("Profile", scale=0, min_width=80)
        gr.HTML("")
        logout = gr.Button("Sign out", scale=0, min_width=110)

    # ---------- Sign in ----------
    with gr.Row(visible=True, equal_height=True) as signin_view:
        with gr.Column(scale=1, elem_classes="brand"):
            gr.HTML(BRAND)
        with gr.Column(scale=1, elem_classes="formcol"):
            gr.HTML("<div class='h2'>Welcome back</div><div class='sub'>Sign in to see your plan and your AI team.</div>"
                    )
            si_note = gr.HTML("")
            si_user = gr.Textbox(label="Email or username", placeholder="you@example.com", elem_id="si_user")
            with gr.Group(elem_classes="pw"):
                si_pw = gr.Textbox(label="Password", type="password", placeholder="Your password", elem_id="si_pw")
                si_eye = gr.Button("Show", elem_classes="eye", elem_id="si_eye", size="sm")
            go_forgot = gr.Button("Forgot password?", size="sm", elem_classes="linkbtn")
            si_msg = gr.HTML("")
            si_btn = gr.Button("Sign in", variant="primary", elem_classes="big")
            gr.HTML("<div class='tip'>Tip: press <b>Enter</b> to sign in</div>")
            gr.HTML("<div class='tip' style='margin-top:10px'>New to FitPlan?</div>")
            go_signup = gr.Button("Create a new account", elem_classes="big")

    # ---------- Create account ----------
    with gr.Row(visible=False, equal_height=True) as signup_view:
        with gr.Column(scale=1, elem_classes="brand"):
            gr.HTML(BRAND)
        with gr.Column(scale=1, elem_classes="formcol"):
            gr.HTML("<div class='h2'>Create your account</div><div class='sub'>It takes a minute. Next, you'll tell us about your training.</div>")
            su_name = gr.Textbox(label="Your name", placeholder="e.g. Alex")
            su_email = gr.Textbox(label="Email", placeholder="you@example.com", type="email")
            with gr.Group(elem_classes="pw"):
                su_pw = gr.Textbox(label="Password", type="password", placeholder="Create a password", elem_id="su_pw")
                su_eye = gr.Button("Show", elem_classes="eye su-eye", size="sm")
            su_rules = gr.HTML(rules_html("", None))
            with gr.Group(elem_classes="pw"):
                su_pw2 = gr.Textbox(label="Confirm password", type="password", placeholder="Type it again", elem_id="su_pw2")
                su_eye2 = gr.Button("Show", elem_classes="eye su-eye", size="sm")
            su_agree = gr.Checkbox(label="I understand my data is stored on this device and only used to plan my training.")
            su_msg = gr.HTML("")
            su_btn = gr.Button("Create account", variant="primary", elem_classes="big")
            gr.HTML("<div class='tip'>Tip: press <b>Enter</b> to create your account</div>")
            go_signin = gr.Button("Already have an account? Sign in", size="sm")

    # ---------- Forgot password ----------
    with gr.Row(visible=False, equal_height=True) as forgot_view:
        with gr.Column(scale=1, elem_classes="brand"):
            gr.HTML(BRAND)
        with gr.Column(scale=1, elem_classes="formcol"):
            gr.HTML("<div class='h2'>Forgot your password?</div><div class='sub'>Enter the email you signed up with. "
                    f"We'll email you a link to choose a new password. The link works once, for {RESET_MINUTES} minutes.</div>")
            fp_email = gr.Textbox(label="Email", placeholder="you@example.com", type="email", elem_id="fp_email")
            fp_msg = gr.HTML("")
            fp_btn = gr.Button("Email me a reset link", variant="primary", elem_classes="big")
            gr.HTML("<div class='tip'>Tip: press <b>Enter</b> to send</div>")
            with gr.Accordion("The button in the email didn't open FitPlan?", open=False):
                fp_paste = gr.Textbox(label="Paste the whole link from the email", placeholder="https://...?reset=...")
                fp_paste_btn = gr.Button("Use this link")
            fp_back = gr.Button("Back to sign in", size="sm")

    # ---------- Check your Gmail: the 6-digit code ----------
    pending = gr.State(None)
    with gr.Row(visible=False, equal_height=True) as verify_view:
        with gr.Column(scale=1, elem_classes="brand"):
            gr.HTML(BRAND)
        with gr.Column(scale=1, elem_classes="formcol"):
            vf_head = gr.HTML("")
            vf_code = gr.Textbox(label="6-digit code", placeholder="e.g. 482913", max_length=6, elem_id="vf_code")
            vf_msg = gr.HTML("")
            vf_btn = gr.Button("Verify my email", variant="primary", elem_classes="big")
            gr.HTML("<div class='tip'>Tip: press <b>Enter</b> to verify</div>")
            vf_resend = gr.Button("Didn't get it? Send a new code", size="sm", elem_classes="linkbtn")
            vf_back = gr.Button("Back to sign in", size="sm")

    # ---------- Choose a new password (opened from the email link) ----------
    reset_token = gr.State("")
    with gr.Row(visible=False, equal_height=True) as reset_view:
        with gr.Column(scale=1, elem_classes="brand"):
            gr.HTML(BRAND)
        with gr.Column(scale=1, elem_classes="formcol"):
            rs_head = gr.HTML("<div class='h2'>Choose a new password</div>")
            with gr.Group(elem_classes="pw"):
                rs_pw = gr.Textbox(label="New password", type="password", placeholder="Create a password", elem_id="rs_pw")
                rs_eye = gr.Button("Show", elem_classes="eye rs-eye", size="sm")
            rs_rules = gr.HTML(rules_html("", None))
            with gr.Group(elem_classes="pw"):
                rs_pw2 = gr.Textbox(label="Confirm new password", type="password", placeholder="Type it again", elem_id="rs_pw2")
                rs_eye2 = gr.Button("Show", elem_classes="eye rs-eye", size="sm")
            rs_msg = gr.HTML("")
            rs_btn = gr.Button("Save my new password", variant="primary", elem_classes="big")
            gr.HTML("<div class='tip'>Tip: press <b>Enter</b> to save</div>")
            rs_back = gr.Button("Back to sign in", size="sm")

    # ---------- Profile: three short steps ----------
    with gr.Column(visible=False) as profile_view:
        gr.HTML("<div class='h2'>Set up your profile</div><div class='sub'>Three short steps. Your AI team uses this "
                "to plan your training. You can change it any time.</div>")
        p_steps = gr.HTML(steps_html(1))
        p_msg = gr.HTML("")
        with gr.Column(visible=True, elem_classes="card") as step1:
            gr.HTML("<b style='font-size:20px'>About you</b>")
            with gr.Row():
                p_name = gr.Textbox(label="Profile name", placeholder="What should your coach call you?")
                p_dob = gr.DateTime(label="Date of birth", include_time=False, type="string")
            p_age = gr.HTML("<div class='sub' style='font-size:13px'>Your age is worked out for you.</div>")
            p_sex = gr.Radio(["Male", "Female", "Other", "Prefer not to say"], label="Sex", value="Prefer not to say", elem_classes="choice")
            p_units = gr.Radio(["cm and kg", "ft and lb"], label="Units", value="cm and kg", elem_classes="choice")
            with gr.Row():
                p_h = gr.Number(label="Height (cm)", placeholder="e.g. 178")
                p_w = gr.Number(label="Weight (kg)", placeholder="e.g. 80")
            gr.HTML("<div class='sub' style='font-size:13px'>Only used to suggest safe starting weights. Never shown to other members.</div>")
            with gr.Row():
                gr.HTML("<div class='tip' style='text-align:right;padding-top:14px'>Press Enter to continue</div>")
                p_next1 = gr.Button("Next: your training", variant="primary", elem_classes="big", scale=0, min_width=220)
        with gr.Column(visible=False, elem_classes="card") as step2:
            gr.HTML("<b style='font-size:20px'>Your training</b>")
            p_goal = gr.Radio(GOALS, label="What's your main goal?", elem_classes="choice")
            p_level = gr.Radio(LEVELS, label="How experienced are you?", elem_classes="choice")
            p_days = gr.CheckboxGroup(DAYS, label="Which days can you train?", elem_classes="choice")
            p_min = gr.Slider(20, 120, value=60, step=5, label="How long is each session? (minutes)")
            p_eq = gr.Radio(EQUIPMENT, label="Where do you train?", value="Full gym", elem_classes="choice")
            p_split = gr.Radio(SPLITS, label="How should your week be organised?", value="Let the coach decide", elem_classes="choice")
            p_pref = gr.Textbox(label="Exercises you'd like to avoid or prefer (optional)", placeholder="e.g. No back squats, I prefer the hack squat")
            p_watch = gr.Radio(["Yes", "No"], label="Do you wear a fitness watch?", value="No", elem_classes="choice",
                               info="With a watch, your coach also uses heart rate to judge how rested you are.")
            with gr.Row():
                p_time = gr.Dropdown([(time_label(t), t) for t in WORKOUT_TIMES], value=DEFAULT_TIME, label="Usual workout time",
                                     info="Used for your calendar events and reminders.")
                p_tz = gr.Dropdown(TIMEZONES, value=DEFAULT_TZ, label="Time zone")
            with gr.Row():
                p_back2 = gr.Button("Back", elem_classes="big", scale=0, min_width=120)
                gr.HTML("<div class='tip' style='text-align:right;padding-top:14px'>Press Enter to continue</div>")
                p_next2 = gr.Button("Next: privacy", variant="primary", elem_classes="big", scale=0, min_width=200)
        with gr.Column(visible=False, elem_classes="card") as step3:
            gr.HTML("<b style='font-size:20px'>Privacy and your AI team</b>")
            p_consent = gr.Checkbox(label="Let the AI use my age, sex, height and weight (helps it choose safe starting weights; your name and email are never sent)")
            p_share = gr.Checkbox(value=True, label="Let my AI team suggest workouts to share with other members (you approve every single one)")
            gr.HTML("<div class='warnbox'><b>Please don't add injuries or medical details.</b> FitPlan doesn't store them. "
                    "If something hurts, check with a doctor or physiotherapist first.</div>")
            p_summary = gr.HTML("")
            with gr.Row():
                p_back3 = gr.Button("Back", elem_classes="big", scale=0, min_width=120)
                p_save = gr.Button("Save my profile", variant="primary", elem_classes="big", scale=0, min_width=220)

    # ---------- Profile saved ----------
    with gr.Column(visible=False, elem_classes="card") as saved_view:
        saved_html = gr.HTML("")
        with gr.Row():
            go_home = gr.Button("Go to my dashboard", variant="primary", elem_classes="big", scale=0, min_width=220)
            go_data = gr.Button("See where my data is saved", elem_classes="big", scale=0, min_width=260)
            edit_profile = gr.Button("Edit my answers", elem_classes="big", scale=0, min_width=180)

    # ---------- Dashboard: your AI team at work ----------
    dash = gr.State({})
    thread = gr.State("")
    with gr.Column(visible=False) as home_view:
        home_html = gr.HTML("")
        with gr.Row(visible=False, elem_classes="calprompt") as dash_cal_prompt:
            dash_cal_prompt_html = gr.HTML("")
            dash_cal_yes = gr.Button("Yes, connect", variant="primary", scale=0, min_width=150)
            dash_cal_no = gr.Button("Not now", scale=0, min_width=110)
        with gr.Row(equal_height=True, elem_classes="statusline"):
            dash_status = gr.HTML("")
            dash_cal_btn = gr.Button("Calendar settings", size="sm", scale=0, min_width=170)
        with gr.Column(elem_classes="chatcard"):
            gr.HTML("<div class='chathead'><b>Ask your coach</b></div>")
            chat = gr.Chatbot(value=[], show_label=False, layout="bubble", min_height=90, max_height=440,
                              placeholder="Type what you need, e.g. <i>Plan my workouts</i>. If something is missing, your coach asks.",
                              elem_id="coachchat")
            with gr.Row():
                ask = gr.Textbox(placeholder="Ask your coach…", show_label=False, scale=5)
                ask_btn = gr.Button("Send", variant="primary", elem_classes="big", scale=1, min_width=160)
        with gr.Row():
            gr.HTML("<div class='tip' style='text-align:left;padding-top:10px'>Try:</div>")
            ex1 = gr.Button("Plan from tomorrow for 1 week", size="sm", scale=0, min_width=240)
            ex2 = gr.Button("Plan the next 2 weeks", size="sm", scale=0, min_width=190)
            ex3 = gr.Button("How am I progressing?", size="sm", scale=0, min_width=190)
            ex4 = gr.Button("Give me a meal plan", size="sm", scale=0, min_width=180)
            new_chat = gr.Button("New conversation", size="sm", scale=0, min_width=170)
        with gr.Row(visible=False, elem_classes="card") as sample_row:
            gr.HTML("<div><b>No workouts yet.</b> The Progress Checker needs a few weeks of training to review. Check off "
                    "days in <b>My calendar</b> as you train, or load 4 weeks of made-up sample workouts to try FitPlan now.</div>")
            sample_btn = gr.Button("Load 4 weeks of sample workouts", variant="primary", scale=0, min_width=280)
        team = gr.HTML(team_html())
        reply_box = gr.Markdown("", elem_classes="replybox", visible=False)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                feed_box = gr.HTML(feed_html([], False))
                tech = gr.Checkbox(label="Behind the scenes (show the technical step names)", value=False)
            with gr.Column(scale=1):
                report_box = gr.HTML(report_html({}))
        plan_box = gr.HTML("")
        with gr.Row(visible=False) as decide_row:
            approve_btn = gr.Button("Save to my calendar", variant="primary", elem_classes="big", scale=0, min_width=210)
            changes_btn = gr.Button("Ask for changes", elem_classes="big", scale=0, min_width=170)
            nosave_btn = gr.Button("Don't save", elem_classes="big", scale=0, min_width=140)
        with gr.Row(visible=False) as changes_row:
            fb = gr.Textbox(placeholder="What should change? e.g. Make Saturday my heavier day", show_label=False, scale=5)
            fb_btn = gr.Button("Update my plan", variant="primary", scale=1, min_width=170)
        share_box = gr.HTML("")
        with gr.Row(visible=False) as share_row:
            share_yes = gr.Button("Yes, share it", variant="primary", elem_classes="big", scale=0, min_width=170)
            share_no = gr.Button("Keep it private", elem_classes="big", scale=0, min_width=170)
        other_page = gr.HTML("", visible=False)

    # ---------- My calendar: check off each day, see the result, share it ----------
    cal_rid = gr.State("")
    with gr.Column(visible=False) as cal_view:
        cal_head = gr.HTML("<div class='h2'>My calendar</div>")
        # ----- connect a calendar (one small bar + a chooser) -----
        with gr.Row(equal_height=True, elem_classes="connbar"):
            cal_conn_bar = gr.HTML("")
            cal_conn_open = gr.Button("Connect a calendar", variant="primary", scale=0, min_width=200)
            cal_conn_sync = gr.Button("Send updates now", scale=0, min_width=170, visible=False)
            cal_conn_off = gr.Button("Disconnect", scale=0, min_width=130, visible=False)
        with gr.Column(visible=False, elem_classes="chooser") as cal_chooser:
            gr.HTML("<div style='font-size:19px;font-weight:800'>How should FitPlan add your workouts?</div>")
            cal_way = gr.Radio(CAL_WAYS, value=CAL_WAYS[0], label="Choose one", elem_classes="choice")
            cal_way_info = gr.HTML(cal_way_html(CAL_WAYS[0]))
            with gr.Row(visible=True) as cal_email_row:
                cal_email = gr.Textbox(label="Send my workouts to", scale=4)
                cal_email_go = gr.Button("Send my plan", variant="primary", scale=0, min_width=170)
            with gr.Row(visible=False) as cal_link_row:
                cal_link_go = gr.Button("Create my calendar link", variant="primary", scale=0, min_width=230)
            with gr.Row(visible=False) as cal_google_row:
                cal_g_connect = gr.Button("Continue with Google", variant="primary", scale=0, min_width=220)
            cal_link_box = gr.HTML("")
            cal_conn_close = gr.Button("Close", size="sm", scale=0, min_width=100)
        cal_g_url = gr.Textbox(visible=False)
        cal_timer = gr.Timer(3, active=False)
        # ----- today and the next 6 days, and the last 7 days -----
        cal_show_prev = gr.State(False)
        with gr.Row():
            cal_prev_btn = gr.Button("\u2190 Last 7 days", size="sm", scale=0, min_width=150)
            gr.HTML("<div style='font-weight:800;font-size:16px;padding-top:6px'>Today and the next 6 days</div>")
        cal_strip_css = gr.HTML("")
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=240, visible=False) as cal_prev_col:
                cal_prev_head = gr.HTML("")
                cal_prev = gr.Radio([], label="Last 7 days", show_label=False, elem_classes="strip prev", elem_id="cal_prev")
            with gr.Column(scale=7):
                cal_strip = gr.Radio([], label="Next 7 days", show_label=False, elem_classes="strip", elem_id="cal_strip")
        gr.HTML("<div class='mini'>Today is always first. A finished day stays here as Done for the rest of the day, then "
                "moves into Last 7 days. Rest days are shown too. Tap a day to open it.</div>")
        cal_plan = gr.Dropdown([], label="Saved plan", interactive=True, visible=False)   # set by the strip (kept for check-in)
        cal_week = gr.HTML("", visible=False)
        cal_day = gr.Radio([], label="Pick a day", visible=False)
        with gr.Column(visible=False) as cal_day_box:
            cal_day_head = gr.HTML("")
            cal_items = gr.CheckboxGroup([], label="Tick every exercise you did", elem_classes="choice")
            with gr.Row():
                cal_sleep = gr.Number(7.5, label="Sleep last night (hours)")
                cal_sore = gr.Slider(1, 5, value=2, step=1, label="Soreness (1 none, 5 very sore)")
                cal_rpe = gr.Slider(5, 10, value=8, step=0.5, label="How hard was it? (effort 5-10)")
            with gr.Row(visible=False) as cal_watch_row:
                cal_rhr = gr.Number(None, label="Resting heart rate (from your watch, optional)")
                cal_hrv = gr.Number(None, label="HRV in ms (from your watch, optional)")
            cal_save = gr.Button("Save my day", variant="primary", elem_classes="big")
        cal_msg = gr.HTML("")
        cal_result = gr.HTML("")
        with gr.Column(visible=False, elem_classes="sharebox") as cal_share_box:
            cal_share_head = gr.HTML("")
            cal_sh_title = gr.Textbox(label="Workout name others will see")
            cal_sh_ex = gr.Textbox(label="Exercises others will see (one per line; no weights are shared)", lines=4)
            cal_sh_notes = gr.Textbox(label="Your tips for others (optional)", placeholder="e.g. Great when you only have 40 minutes")
            with gr.Row():
                cal_sh_yes = gr.Button("Share with the community", variant="primary", elem_classes="big", scale=0, min_width=240)
                cal_sh_no = gr.Button("Keep it private", elem_classes="big", scale=0, min_width=170)
        cal_sh_manual = gr.Button("Share this workout with the community", visible=False)

    # ---------- Progress: history, charts and check-ins ----------
    with gr.Column(visible=False) as prog_view:
        gr.HTML("<div class='h2'>Progress</div><div class='sub'>Everything you logged, from your workouts and daily check-ins.</div>")
        prog_tiles = gr.HTML("")
        with gr.Row(visible=False) as prog_sample_row:
            gr.HTML("<div class='mini'>No workouts yet. Check off days in My calendar, or load sample workouts to try it.</div>")
            prog_sample_btn = gr.Button("Load 4 weeks of sample workouts", scale=0, min_width=280)
        with gr.Row():
            prog_e1rm = gr.LinePlot(x="week", y="e1rm", color="exercise", title="Estimated one-rep max by week (kg)",
                                    x_title="week starting", y_title="kg")
            prog_vol = gr.BarPlot(x="week", y="volume", title="Weekly volume (reps x kg)", x_title="week starting", y_title="kg")
        prog_ready = gr.LinePlot(x="date", y="rest score", title="Rest score by day (0-100)", y_title="rest score")
        prog_checkins = gr.Dataframe(label="My daily check-ins (newest first)", interactive=False, wrap=True)
        prog_history = gr.Dataframe(label="Workout history (newest first)", interactive=False, wrap=True)
        prog_targets = gr.Dataframe(label="Next week's targets (progression tool)", interactive=False, wrap=True)

    # ---------- Community ----------
    with gr.Column(visible=False) as comm_view:
        gr.HTML("<div class='h2'>Community workouts</div><div class='sub'>Workouts members chose to share, newest first. "
                "Save one to your workouts to use it in your own plans. Only the person who shared it can change the original.</div>")
        c_pending = gr.HTML("")
        c_pend_notes = gr.Textbox(label="Your tips for others (optional)", visible=False)
        with gr.Row(visible=False) as c_pending_row:
            c_yes = gr.Button("Yes, share it", variant="primary", elem_classes="big", scale=0, min_width=170)
            c_no = gr.Button("Keep it private", elem_classes="big", scale=0, min_width=170)
        c_note = gr.HTML("")
        c_filter = gr.Radio(list(FILTERS), value="All", label="Show", elem_classes="choice")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                c_feed = gr.HTML("")
            with gr.Column(scale=1):
                c_list = gr.Dropdown([], label="Open a workout", interactive=True)
                c_detail = gr.HTML("")
                c_save_btn = gr.Button("Save to my workouts", variant="primary", visible=False)
                with gr.Group(visible=False) as c_edit_box:
                    c_edit_ex = gr.Textbox(label="Exercises (one per line, e.g. push-up x 3x12)", lines=4)
                    c_edit_note = gr.Textbox(label="What did you change?", placeholder="e.g. fewer reps on the shoulder press")
                    c_edit_save = gr.Button("Save as a new version", variant="primary")
                c_edit_btn = gr.Button("Edit my workout (makes a new version)", visible=False)
        gr.HTML("<div class='h2' style='font-size:22px;margin-top:14px'>My saved workouts</div>"
                "<div class='sub'>Your private copies of other members' workouts. Edit them any way you like.</div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                c_my_list = gr.Dropdown([], label="Pick a saved workout", interactive=True)
                c_my_detail = gr.HTML("")
            with gr.Column(scale=1):
                c_my_ex = gr.Textbox(label="Exercises (one per line)", lines=4)
                c_my_notes = gr.Textbox(label="Your notes")
                c_my_save = gr.Button("Save my version", variant="primary")
        c_tech = gr.Checkbox(label="Behind the scenes (show the stored fields)", value=False)

    # ---------- Privacy ----------
    with gr.Column(visible=False) as priv_view:
        gr.HTML("<div class='h2'>Who can see what</div><div class='sub'>Your profile and memory are private. Your AI helpers "
                "work only for the person who is signed in.</div>")
        pv_spaces = gr.HTML("")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                pv_action = gr.Radio(PRIVACY_ACTIONS, label="Try it", elem_classes="choice")
            with gr.Column(scale=1):
                pv_result = gr.HTML("<div class='panel' style='color:#5B6B82'>Pick something to see what FitPlan allows.</div>")
                pv_log = gr.Textbox(label="Behind the scenes: what the access check logged", lines=3, interactive=False, visible=False)
        pv_rights = gr.HTML(rights_html())
        pv_tech = gr.Checkbox(label="Behind the scenes (show memory names and the access log)", value=False)
        pv_audit = gr.Dataframe(label="Access log (latest first)", interactive=False, visible=False)

    # ---------- My data ----------
    with gr.Column(visible=False) as data_view:
        gr.HTML("<div class='h2'>Where your data is saved</div><div class='sub'>Everything stays on this device. "
                "Pick a table to see exactly what is stored. You only ever see your own private rows.</div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                d_files = gr.HTML("")
                d_restart = gr.Button("Try a restart check", variant="primary")
            with gr.Column(scale=2):
                d_which = gr.Radio(DATA_TABLES, value="My account", label="Show me", elem_classes="choice")
                d_table = gr.Dataframe(interactive=False, wrap=True)
                d_tech_txt = gr.Textbox(label="Behind the scenes: file and query", lines=2, interactive=False, visible=False)
        d_tech = gr.Checkbox(label="Show technical details (full folder path, queries)", value=False)

    # ---------- Restart check ----------
    with gr.Column(visible=False) as restart_view:
        gr.HTML("<div class='h2'>Close FitPlan and open it again: nothing is lost</div><div class='sub'>This starts a brand-new "
                "program that opens only the saved files, then compares what it finds with what was there before.</div>")
        r_status = gr.HTML("")
        with gr.Row():
            r_go = gr.Button("Close and reopen FitPlan", variant="primary", elem_classes="big", scale=0, min_width=260)
            r_review = gr.Button("Review my waiting plan", elem_classes="big", scale=0, min_width=240, visible=False)
        r_table = gr.HTML("")
        r_tech = gr.Textbox(label="Behind the scenes", lines=6, interactive=False)

    VIEW_COLS = {"signin": signin_view, "signup": signup_view, "forgot": forgot_view, "reset": reset_view, "verify": verify_view, "profile": profile_view, "saved": saved_view, "home": home_view,
                 "community": comm_view, "privacy": priv_view, "data": data_view, "restart": restart_view,
                 "calendar": cal_view, "progress": prog_view}
    NAV = {"home": nav_dash, "calendar": nav_cal, "progress": nav_prog, "community": nav_comm, "privacy": nav_priv,
           "data": nav_data, "profile": nav_prof}

    def show(view, nav=None):
        """Switch screens. The menu shows inside the app, and on the Profile screen when opened from the menu."""
        out = {col: gr.update(visible=(v == view)) for v, col in VIEW_COLS.items()}
        out[app_nav] = gr.update(visible=nav if nav is not None else (view in NAV and view != "profile") or view == "restart")
        for v, b_ in NAV.items():
            out[b_] = gr.update(variant="primary" if (v == view or (v == "data" and view == "restart")) else "secondary")
        return out

    def wizard(step):
        return {step1: gr.update(visible=step == 1), step2: gr.update(visible=step == 2),
                step3: gr.update(visible=step == 3), p_steps: steps_html(step)}

    def profile_values(uid):
        p = get_profile(uid) or {}
        u = get_user(uid) or {}
        days = [d.strip() for d in (p.get("training_days") or "").split(",") if d.strip()]
        return {p_name: p.get("display_name") or u.get("name") or "", p_dob: p.get("dob") or None,
                p_sex: p.get("sex") or "Prefer not to say", p_units: "cm and kg",
                p_h: p.get("height_cm"), p_w: p.get("weight_kg"), p_goal: p.get("goal"),
                p_level: p.get("experience_level"), p_days: days, p_min: p.get("session_minutes") or 60,
                p_eq: p.get("equipment") or "Full gym", p_split: p.get("split") or "Let the coach decide",
                p_pref: p.get("exercise_preferences") or "", p_watch: "Yes" if p.get("has_watch") else "No",
                p_consent: bool(p.get("consent_llm")), p_share: bool(p.get("share_suggestions", 1)),
                p_time: p.get("workout_time") or DEFAULT_TIME, p_tz: p.get("timezone") or DEFAULT_TZ}

    def home_page(uid):
        return greet_html(uid)

    def fresh_dash():
        return {"feed": [], "trace": "", "report": {}, "plan": "", "status": "", "share": None, "reply": "",
                "feedback": "", "checker": ("ready", "Waiting for your request"),
                "coach": ("ready", "Waiting for your request"), "handed": False,
                "co": ("ready", "Waiting for your message", ""), "order": None, "qa": None, "chat": [], "reply_done": False}

    def render(d, uid, show_tech):
        paused_plan = d.get("status") == "pending" and d.get("plan")
        reply = gr.update(value="", visible=False)                      # replies are chat bubbles now
        bubbles = list(d.get("chat") or [])
        if d.get("reply") and not d.get("reply_done"):
            bubbles.append({"role": "assistant", "content": d["reply"]})
        waiting = d.get("status") == "needs_dates"
        return {team: team_html(d["checker"][0], d["coach"][0], d["checker"][1], d["coach"][1], d["handed"],
                                d.get("co"), d.get("order"), d.get("qa")),
                feed_box: feed_html(d["feed"], show_tech), report_box: report_html(d["report"]),
                plan_box: plan_html(d["plan"], d["status"], d.get("feedback", ""), d.get("dates", "")), reply_box: reply,
                decide_row: gr.update(visible=bool(paused_plan)), changes_row: gr.update(visible=False),
                share_box: share_html(d["share"]), share_row: gr.update(visible=bool(d["share"])),
                home_html: greet_html(uid), dash: d, sample_row: gr.update(visible=not has_history(uid)), chat: bubbles,
                ask: gr.update(placeholder="Type the dates, e.g. from 7 Dec for one week" if waiting else "Ask your coach…"),
                **dash_extras(uid)}

    def dash_extras(uid):
        """The live date line and the calendar status (top of the Dashboard)."""
        if not uid:
            return {}
        n, c = now_for(uid), cal_connection(uid)
        names = {"google": "Google Calendar (live)", "email": "Email invites", "link": "Calendar link"}
        cal = (f"<b style='color:#166534'>&#9679; {names[c['kind']]}</b>" if c else "<b style='color:#475569'>Not connected</b>")
        line = (f"<div class='status'><span>&#128344; Today: <b>{n:%a} {n.day} {n:%b %Y} · {n:%I:%M %p}</b> · "
                f"{esc(user_tz(uid).replace('_', ' '))} <i>from your device</i></span><span>&#128197; Calendar: {cal}</span></div>")
        with db() as conn:
            row = conn.execute("SELECT email, email_verified, cal_prompted FROM users WHERE user_id=?", (uid,)).fetchone()
        ask_now = bool(row) and not c and not row["cal_prompted"] and EMAIL_READY
        prompt = ("<div><b>&#128197; Put your workouts in your calendar?</b><div style='color:#5B6B82;font-size:14px'>"
                  f"We'll send each workout as a calendar invite to <b>{esc(row['email'])}</b>. You can change or stop it in "
                  "My calendar.</div></div>") if ask_now else ""
        return {dash_status: line, dash_cal_btn: gr.update(value="Calendar settings" if c else "Connect a calendar"),
                dash_cal_prompt: gr.update(visible=ask_now), dash_cal_prompt_html: prompt}

    def add(d, text, who, kind="done", tech_=""):
        d["feed"] = [f for f in d["feed"] if f["kind"] != "now"]     # a finished step replaces its "working" line
        d["feed"].append({"text": text, "who": who, "kind": kind, "tech": tech_})

    def stream_graph(uid, tid, payload, d, show_tech):
        cfg = {"configurable": {"thread_id": tid}}
        it = iter(app.stream(payload, cfg, stream_mode=["updates", "debug"]))
        while True:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    chunk = next(it)
                except StopIteration:
                    chunk = None
                except Exception as e:
                    print(f"ERROR: {e}")
                    chunk = "error"
            log = buf.getvalue()
            d["trace"] += log
            server_log(log, f"[{uid} {tid}] ")
            if chunk == "error":
                add(d, "Something went wrong. Please try again.", "FitPlan", "stop", log.strip()[-200:])
                yield render(d, uid, show_tech)
                return
            if chunk is None:
                break
            mode, chunk = chunk
            if mode == "debug":
                if chunk["type"] != "task":
                    continue
                name = chunk["payload"].get("name")
                if name == "coordinator":
                    first = d.get("order") is None
                    d["co"] = ("working", "Reading your message and deciding who does what" if first
                               else "Checking the work that just came back", d["co"][2])
                elif name == "coach_answer":
                    d["qa"] = ("working", "Answering your question")
                    add(d, "Coach is answering your question", "Coach", "now", "task started: coach_answer")
                elif name == "progress_analyst":
                    d["checker"] = ("working", "Reading your workouts, rest score and every lift")
                    d["coach"] = ("waiting", "Waiting for the progress report")
                    add(d, "Progress Checker is reviewing your last 4 weeks", "Progress Checker", "now", "task started: progress_analyst")
                elif name in ("planner", "tools", "revise"):
                    if d["coach"][0] != "working":
                        d["coach"] = ("working", "Choosing this week's weights from the report")
                        add(d, "Plan Coach is building your week", "Plan Coach", "now", f"task started: {name}")
                else:
                    continue
                yield render(d, uid, show_tech)
                continue
            for node, upd in chunk.items():
                last_log = " | ".join(l.strip() for l in log.splitlines() if l.strip())[:300]
                if node == "__interrupt__":
                    p = upd[0].value
                    if p["kind"] == "plan":
                        d["plan"], d["status"] = p["plan"], "pending"
                        d["dates"] = p.get("dates") or d.get("dates", "")
                        d["report"] = p.get("report") or d["report"]
                        d["coach"] = ("done", "Plan ready for you to review")
                        add(d, "Plan ready. Waiting for your OK before saving", "You", "wait", "interrupt() at human_approval")
                    else:
                        d["share"] = p["record"]
                        add(d, "Waiting for your OK before sharing a workout", "You", "wait", "interrupt() at approve_share")
                    continue
                upd = upd or {}
                text, who = STEP_WORDS.get(node, (node, ""))
                if node == "planner":
                    msgs = upd.get("messages") or []
                    calls = [c["name"] for m in msgs if isinstance(m, AIMessage) for c in (m.tool_calls or [])]
                    if calls:
                        nice = {"get_progression_targets": "your weight targets", "search_exercises": "exercises that fit",
                                "search_library": "the community library"}
                        text = "Looking up " + ", ".join(nice.get(c, c) for c in dict.fromkeys(calls))
                    elif upd.get("plan_issues"):
                        text = "Safety check found a problem, fixing it"
                    elif upd.get("plan"):
                        text = "Plan written and safety-checked: fits your days, time and weight targets"
                if node == "tools":
                    continue
                if node == "coordinator":                    # Agent 3: assignments, report-backs and hand-offs
                    lg, nxt = upd.get("coordinator_log") or [], upd.get("next_step")
                    ev = next((e for e in reversed(lg) if e["event"] in ("assign", "report_back")), None)
                    if ev and ev["event"] == "assign":
                        d["order"] = list(ev["steps"])
                        if "planner" in ev["steps"] and d.get("plan_dates") and not d.get("confirmed"):
                            d["confirmed"] = True
                            d["chat"].append({"role": "assistant", "content": confirm_dates_text(
                                *d["plan_dates"], date.fromisoformat(d.get("today") or today_for(uid).isoformat()))})
                        if "coach_answer" in ev["steps"]:
                            d["qa"] = ("waiting", "Waiting for the Coordinator")
                        d["co"] = ("watching", "Sending this to the " + ", then the ".join(AGENTS.get(x, x) for x in ev["steps"]),
                                   ev["why"])
                        add(d, "Coordinator assigned the work: " + ", then ".join(AGENTS.get(x, x) for x in ev["steps"]),
                            "Coordinator", "done", f"[coordinator] {ev['by']}: {ev['why']}")
                    elif ev:
                        add(d, ev["note"].replace(" reported back", " reported back to the Coordinator"), "Coordinator", "done",
                            f"[coordinator] report back from {ev['from']} -> next: {nxt}")
                    if nxt == "planner" and d["report"] and not d["handed"]:
                        d["handed"] = True
                        add(d, "Coordinator handed the progress report to the Plan Coach", "Hand-off", "done",
                            f"[handoff] coordinator: progress_analyst -> planner : ProgressReport v1 "
                            f"({len(d['report'].get('findings', []))} findings)")
                    if ev and ev["event"] == "report_back":
                        d["co"] = ("watching", f"Got the result. Next: {AGENTS.get(nxt, nxt)}", d["co"][2])
                    if nxt in ("finalize", "human_approval"):
                        d["co"] = ("done", "All jobs finished. Waiting for your OK" if nxt == "human_approval"
                                   else "All jobs finished. Result sent to you", d["co"][2])
                    if upd.get("status") == "needs_dates":
                        d["co"] = ("done", "Asked you which dates to plan", d["co"][2])
                        d["status"] = "needs_dates"
                        d["pending"] = d.get("pending_base") or d.get("asked")
                    if upd.get("reply"):
                        d["reply"] = upd["reply"]
                    if upd.get("status") == "reviewed":
                        d["coach"] = ("ready", "Not needed this time")
                    continue
                if node == "understand_request":
                    d["plan_dates"] = (upd["plan_start"], upd["plan_end"]) if upd.get("plan_start") else None
                    d["offer"] = upd.get("plan_offer") or {}
                    if d["plan_dates"]:
                        d["dates"] = range_label(*d["plan_dates"])
                if node == "progress_analyst":
                    d["report"] = upd.get("progress_report") or {}
                    d["checker"] = ("done", "Report finished and sent to the Coordinator")
                    add(d, text, who, "done", last_log)
                    if upd.get("share_rid"):
                        add(d, "Suggested one of your steady workouts for the community (you decide later)",
                            "Progress Checker", "done", f"propose_share -> {upd['share_rid']} pending")
                    continue
                if node in ("safety_response", "acknowledge", "coach_answer"):
                    d["reply"] = upd.get("reply", "")
                    if node == "coach_answer":
                        d["qa"] = ("done", "Answered your question. Reported back to the Coordinator")
                    else:
                        d["checker"], d["coach"] = ("ready", "Not needed this time"), ("ready", "Not needed this time")
                if node == "starter_setup":
                    d["report"] = upd.get("progress_report") or {}
                if node == "save_plan":
                    d["status"] = "saved"
                if node == "not_saved":
                    d["status"] = "not_saved"
                if node in ("save_plan", "not_saved"):
                    d["co"] = ("done", "All jobs finished. Your decision is recorded", d["co"][2])
                if node == "revise":
                    d["coach"] = ("working", "Reworking the plan with your request")
                if node == "approve_share":
                    d["share"] = None
                    res = upd.get("share_status")
                    text = ("Shared your workout with the community" if res == "approved"
                            else "Kept your workout private. Nothing was shared")
                add(d, text, who, "done", last_log or f"[{node}]")
            yield render(d, uid, show_tech)
        if d.get("reply") and not d.get("reply_done"):
            d["chat"].append({"role": "assistant", "content": d["reply"]})
            d["reply_done"] = True
        yield render(d, uid, show_tech)

    def on_ask(msg_, uid, show_tech, dates=None, prev=None):
        msg_ = (msg_ or "").strip()
        if not msg_:
            return
        tid = f"ui-{uuid.uuid4().hex[:6]}"
        d = fresh_dash()
        d["chat"] = list((prev or {}).get("chat") or []) + [{"role": "user", "content": msg_}]
        today = today_for(uid)
        d["today"] = today.isoformat()
        request, extra, base = msg_, {}, msg_
        if prev and prev.get("status") == "needs_dates" and prev.get("pending"):
            base = prev["pending"]                                     # this message answers "which dates?"
            if is_yes(msg_) and prev.get("offer"):
                request, extra = base, {"plan_start": prev["offer"]["start"], "plan_end": prev["offer"]["end"]}
            else:
                request, extra = follow_up_request(base, msg_), {"date_answer": msg_}
        d["asked"], d["pending_base"] = request, base
        add(d, f"You asked: \u201c{request}\u201d", "You", "done", f"thread_id={tid}")
        yield {**render(d, uid, show_tech), thread: tid, ask: ""}
        payload = {"session_user": uid, "athlete_id": uid, "request": request, "revisions": 0, "plan_start": "", "plan_end": "",
                   "date_answer": "", "today": today.isoformat(), **extra}
        if dates:                                    # dates given directly by the app
            payload.update(plan_start=dates[0], plan_end=dates[1])
        for out in stream_graph(uid, tid, payload, d, show_tech):
            yield out

    def on_decide(approved, feedback, uid, tid, d, show_tech):
        if not tid or not d:
            return
        d["feedback"] = feedback if (not approved and feedback) else d.get("feedback", "")
        add(d, "You approved the plan" if approved else (f"You asked for changes: {feedback}" if feedback else "You chose not to save"),
            "You", "done", f"Command(resume=approved={approved})")
        if not approved and feedback:
            d["plan"], d["status"] = "", ""
            d["coach"] = ("working", "Reworking the plan with your request")
        yield render(d, uid, show_tech)
        for out in stream_graph(uid, tid, Command(resume={"approved": approved, "feedback": feedback or ""}), d, show_tech):
            yield out

    def on_share(yes, uid, tid, d, show_tech):
        if not tid or not d:
            return
        for out in stream_graph(uid, tid, Command(resume={"approved": yes}), d, show_tech):
            yield out

    def go_dashboard(uid):
        d = fresh_dash()
        return {**show("home"), **render(d, uid, False), other_page: gr.update(visible=False), top: topbar(uid)}

    def go_dashboard_resume(uid, tid):
        """Back to the dashboard. If a plan is still waiting for approval, it is reloaded from the checkpoint file."""
        d = fresh_dash()
        if tid:
            st = app.get_state({"configurable": {"thread_id": tid}})
            if st.next and st.values.get("athlete_id") == uid:
                v = st.values
                d.update(report=v.get("progress_report") or {}, plan=v.get("plan", ""), handed=True,
                         dates=range_label(v["plan_start"], v["plan_end"]) if v.get("plan_start") else "",
                         status="pending" if "human_approval" in st.next else v.get("status", ""),
                         checker=("done", "Report finished and handed over"), coach=("done", "Plan ready for you to review"))
                if "approve_share" in st.next and v.get("share_rid"):
                    d["share"] = gateway._get(v["share_rid"])
                add(d, "Reloaded your conversation from the saved file", "FitPlan", "done", f"app.get_state(thread_id={tid})")
        return {**show("home"), **render(d, uid, False), top: topbar(uid)}

    # --- sign in ---
    def verify_screen(uid, note=""):
        u = get_user(uid) or {}
        return {**show("verify"), pending: uid, vf_code: "", vf_msg: note,
                vf_head: ("<div class='h2'>Check your Gmail</div><div class='sub'>We sent a 6-digit code to "
                          f"<b>{esc(u.get('email', ''))}</b>. It works once, for {CODE_MINUTES} minutes. "
                          "Not there? Check the spam folder.</div>")}

    def send_code_note(uid):
        ok, m = send_email_code(uid)
        return box("okbox" if ok else "errbox", esc(m))

    def on_signin(u, p, tz=""):
        ok, msg, uid = login(u, p)
        if not ok:
            return {si_msg: box("errbox", esc(msg))}
        set_user_tz(uid, tz)                        # live date and time come from the member's own device
        if needs_email_check(uid):                  # the email isn't confirmed yet: send a code first
            return {si_msg: "", si_pw: "", **verify_screen(uid, send_code_note(uid))}
        return enter_app(uid)

    def on_verify(uid, code, tz=""):
        if uid:
            set_user_tz(uid, tz)
        if not uid:
            return {**show("signin"), si_msg: box("errbox", "Please sign in again.")}
        ok, msg = verify_email_code(uid, code)
        if not ok:
            return {vf_msg: box("errbox", esc(msg)), vf_code: ""}
        return {**enter_app(uid, "Email verified &#10003;. "), pending: None, vf_code: "", vf_msg: ""}

    def enter_app(uid, note=""):
        out = {user: uid, si_msg: "", si_pw: "", top: topbar(uid)}
        if get_profile(uid):
            with contextlib.redirect_stdout(io.StringIO()):
                sync_profile(uid)
        if get_profile(uid):
            return {**out, **go_dashboard(uid)}
        return {**out, **show("profile"), **wizard(1), **profile_values(uid),
                p_msg: box("okbox", note + "Now tell us about your training.") if note else ""}

    # --- create account ---
    def on_signup(name, email, pw, pw2, agree):
        ok, msg, uid = create_account(name, email, pw, pw2, agree)
        if not ok:
            return {su_msg: box("errbox", esc(msg))}
        email = email.strip().lower()
        if EMAIL_READY:                             # confirm the email with a 6-digit code
            return {**verify_screen(uid, send_code_note(uid)), su_msg: "", su_pw: "", su_pw2: "", si_user: email}
        welcome_email(name.strip(), email)
        sent = f" We sent a confirmation email to <b>{esc(email)}</b>." if EMAIL_READY else ""
        return {**show("signin"), su_msg: "", su_pw: "", su_pw2: "", si_pw: "", si_msg: "", si_user: email,
                si_note: box("okbox", f"Account created for <b>{esc(email)}</b>.{sent} Sign in to continue.")}

    # --- forgot / reset password ---
    def on_forgot(email, request: gr.Request):
        ok, msg = request_password_reset(email, request)
        return {fp_msg: box("okbox" if ok else "errbox", esc(msg))}

    def open_reset(token):
        uid, err = check_reset_token(token)
        if not uid:
            return {**show("signin"), si_note: box("errbox", esc(err)), reset_token: ""}
        tok = token.split("reset=", 1)[1].split("&")[0] if "reset=" in token else token.strip()
        return {**show("reset"), reset_token: tok, rs_msg: "", rs_pw: "", rs_pw2: "",
                rs_head: f"<div class='h2'>Choose a new password</div><div class='sub'>For {esc(member_name(uid))}'s account. "
                         "Use at least 8 characters with a letter and a number.</div>"}

    def on_reset(token, pw, pw2):
        ok, msg = reset_password(token, pw, pw2)
        if not ok:
            return {rs_msg: box("errbox", esc(msg))}
        return {**show("signin"), reset_token: "", rs_pw: "", rs_pw2: "", si_pw: "", si_msg: "",
                si_note: box("okbox", esc(msg) + " We also emailed you to confirm the change.")}

    def on_load(request: gr.Request):
        token = dict(request.query_params).get("reset") if request else None
        return open_reset(token) if token else {si_note: gr.update()}

    # --- profile wizard ---
    def check_step1(name, dob, units, h, w):
        age = calc_age(dob)
        if not (name or "").strip():
            return "Please enter a profile name."
        if age is None:
            return "Please enter your date of birth."
        if age < MIN_AGE:
            return f"FitPlan is for members aged {MIN_AGE} and over."
        try:
            hh, ww = to_metric(units, h, w)
        except (TypeError, ValueError):
            return "Please enter your height and weight as numbers."
        if not (120 <= hh <= 230) or not (30 <= ww <= 300):
            return "Height should be 120-230 cm (4-7.5 ft) and weight 30-300 kg (66-660 lb)."
        return ""

    def on_next1(name, dob, units, h, w):
        err = check_step1(name, dob, units, h, w)
        return {p_msg: box("errbox", err)} if err else {p_msg: "", **wizard(2)}

    def on_next2(goal, level, days, *summary_args):
        err = ("Please pick your main goal." if not goal else "Please tell us how experienced you are." if not level
               else "Please pick at least one training day." if not days else "")
        if err:
            return {p_msg: box("errbox", err)}
        return {p_msg: "", **wizard(3), p_summary: summary_html(*summary_args)}

    def on_save(uid, name, dob, sex, units, h, w, goal, level, days, minutes, eq, split, pref, watch, consent, share,
                wtime, tz):
        ok, msg = save_profile(uid, name, dob, sex, units, h, w, goal, level, days, minutes, eq, split,
                               pref, watch, consent, share, wtime, tz)
        if not ok:
            return {p_msg: box("errbox", esc(msg))}
        with contextlib.redirect_stdout(io.StringIO()):
            sync_profile(uid)
        calendar_sync_later(uid)                 # a new workout time moves the Google Calendar events too
        done = (f"<div class='done'><div class='tick'>&#10003;</div><div class='h2'>Your profile is saved, {esc(name)}</div>"
                f"<div class='sub'>Your AI team now knows your goal, your {len(days)} training days and your equipment. "
                f"It was saved to <b>fitplan_users.db</b> in your FitPlan folder.</div></div>")
        return {**show("saved"), saved_html: done, p_msg: "", top: topbar(uid)}

    def on_age(dob):
        a = calc_age(dob)
        return f"<div class='sub' style='font-size:13px'>{'Age: <b>' + str(a) + '</b>' if a is not None else 'Your age is worked out for you.'}</div>"

    def on_units(u):
        imperial = u == "ft and lb"
        return {p_h: gr.update(label="Height (ft)" if imperial else "Height (cm)"),
                p_w: gr.update(label="Weight (lb)" if imperial else "Weight (kg)")}

    # ---------------- wiring ----------------
    ALL = list(VIEW_COLS.values()) + [user, top, si_note, si_user, si_pw, si_msg, su_msg, su_pw, su_pw2,
                                      pending, vf_head, vf_code, vf_msg, p_time, p_tz,
                                      cal_g_connect, cal_g_url, cal_timer, chat, dash_status, dash_cal_btn, dash_cal_prompt,
                                      dash_cal_prompt_html, cal_conn_bar, cal_conn_open, cal_conn_sync, cal_conn_off, cal_chooser,
                                      cal_way, cal_way_info, cal_email_row, cal_email, cal_link_row, cal_google_row, cal_link_box,
                                      cal_show_prev, cal_prev_btn, cal_prev_col, cal_prev_head, cal_prev, cal_strip, cal_strip_css, cal_save, cal_head,
                                      fp_email, fp_msg, reset_token, rs_head, rs_pw, rs_pw2, rs_msg,
                                      step1, step2, step3, p_steps, p_msg, p_summary, saved_html, home_html,
                                      p_name, p_dob, p_sex, p_units, p_h, p_w, p_goal, p_level, p_days, p_min,
                                      p_eq, p_split, p_pref, p_watch, p_consent, p_share,
                                      dash, thread, ask, team, reply_box, feed_box, report_box, plan_box,
                                      decide_row, changes_row, fb, share_box, share_row, other_page,
                                      app_nav, nav_dash, nav_comm, nav_priv, nav_data, nav_cal, nav_prog, nav_prof, sample_row,
                                      cal_rid, cal_plan, cal_week, cal_day, cal_day_box, cal_day_head, cal_items, cal_sleep,
                                      cal_sore, cal_rpe, cal_watch_row, cal_rhr, cal_hrv, cal_msg, cal_result, cal_share_box,
                                      cal_share_head, cal_sh_title, cal_sh_ex, cal_sh_notes, cal_sh_manual,
                                      prog_tiles, prog_sample_row, prog_e1rm, prog_vol, prog_ready, prog_checkins, prog_history,
                                      prog_targets, c_pend_notes, c_feed, c_save_btn, c_my_list, c_my_detail, c_my_ex, c_my_notes,
                                      c_pending, c_pending_row, c_note, c_filter, c_list, c_detail, c_edit_box, c_edit_ex,
                                      c_edit_note, c_edit_btn, pv_spaces, pv_action, pv_result, pv_log, pv_audit,
                                      d_files, d_which, d_table, d_tech_txt, r_status, r_review, r_table, r_tech]

    for ev in [si_btn.click, si_user.submit, si_pw.submit]:
        ev(on_signin, [si_user, si_pw, tz_box], ALL, js=TZ_JS3)
    for ev in [vf_btn.click, vf_code.submit]:
        ev(on_verify, [pending, vf_code, tz_box], ALL, js=TZ_JS3)
    vf_resend.click(lambda uid: {vf_msg: send_code_note(uid) if uid else box("errbox", "Please sign in again.")}, pending, ALL)
    vf_back.click(lambda: {**show("signin"), pending: None, vf_msg: "", si_note: ""}, None, ALL)
    su_in = [su_name, su_email, su_pw, su_pw2, su_agree]
    for ev in [su_btn.click, su_name.submit, su_email.submit, su_pw.submit, su_pw2.submit]:
        ev(on_signup, su_in, ALL)
    su_pw.change(rules_html, [su_pw, su_pw2], su_rules)
    su_pw2.change(rules_html, [su_pw, su_pw2], su_rules)
    si_eye.click(None, None, None, js=eye_js(["si_pw"], "#si_eye"))
    su_eye.click(None, None, None, js=eye_js(["su_pw", "su_pw2"], ".su-eye"))
    su_eye2.click(None, None, None, js=eye_js(["su_pw", "su_pw2"], ".su-eye"))
    go_signup.click(lambda: {**show("signup"), si_msg: ""}, None, ALL)
    go_signin.click(lambda: {**show("signin"), su_msg: ""}, None, ALL)
    go_forgot.click(lambda u: {**show("forgot"), fp_msg: "", fp_email: u if "@" in (u or "") else ""}, si_user, ALL)
    for ev in [fp_btn.click, fp_email.submit]:
        ev(on_forgot, fp_email, ALL)
    for ev in [fp_paste_btn.click, fp_paste.submit]:
        ev(open_reset, fp_paste, ALL)
    for b_ in [fp_back, rs_back]:
        b_.click(lambda: {**show("signin"), fp_msg: "", rs_msg: ""}, None, ALL)
    rs_pw.change(rules_html, [rs_pw, rs_pw2], rs_rules)
    rs_pw2.change(rules_html, [rs_pw, rs_pw2], rs_rules)
    rs_eye.click(None, None, None, js=eye_js(["rs_pw", "rs_pw2"], ".rs-eye"))
    rs_eye2.click(None, None, None, js=eye_js(["rs_pw", "rs_pw2"], ".rs-eye"))
    for ev in [rs_btn.click, rs_pw.submit, rs_pw2.submit]:
        ev(on_reset, [reset_token, rs_pw, rs_pw2], ALL)
    demo.load(on_load, None, ALL)

    s1_in = [p_name, p_dob, p_units, p_h, p_w]
    for ev in [p_next1.click, p_name.submit, p_h.submit, p_w.submit]:
        ev(on_next1, s1_in, ALL)
    s2_in = [p_goal, p_level, p_days, p_name, p_dob, p_goal, p_level, p_days, p_min, p_eq, p_split]
    for ev in [p_next2.click, p_pref.submit]:
        ev(on_next2, s2_in, ALL)
    p_back2.click(lambda: {**wizard(1), p_msg: ""}, None, ALL)
    p_back3.click(lambda: {**wizard(2), p_msg: ""}, None, ALL)
    p_dob.change(on_age, p_dob, p_age)
    p_units.change(on_units, p_units, [p_h, p_w])
    save_in = [user, p_name, p_dob, p_sex, p_units, p_h, p_w, p_goal, p_level, p_days, p_min, p_eq, p_split,
               p_pref, p_watch, p_consent, p_share, p_time, p_tz]
    p_save.click(on_save, save_in, ALL)
    edit_profile.click(lambda uid: {**show("profile"), **wizard(1), **profile_values(uid)}, user, ALL)
    go_home.click(go_dashboard, user, ALL)
    logout.click(lambda: {**show("signin"), user: None, top: topbar(), si_pw: "", si_msg: "", si_note: "",
                          dash: {}, thread: ""}, None, ALL)
    for ev in [ask.submit, ask_btn.click]:
        ev(lambda m, uid, t, d: (yield from on_ask(m, uid, t, prev=d)), [ask, user, tech, dash], ALL)
    ex1.click(lambda uid, t, d: (yield from on_ask("Plan from tomorrow for 1 week", uid, t, prev=d)), [user, tech, dash], ALL)
    ex2.click(lambda uid, t, d: (yield from on_ask("Plan the next 2 weeks", uid, t, prev=d)), [user, tech, dash], ALL)

    ex3.click(lambda uid, t, d: (yield from on_ask("How am I progressing?", uid, t, prev=d)), [user, tech, dash], ALL)
    ex4.click(lambda uid, t, d: (yield from on_ask("Can you give me a simple meal plan for my goal?", uid, t, prev=d)), [user, tech, dash], ALL)
    new_chat.click(lambda uid: render(fresh_dash(), uid, False) | {thread: ""}, user, ALL)
    tech.change(lambda d, t: feed_html((d or {}).get("feed", []), t), [dash, tech], feed_box)
    approve_btn.click(lambda uid, tid, d, t: (yield from on_decide(True, "", uid, tid, d, t)), [user, thread, dash, tech], ALL)
    nosave_btn.click(lambda uid, tid, d, t: (yield from on_decide(False, "", uid, tid, d, t)), [user, thread, dash, tech], ALL)
    changes_btn.click(lambda: {changes_row: gr.update(visible=True)}, None, ALL)
    for ev in [fb.submit, fb_btn.click]:
        ev(lambda f, uid, tid, d, t: (yield from on_decide(False, (f or "").strip() or "Please adjust the plan", uid, tid, d, t)),
           [fb, user, thread, dash, tech], ALL)
    share_yes.click(lambda uid, tid, d, t: (yield from on_share(True, uid, tid, d, t)), [user, thread, dash, tech], ALL)
    share_no.click(lambda uid, tid, d, t: (yield from on_share(False, uid, tid, d, t)), [user, thread, dash, tech], ALL)
    nav_dash.click(go_dashboard_resume, [user, thread], ALL)

    def logged(uid, fn, *a, **k):
        """Run fn with its printed steps captured, then copy them to the server log."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = fn(*a, **k)
        server_log(buf.getvalue(), f"[{uid}] ")
        return out

    # ----- Community -----
    def community_page(uid, filt, key, tech_, note="", my_key=None):
        logged(uid, gateway.review_library)                  # the member always sees up-to-date statuses
        choices = community_choices(uid, filt)
        keys = [k for _, k in choices]
        key = key if key in keys else (keys[0] if keys else None)
        rec = next((r for r in gateway.library_all(("member", uid)) if record_key(r) == key), None)
        mine = bool(rec and rec["author"] == uid and rec["status"] in ("approved", "outdated"))
        can_save = bool(rec and rec["author"] != uid and rec["status"] == "approved" and not rec.get("superseded_by"))
        pend = pending_for(uid)
        mine_choices = copy_choices(uid)
        mkeys = [k for _, k in mine_choices]
        my_key = my_key if my_key in mkeys else (mkeys[0] if mkeys else None)
        my = next((c for c in list_copies(uid) if c["record_id"] == my_key), None)
        return {**show("community"), c_pending: share_html(pend) if pend else "", c_pending_row: gr.update(visible=bool(pend)),
                c_pend_notes: gr.update(visible=bool(pend), value=""),
                c_note: note, c_feed: community_feed_html(uid, filt), c_list: gr.update(choices=choices, value=key),
                c_detail: record_html(uid, key, tech_), c_save_btn: gr.update(visible=can_save),
                c_edit_btn: gr.update(visible=mine), c_edit_box: gr.update(visible=False),
                c_my_list: gr.update(choices=mine_choices, value=my_key), c_my_detail: copy_html(uid, my_key),
                c_my_ex: "\n".join(my["exercises"]) if my else "", c_my_notes: (my or {}).get("my_notes", "")}

    def community_decide(uid, yes, filt, key, tech_, notes):
        pend = pending_for(uid)
        if not pend:
            return community_page(uid, filt, key, tech_)
        res = logged(uid, gateway.library_decide, ("member", uid), pend["record_id"], yes, {"notes": (notes or "").strip()})
        note = box("okbox", f"Shared. &ldquo;{esc(pend['title'])}&rdquo; is now at the top of the community feed. Only you can change it."
                   if res == "approved" else "Kept private. Nothing was shared.")
        return community_page(uid, filt, record_key(pend) if res == "approved" else key, tech_, note)

    def community_open_edit(uid, key):
        rec = next((r for r in gateway.library_all(("member", uid)) if record_key(r) == key), None)
        return {c_edit_box: gr.update(visible=True), c_edit_ex: "\n".join(rec["exercises"]) if rec else "", c_edit_note: ""}

    def community_save_edit(uid, key, ex_text, note, filt, tech_):
        rec = next((r for r in gateway.library_all(("member", uid)) if record_key(r) == key), None)
        exs = [l.strip() for l in (ex_text or "").splitlines() if l.strip()]
        if not rec or not exs:
            return {c_note: box("errbox", "Please list at least one exercise.")}
        try:
            v = logged(uid, gateway.library_update, ("member", uid), rec["record_id"], {"exercises": exs},
                       (note or "updated by the author").strip())
        except AccessDenied:
            return {c_note: box("errbox", "Only the person who shared this workout can change it.")}
        return community_page(uid, filt, f"{rec['record_id']}-v{v}", tech_,
                              box("okbox", f"Saved as version {v}. The old version is kept in the history and no longer used by AI plans."))

    def community_save_copy(uid, key, filt, tech_):
        rec = next((r for r in gateway.library_all(("member", uid)) if record_key(r) == key), None)
        if not rec:
            return {c_note: box("errbox", "Pick a workout first.")}
        msg_ = logged(uid, save_copy, uid, rec["record_id"])
        return community_page(uid, filt, key, tech_, box("okbox" if msg_.startswith("Saved") else "errbox", esc(msg_)), rec["record_id"])

    def community_update_copy(uid, my_key, ex_text, notes, filt, key, tech_):
        if not my_key:
            return {c_note: box("errbox", "Save a workout from the community first.")}
        msg_ = logged(uid, update_copy, uid, my_key, ex_text, notes)
        return community_page(uid, filt, key, tech_, box("okbox" if msg_.startswith("Saved") else "errbox", esc(msg_)), my_key)

    nav_comm.click(lambda uid, t: community_page(uid, "All", None, t), [user, c_tech], ALL)
    c_filter.change(lambda uid, f, t: community_page(uid, f, None, t), [user, c_filter, c_tech], ALL)
    c_list.change(lambda uid, f, k, t, mk: community_page(uid, f, k, t, "", mk), [user, c_filter, c_list, c_tech, c_my_list], ALL)
    c_tech.change(lambda uid, k, t: record_html(uid, k, t), [user, c_list, c_tech], c_detail)
    c_yes.click(lambda uid, f, k, t, n: community_decide(uid, True, f, k, t, n), [user, c_filter, c_list, c_tech, c_pend_notes], ALL)
    c_no.click(lambda uid, f, k, t, n: community_decide(uid, False, f, k, t, n), [user, c_filter, c_list, c_tech, c_pend_notes], ALL)
    c_edit_btn.click(community_open_edit, [user, c_list], ALL)
    c_edit_save.click(community_save_edit, [user, c_list, c_edit_ex, c_edit_note, c_filter, c_tech], ALL)
    c_save_btn.click(community_save_copy, [user, c_list, c_filter, c_tech], ALL)
    c_my_list.change(lambda uid, f, k, t, mk: community_page(uid, f, k, t, "", mk), [user, c_filter, c_list, c_tech, c_my_list], ALL)
    c_my_save.click(community_update_copy, [user, c_my_list, c_my_ex, c_my_notes, c_filter, c_list, c_tech], ALL)

    # ----- My calendar -----
    def conn_parts(uid, open_=None):
        """The small calendar bar: which calendar is connected, and the chooser."""
        c = cal_connection(uid)
        u = get_user(uid) or {}
        icon_ok = "background:#DCFCE7;color:#166534"
        if not c:
            title, sub, icon = ("Put your workouts in your calendar", "Pick one way: email invites (easiest), a calendar link"
                                + (", or Google Calendar." if CAL_READY else "."), "background:#EFF6FF;color:#2563EB")
        elif c["kind"] == "email":
            title, sub, icon = ("Calendar by email", f"Invites go to {esc(c['email'])}. Changes update the same events"
                                + (f" · last sent {c['last_sync'][11:16]}" if c.get("last_sync") else ""), icon_ok)
        elif c["kind"] == "link":
            title, sub, icon = ("Calendar link", "Your calendar app checks the link for changes by itself"
                                + (f" · last read {c['last_sync'][5:16].replace('T', ' ')}" if c.get("last_sync") else ""), icon_ok)
        else:
            title, sub, icon = ("Google Calendar", "Live: changes appear in seconds"
                                + (f" · synced {c['last_sync'][11:16]}" if c.get("last_sync") else ""), icon_ok)
        bar = (f"<div class='gbar {'on' if c else ''}'><div class='gic' style='{icon}'>&#128197;</div><div style='flex:1;min-width:0'>"
               f"<div class='gt'>{title} <span class='cpill {'ok' if c else ''}'>{'&#9679; Connected' if c else 'Not connected'}</span>"
               f"</div><div class='gs'>{sub}</div></div></div>")
        out = {cal_conn_bar: bar, cal_conn_open: gr.update(value="Change" if c else "Connect a calendar",
                                                             variant="secondary" if c else "primary"),
               cal_conn_off: gr.update(visible=bool(c)), cal_conn_sync: gr.update(visible=bool(c and c["kind"] in ("email", "google"))),
               cal_email: (c or {}).get("email") or u.get("email") or "", cal_link_box: link_html(uid)}
        if open_ is not None:
            out[cal_chooser] = gr.update(visible=open_)
            if open_ and CAL_READY and not google_link(uid):
                out[cal_g_url] = google_signin_url(uid, base_url() + "/google/callback")
        return out

    def link_html(uid):
        c = cal_connection(uid)
        if not c or c["kind"] != "link":
            return ""
        url = f"{base_url()}/cal/{c['feed_token']}.ics"
        web = "webcal://" + url.split("://", 1)[1]
        g = "https://calendar.google.com/calendar/r?cid=" + urllib.parse.quote(web, safe="")
        return (f"<div class='panel'><b>Your private calendar link</b><div class='mono' style='overflow-wrap:anywhere;margin:6px 0'>"
                f"{esc(url)}</div><div style='display:flex;gap:10px;flex-wrap:wrap'><a class='lbtn' href='{esc(g)}' target='_blank'>"
                f"Add to Google Calendar</a><a class='lbtn' href='{esc(web)}'>Add to Apple Calendar / Outlook</a></div>"
                "<div class='mini' style='margin-top:6px'>Or copy the link into your calendar app (Google: Other calendars &rarr; "
                "From URL). Anyone with this link can see your workout names and times, so keep it private.</div></div>")

    def strip_parts(uid, pick, show_prev):
        """Today and the next 6 days (plus the last 7 days), every day shown, rest days too."""
        today, dm = today_for(uid), day_map(uid)
        words = {"nop": "No plan", "rest": "Rest", "done": "Done \u2713", "missed": "Missed", "today": "To do today", "up": "Upcoming"}

        def card(dd):
            iso, hit = dd.isoformat(), dm.get(dd.isoformat())
            d_ = hit[0]["days"][hit[1]] if hit else None
            if not hit:
                st, sess = "nop", "\u2014"
            else:
                sess = "Rest" if d_["rest"] else re.sub(r"[*]", "", d_["session"])
                st = ("rest" if d_["rest"] else "done" if d_.get("checkin") else "missed" if dd < today
                      else "today" if dd == today else "up")
            top = "TODAY" if dd == today else "TOMORROW" if dd == today + timedelta(days=1) else "\u00a0"
            return (f"{top}\n{dd:%a} {dd.day} {dd:%b}\n{sess}\n{words[st]}", iso), st
        nxt = [card(today + timedelta(days=i)) for i in range(7)]
        prv = [card(today - timedelta(days=7 - i)) for i in range(7)]
        done = sum(1 for _, st in prv if st == "done")
        missed = sum(1 for _, st in prv if st == "missed")
        css = "<style>" + strip_css("cal_strip", [st for _, st in nxt], today_first=True) + strip_css("cal_prev", [st for _, st in prv]) + "</style>"
        vals = {v for (_, v), _ in nxt}
        return {cal_strip: gr.update(choices=[c for c, _ in nxt], value=pick if pick in vals else None),
                cal_prev: gr.update(choices=[c for c, _ in prv], value=pick if pick not in vals else None),
                cal_strip_css: css, cal_prev_col: gr.update(visible=bool(show_prev)),
                cal_prev_btn: gr.update(value="Hide last 7 days" if show_prev else "\u2190 Last 7 days",
                                        variant="primary" if show_prev else "secondary"),
                cal_prev_head: f"<div class='prevhead'><b>Last 7 days</b><span>{done} done · {missed} missed</span></div>"}

    def calendar_page(uid, pid=None, idx=None, note="", pick=None, show_prev=False, chooser=None):
        today = today_for(uid)
        if pid and idx not in (None, ""):
            p_ = next((x for x in list_plans(uid) if x["plan_id"] == pid), None)
            if p_:
                pick = p_["days"][int(idx)]["date"]
        pick = pick or today.isoformat()
        hit = day_map(uid).get(pick)
        if hit:
            base = calendar_page_(uid, hit[0]["plan_id"], hit[1], note)
            base[cal_save] = gr.update(visible=pick <= today.isoformat())
            if pick > today.isoformat():
                base[cal_msg] = note or box("okbox", "This day is still ahead. You can tick it off on the day.")
        else:
            base = {**show("calendar"), cal_day_box: gr.update(visible=False), cal_result: "", cal_rid: "",
                    cal_share_box: gr.update(visible=False), cal_sh_manual: gr.update(visible=False),
                    cal_msg: note or box("okbox", f"No plan covers {wshort(date.fromisoformat(pick))}. Ask your coach on the "
                                         f"Dashboard, e.g. &ldquo;Plan from {short(date.fromisoformat(pick))}&rdquo;.")}
        n = now_for(uid)
        base[cal_head] = (f"<div class='h2'>My calendar</div><div class='sub'>Today: <b>{n:%a} {n.day} {n:%b %Y}</b> "
                          f"({esc(user_tz(uid).replace('_', ' '))}). Tap a day to open it, tick what you did and save your day.</div>")
        return {**base, **strip_parts(uid, pick, show_prev), **conn_parts(uid, chooser)}

    def calendar_page_(uid, pid=None, idx=None, note=""):
        plans = list_plans(uid)
        if not plans:
            return {**show("calendar"), cal_plan: gr.update(choices=[], value=None), cal_week: week_html(None),
                    cal_day: gr.update(choices=[], value=None), cal_day_box: gr.update(visible=False), cal_result: "",
                    cal_msg: note, cal_share_box: gr.update(visible=False), cal_sh_manual: gr.update(visible=False)}
        plan = next((p_ for p_ in plans if p_["plan_id"] == pid), plans[0])
        days = plan["days"]
        if idx in (None, ""):
            idx = next((i for i, d in enumerate(days) if not d["rest"] and not d.get("checkin")), 0)
        idx = int(idx)
        d = days[idx]
        ck = d.get("checkin")
        prof = get_profile(uid) or {}
        pend = next((r for r in gateway.library_all(("member", uid))
                     if r.get("plan_day") == f"{plan['plan_id']}:{idx}" and r["status"] == "pending"), None)
        shared = next((r for r in gateway.library_all(("member", uid))
                       if r.get("plan_day") == f"{plan['plan_id']}:{idx}" and r["status"] in ("approved", "outdated")), None)
        out = {**show("calendar"), cal_plan: gr.update(choices=[(plan_label(p_), p_["plan_id"]) for p_ in plans], value=plan["plan_id"]),
               cal_week: week_html(plan), cal_day: gr.update(choices=[(day_label(x), str(i)) for i, x in enumerate(days)], value=str(idx)),
               cal_day_box: gr.update(visible=True), cal_day_head: day_head_html(d),
               cal_items: gr.update(choices=[it["label"] for it in d["items"]], value=(ck or {}).get("done_labels", []),
                                    visible=not d["rest"]),
               cal_sleep: (ck or {}).get("sleep", 7.5), cal_sore: (ck or {}).get("soreness", 2), cal_rpe: (ck or {}).get("rpe", 8),
               cal_watch_row: gr.update(visible=bool(prof.get("has_watch"))),
               cal_msg: note or (box("okbox", f"Shared with the community as &ldquo;{esc(shared['title'])}&rdquo;.") if shared else ""),
               cal_result: day_result_html(ck), cal_rid: pend["record_id"] if pend else ""}
        if pend:
            out.update({cal_share_box: gr.update(visible=True), cal_sh_manual: gr.update(visible=False),
                        cal_share_head: ("<div style='font-weight:800;font-size:18px'>Share this workout with the community?</div>"
                                         f"<div style='color:#7A4B00;font-size:14px'>Suggested by your {'Progress Checker' if pend['proposed_by'] == 'progress_analyst' else 'own choice'}: "
                                         f"{esc(pend.get('why') or '')}. Edit anything below before sharing. Your goal, body details and "
                                         "the weights you lifted stay private.</div>"),
                        cal_sh_title: pend["title"], cal_sh_ex: "\n".join(pend["exercises"]), cal_sh_notes: pend.get("notes", "")})
        else:
            out.update({cal_share_box: gr.update(visible=False),
                        cal_sh_manual: gr.update(visible=bool(ck and ck["done"] and not shared))})
        return out

    def calendar_save_day(uid, pid, idx, items, sleep, sore, rpe, rhr, hrv):
        if not pid or idx in (None, ""):
            return {cal_msg: box("errbox", "Pick a saved plan and a day first.")}
        res, rid, err = logged(uid, complete_day, uid, pid, int(idx), items, sleep, sore, rhr, hrv, rpe)
        if err:
            return {cal_msg: box("errbox", esc(err))}
        note = box("okbox", "Day saved. Your sets are in your workout history"
                   + (", and your Progress Checker suggests sharing this workout." if rid else "."))
        return calendar_page(uid, pid, idx, note)

    def calendar_share(uid, pid, idx, rid, yes, title, ex_text, notes):
        if not rid:
            return calendar_page(uid, pid, idx)
        exs = [l.strip() for l in (ex_text or "").splitlines() if l.strip()]
        res = logged(uid, gateway.library_decide, ("member", uid), rid, yes,
                     {"title": (title or "").strip(), "exercises": exs, "notes": (notes or "").strip()})
        note = box("okbox", "Shared. It is now at the top of the Community feed." if res == "approved"
                   else "Kept private. Nothing was shared.")
        return calendar_page(uid, pid, idx, note)

    def calendar_manual_share(uid, pid, idx):
        rid = logged(uid, suggest_day_share, uid, pid, int(idx), "member")
        return calendar_page(uid, pid, idx, "" if rid else box("errbox", "Tick at least one exercise and save your day first."))

    nav_cal.click(lambda uid: calendar_page(uid), user, ALL)
    cal_save.click(calendar_save_day, [user, cal_plan, cal_day, cal_items, cal_sleep, cal_sore, cal_rpe, cal_rhr, cal_hrv], ALL)
    cal_sh_yes.click(lambda *a: calendar_share(*a[:4], True, *a[4:]),
                     [user, cal_plan, cal_day, cal_rid, cal_sh_title, cal_sh_ex, cal_sh_notes], ALL)
    cal_sh_no.click(lambda *a: calendar_share(*a[:4], False, *a[4:]),
                    [user, cal_plan, cal_day, cal_rid, cal_sh_title, cal_sh_ex, cal_sh_notes], ALL)
    cal_sh_manual.click(calendar_manual_share, [user, cal_plan, cal_day], ALL)

    def g_wait(url, uid):
        return {cal_timer: gr.Timer(active=True), cal_msg: box(
            "okbox", "A Google sign-in window opened. Choose your account and press <b>Allow</b>. This page updates by itself. "
            f"No window? <a href='{esc(url)}' target='_blank' rel='opener'>Open Google sign-in</a>.")}

    def g_check(uid):
        if not uid or not google_link(uid):
            return {cal_timer: gr.Timer(active=True)}
        with db() as conn:
            conn.execute("DELETE FROM cal_conn WHERE user_id=?", (uid,))   # one calendar at a time
        return {cal_timer: gr.Timer(active=False), cal_msg: box("okbox", "Google Calendar connected."), **conn_parts(uid, False)}

    def conn_sync(uid):
        c = cal_connection(uid)
        m = email_calendar_sync(uid) if c and c["kind"] == "email" else (calendar_sync(uid)[1] if c else "Nothing connected.")
        return {cal_msg: box("okbox", esc(m)), **conn_parts(uid)}

    def conn_off(uid):
        return {cal_msg: box("okbox", esc(disconnect_calendar(uid))), cal_timer: gr.Timer(active=False), **conn_parts(uid, False)}

    def conn_email(uid, email):
        ok, m = connect_calendar(uid, "email", email)
        return {cal_msg: box("okbox" if ok else "errbox", esc(m)), **conn_parts(uid, not ok)}

    def conn_link(uid):
        ok, m = connect_calendar(uid, "link")
        return {cal_msg: box("okbox", esc(m)), **conn_parts(uid, True)}

    def way_change(way):
        k = CAL_WAY_KIND.get(way, "email")
        return {cal_way_info: cal_way_html(way), cal_email_row: gr.update(visible=k == "email"),
                cal_link_row: gr.update(visible=k == "link"), cal_google_row: gr.update(visible=k == "google")}

    cal_conn_open.click(lambda uid: conn_parts(uid, True), user, ALL)
    cal_conn_close.click(lambda: {cal_chooser: gr.update(visible=False)}, None, ALL)
    cal_way.change(way_change, cal_way, ALL)
    cal_email_go.click(conn_email, [user, cal_email], ALL)
    cal_link_go.click(conn_link, user, ALL)
    cal_g_connect.click(g_wait, [cal_g_url, user], ALL,
                        js="(u, uid) => { if (u) { window.open(u, 'fitplan_google', 'width=520,height=720'); } return [u, uid]; }")
    cal_timer.tick(g_check, user, ALL)
    cal_conn_sync.click(conn_sync, user, ALL)
    cal_conn_off.click(conn_off, user, ALL)
    cal_strip.input(lambda uid, v, sp: calendar_page(uid, pick=v, show_prev=sp), [user, cal_strip, cal_show_prev], ALL)
    cal_prev.input(lambda uid, v, sp: calendar_page(uid, pick=v, show_prev=sp), [user, cal_prev, cal_show_prev], ALL)
    cal_prev_btn.click(lambda uid, sp, a, b_: {cal_show_prev: not sp, **strip_parts(uid, a or b_, not sp)},
                       [user, cal_show_prev, cal_strip, cal_prev], ALL)

    # ----- Dashboard: calendar prompt and settings -----
    def dash_cal_connect(uid):
        u = get_user(uid) or {}
        ok, m = connect_calendar(uid, "email", u.get("email"))
        gr.Info(m)
        return dash_extras(uid)

    def dash_cal_skip(uid):
        with db() as conn:
            conn.execute("UPDATE users SET cal_prompted=1 WHERE user_id=?", (uid,))
        return dash_extras(uid)

    dash_cal_yes.click(dash_cal_connect, user, ALL)
    dash_cal_no.click(dash_cal_skip, user, ALL)
    dash_cal_btn.click(lambda uid: calendar_page(uid, chooser=not cal_connection(uid)), user, ALL)

    # ----- Progress -----
    def progress_page(uid, note=""):
        e, v = progress_frames(uid)
        with contextlib.redirect_stdout(io.StringIO()):
            t = get_progression_targets.invoke({"athlete_id": uid})
        targets = pd.DataFrame([[x["exercise"], x["last_kg"], x["next_kg"], x["reason"]] for x in t] or [["", "", "", ""]],
                               columns=["Exercise", "Last kg", "Next kg", "Why"])
        return {**show("progress"), prog_tiles: note + progress_summary_html(uid), prog_sample_row: gr.update(visible=not has_history(uid)),
                prog_e1rm: e, prog_vol: v, prog_ready: readiness_frame(uid), prog_checkins: checkin_table(uid),
                prog_history: history_table(uid), prog_targets: targets}

    def load_sample(uid, where):
        msg_ = logged(uid, load_sample_history, uid)
        if where == "progress":
            return progress_page(uid, box("okbox", esc(msg_)))
        return {**go_dashboard(uid), reply_box: gr.update(value=msg_ + " Now ask: *Plan my next week*.", visible=True)}

    nav_prog.click(lambda uid: progress_page(uid), user, ALL)
    prog_sample_btn.click(lambda uid: load_sample(uid, "progress"), user, ALL)
    sample_btn.click(lambda uid: load_sample(uid, "home"), user, ALL)
    nav_prof.click(lambda uid: {**show("profile", True), **wizard(1), **profile_values(uid), p_msg: ""}, user, ALL)

    # ----- Privacy -----
    def privacy_page(uid, tech_):
        return {**show("privacy"), pv_spaces: spaces_html(uid, tech_), pv_log: gr.update(visible=tech_),
                pv_audit: gr.update(visible=tech_, value=audit_frame(uid)), pv_action: None,
                pv_result: "<div class='panel' style='color:#5B6B82'>Pick something to see what FitPlan allows.</div>"}

    def privacy_try(uid, action, tech_):
        if not action:
            return {pv_result: gr.update()}
        h, log_ = try_action(uid, action)
        return {pv_result: h, pv_log: gr.update(value=log_, visible=tech_), pv_audit: gr.update(value=audit_frame(uid), visible=tech_)}

    nav_priv.click(privacy_page, [user, pv_tech], ALL)
    pv_action.change(privacy_try, [user, pv_action, pv_tech], ALL)
    pv_tech.change(lambda uid, t: {pv_spaces: spaces_html(uid, t), pv_log: gr.update(visible=t),
                                   pv_audit: gr.update(visible=t, value=audit_frame(uid))}, [user, pv_tech], ALL)

    # ----- My data -----
    def data_page(uid, which, tech_):
        df, q = data_table(uid, which)
        return {**show("data"), d_files: files_html(tech_), d_table: df, d_tech_txt: gr.update(value=q, visible=tech_)}

    nav_data.click(lambda uid, t: data_page(uid, "My account", t) | {d_which: "My account"}, [user, d_tech], ALL)
    go_data.click(lambda uid, t: data_page(uid, "My profile", t) | {d_which: "My profile"}, [user, d_tech], ALL)
    d_which.change(data_page, [user, d_which, d_tech], ALL)
    d_tech.change(data_page, [user, d_which, d_tech], ALL)

    # ----- Restart check -----
    def restart_page(uid, tid):
        before = memory_counts(tid, uid)
        return {**show("restart"), r_status: box("okbox", "FitPlan is running. Press the button to check what survives a restart."),
                r_table: restart_table(before, None), r_review: gr.update(visible=False),
                r_tech: f"current process id {before['pid']}\nmemory file: {MEMORY_DB}\ncheckpoint file: {CHECKPOINT_DB}"}

    def restart_run(uid, tid):
        before = memory_counts(tid, uid)
        yield {r_status: box("okbox", "Closing FitPlan&hellip; then opening the saved files in a brand-new program&hellip;")}
        try:
            after = fresh_process_counts(tid, uid)
        except Exception as e:
            yield {r_status: box("errbox", f"The restart check could not run: {esc(e)}")}
            return
        same = all(before[k] == after[k] for k in RESTART_KEYS)
        yield {r_status: box("okbox" if same else "errbox", "Everything came back. All checks match what was there before."
                             if same else "Something did not match. See the table."),
               r_table: restart_table(before, after), r_review: gr.update(visible=bool(after.get("paused"))),
               r_tech: (f"before: process {before['pid']}  |  after: NEW process {after['pid']}\n"
                        f"your memory: {before['me']} -> {after['me']} items\n"
                        f"all members' private memory: {before['private_items']} -> {after['private_items']} items "
                        f"({before['members']} -> {after['members']} members)\n"
                        f"library records: {before['library']} -> {after['library']}\n"
                        f"versions: {', '.join(after['versions'])}\npaused conversation {tid or '-'}: {after['paused']}")}

    d_restart.click(restart_page, [user, thread], ALL)
    r_go.click(restart_run, [user, thread], ALL)
    r_review.click(lambda uid, tid: go_dashboard_resume(uid, tid), [user, thread], ALL)


# --------------------------------------------------------------------------
# Launch. Three ways to open FitPlan:
#  1. ngrok (a link that stays the SAME on every run): add the Colab secrets NGROK_AUTHTOKEN and
#     NGROK_DOMAIN (your free static domain, e.g. something.ngrok-free.app). Needs `pip install ngrok`.
#  2. Colab without ngrok: a temporary gradio.live link (changes on every run, lasts up to 1 week).
#  3. Hugging Face Space: its own fixed address (https://<user>-<space>.hf.space).
# --------------------------------------------------------------------------
NGROK_TOKEN, NGROK_DOMAIN = secret("NGROK_AUTHTOKEN"), secret("NGROK_DOMAIN")

if __name__ == "__main__" or os.environ.get("FITPLAN_LAUNCH") == "1":
    IN_COLAB = "google.colab" in sys.modules
    PORT = int(os.environ.get("PORT", "7860")) if ON_HOSTED else int(os.environ.get("FITPLAN_PORT", "7860"))
    use_ngrok = bool(NGROK_TOKEN) and not ON_HOSTED
    if ON_HOSTED:
        # Render/Space: Gradio's start-up self-check gives up if the first page takes over 3 s, which a slow
        # free server can miss. The host checks the app itself, so skip Gradio's check there.
        import gradio.networking
        gradio.networking.url_ok = lambda url: True
    demo.launch(share=(not ON_HOSTED) and (not use_ngrok) and os.environ.get("FITPLAN_SHARE", "1" if IN_COLAB else "0") == "1",
                server_name="0.0.0.0" if ON_HOSTED else os.environ.get("FITPLAN_HOST", "127.0.0.1"),
                server_port=PORT, prevent_thread_lock=True,
                theme=THEME, css=CSS + DASH_CSS + PAGE_CSS)
    if use_ngrok:
        try:
            import ngrok
            listener = ngrok.forward(PORT, authtoken=NGROK_TOKEN, domain=NGROK_DOMAIN or None)
            APP_URL = listener.url().rstrip("/")
            print("\n" + "=" * 70 + f"\nFitPlan is live at: {APP_URL}\n(the same link every time you run this)\n" + "=" * 70)
        except Exception as e:
            print(f"\nngrok could not start ({str(e)[:120]}). Check NGROK_AUTHTOKEN and NGROK_DOMAIN.\n"
                  "Opening a temporary gradio.live link instead.")
            demo.close()
            demo.launch(share=True, server_name="127.0.0.1", server_port=PORT, prevent_thread_lock=True,
                        theme=THEME, css=CSS + DASH_CSS + PAGE_CSS)
    add_google_routes(demo.app)              # Google sends members back to /google/callback
    print(f"Google sign-in comes back to: {base_url()}/google/callback  (add this exact address in Google Cloud)")
    if not IN_COLAB:
        demo.block_thread()
