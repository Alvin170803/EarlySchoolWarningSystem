# ============================================================
#   database.py — Local SQLite Session Storage
#
#   PURPOSE:
#   Saves each prediction session to a local SQLite database
#   so the school can review historical risk reports without
#   re-running predictions.
#
#   PRIVACY: The database file stays on the school computer.
#   No data is ever sent anywhere.
#
#   The database file (sessions.db) is created automatically
#   in the same folder as the application on first run.
# ============================================================

import sqlite3
import os
import datetime

# Database lives in the same folder as the executable
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "sessions.db")


def init_db():
    """
    Create the database tables if they do not exist yet.
    Safe to call every time the app starts.
    """
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()

    # Sessions table — one row per CSV upload / prediction run
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date     TEXT NOT NULL,
            csv_filename TEXT,
            total_students INTEGER,
            high_ld_risk   INTEGER,
            general_atrisk INTEGER,
            stable         INTEGER,
            avg_score      REAL
        )
    """)

    # Results table — one row per student per session
    cur.execute("""
        CREATE TABLE IF NOT EXISTS results (
            result_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL,
            student_id      TEXT,
            predicted_score REAL,
            ld_risk         TEXT,
            distraction     TEXT,
            attendance      TEXT,
            reasoning       TEXT,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
        )
    """)

    conn.commit()
    conn.close()
    print(f"✓ Database ready: {DB_PATH}")


def save_session(csv_filename, df_results):
    """
    Save a completed prediction session to the database.

    Parameters:
        csv_filename : name of the uploaded CSV file
        df_results   : pandas DataFrame with prediction results
    """
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()

    total  = len(df_results)
    high   = (df_results['ld_risk'] == 'High LD Risk').sum()
    atrisk = (df_results['ld_risk'] == 'General At-Risk').sum()
    stable = (df_results['ld_risk'] == 'Stable').sum()
    avg    = float(df_results['predicted_score'].mean())
    now    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Insert session summary
    cur.execute("""
        INSERT INTO sessions
        (run_date, csv_filename, total_students,
         high_ld_risk, general_atrisk, stable, avg_score)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (now, csv_filename, total, int(high),
          int(atrisk), int(stable), avg))

    session_id = cur.lastrowid

    # Insert individual student results
    rows = [
        (session_id,
         str(row['student_id']),
         float(row['predicted_score']),
         str(row['ld_risk']),
         str(row['distraction']),
         str(row['attendance']),
         str(row['reasoning']))
        for _, row in df_results.iterrows()
    ]
    cur.executemany("""
        INSERT INTO results
        (session_id, student_id, predicted_score,
         ld_risk, distraction, attendance, reasoning)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, rows)

    conn.commit()
    conn.close()
    print(f"✓ Session {session_id} saved — {total} students")
    return session_id


def get_all_sessions():
    """
    Return a list of all past sessions (summary only).
    Used to populate the Session History viewer.
    """
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("""
        SELECT session_id, run_date, csv_filename,
               total_students, high_ld_risk,
               general_atrisk, stable, avg_score
        FROM sessions
        ORDER BY session_id DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return rows


def get_session_results(session_id):
    """
    Return all student results for a specific past session.
    """
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("""
        SELECT student_id, predicted_score, ld_risk,
               distraction, attendance, reasoning
        FROM results
        WHERE session_id = ?
        ORDER BY predicted_score ASC
    """, (session_id,))
    rows = cur.fetchall()
    conn.close()
    return rows


def delete_session(session_id):
    """
    Delete a session and all its student records.
    Used if a school wants to clear old data.
    """
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.execute("DELETE FROM results WHERE session_id=?",
                (session_id,))
    cur.execute("DELETE FROM sessions WHERE session_id=?",
                (session_id,))
    conn.commit()
    conn.close()
    print(f"✓ Session {session_id} deleted")


# ── Self-test ─────────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd

    print("Testing database module...")
    init_db()

    # Fake results to test saving
    fake = pd.DataFrame([
        {'student_id': 'STU001', 'predicted_score': 72.3,
         'ld_risk': 'Stable', 'distraction': 'Low',
         'attendance': '88.0', 'reasoning': 'No critical flags'},
        {'student_id': 'STU002', 'predicted_score': 44.1,
         'ld_risk': 'High LD Risk', 'distraction': 'Moderate',
         'attendance': '62.0',
         'reasoning': 'Effort-Outcome Mismatch'},
    ])

    sid = save_session("test_class.csv", fake)
    print(f"  Saved as session {sid}")

    sessions = get_all_sessions()
    print(f"  Total sessions in DB: {len(sessions)}")

    results = get_session_results(sid)
    print(f"  Students in session {sid}: {len(results)}")

    print("✓ Database module working correctly")
