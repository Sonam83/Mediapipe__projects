
import sqlite3
from datetime import datetime
from pathlib import Path


DB_PATH = Path(__file__).parent / "physiotherapy.db"


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_connection():

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# --------------------------------------------------
# INITIALIZE DATABASE
# --------------------------------------------------

def initialize_database():

    with get_connection() as conn:

        conn.executescript("""

            CREATE TABLE IF NOT EXISTS patients (

                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                age INTEGER,
                gender TEXT

            );


            CREATE TABLE IF NOT EXISTS prescriptions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                exercise TEXT NOT NULL,
                target_reps INTEGER NOT NULL,
                instructions TEXT,
                prescribed_date TEXT NOT NULL,
                active INTEGER DEFAULT 1,

                FOREIGN KEY (patient_id)
                REFERENCES patients(id)

            );


            CREATE TABLE IF NOT EXISTS sessions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                prescription_id INTEGER,
                exercise TEXT NOT NULL,
                completed_reps INTEGER NOT NULL,
                target_reps INTEGER NOT NULL,
                duration_seconds INTEGER DEFAULT 0,
                session_date TEXT NOT NULL,

                FOREIGN KEY (patient_id)
                REFERENCES patients(id),

                FOREIGN KEY (prescription_id)
                REFERENCES prescriptions(id)

            );

        """)

        # Add demonstration patients only when database is empty.

        count = conn.execute(
            "SELECT COUNT(*) FROM patients"
        ).fetchone()[0]

        if count == 0:

            sample_patients = [

                ("Rahul Sharma", 25, "Male"),
                ("Priya Reddy", 30, "Female"),
                ("Arjun Kumar", 35, "Male"),
                ("Sneha Rao", 28, "Female")

            ]

            conn.executemany(

                """
                INSERT INTO patients
                (name, age, gender)
                VALUES (?, ?, ?)
                """,

                sample_patients

            )


# --------------------------------------------------
# PATIENT MANAGEMENT
# --------------------------------------------------

def get_patients():

    with get_connection() as conn:

        rows = conn.execute("""

            SELECT *
            FROM patients
            ORDER BY name

        """).fetchall()

        return [dict(row) for row in rows]


def add_patient(name, age=None, gender=None):

    with get_connection() as conn:

        conn.execute("""

            INSERT INTO patients
            (name, age, gender)
            VALUES (?, ?, ?)

        """, (name.strip(), age, gender))


# --------------------------------------------------
# PRESCRIPTION MANAGEMENT
# --------------------------------------------------

def save_prescription(
    patient_id,
    exercise,
    target_reps,
    instructions=""
):

    with get_connection() as conn:

        # Deactivate previous active prescription.

        conn.execute("""

            UPDATE prescriptions

            SET active = 0

            WHERE patient_id = ?

        """, (patient_id,))


        # Save new prescription.

        conn.execute("""

            INSERT INTO prescriptions

            (
                patient_id,
                exercise,
                target_reps,
                instructions,
                prescribed_date
            )

            VALUES (?, ?, ?, ?, ?)

        """, (

            patient_id,
            exercise,
            target_reps,
            instructions,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ))


def get_active_prescription(patient_id):

    with get_connection() as conn:

        row = conn.execute("""

            SELECT
                prescriptions.*,
                patients.name AS patient_name

            FROM prescriptions

            JOIN patients
            ON patients.id = prescriptions.patient_id

            WHERE prescriptions.patient_id = ?

            AND prescriptions.active = 1

            ORDER BY prescriptions.id DESC

            LIMIT 1

        """, (patient_id,)).fetchone()

        return dict(row) if row else None


def get_all_prescriptions():

    with get_connection() as conn:

        rows = conn.execute("""

            SELECT
                prescriptions.*,
                patients.name AS patient_name

            FROM prescriptions

            JOIN patients
            ON patients.id = prescriptions.patient_id

            ORDER BY prescriptions.id DESC

        """).fetchall()

        return [dict(row) for row in rows]


# --------------------------------------------------
# SESSION MANAGEMENT
# --------------------------------------------------

def save_session(

    patient_id,
    prescription_id,
    exercise,
    completed_reps,
    target_reps,
    duration_seconds=0

):

    with get_connection() as conn:

        conn.execute("""

            INSERT INTO sessions

            (
                patient_id,
                prescription_id,
                exercise,
                completed_reps,
                target_reps,
                duration_seconds,
                session_date
            )

            VALUES (?, ?, ?, ?, ?, ?, ?)

        """, (

            patient_id,
            prescription_id,
            exercise,
            completed_reps,
            target_reps,
            duration_seconds,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ))


def get_session_history(patient_id=None):

    with get_connection() as conn:

        if patient_id is None:

            rows = conn.execute("""

                SELECT
                    sessions.*,
                    patients.name AS patient_name

                FROM sessions

                JOIN patients
                ON patients.id = sessions.patient_id

                ORDER BY sessions.id DESC

            """).fetchall()

        else:

            rows = conn.execute("""

                SELECT
                    sessions.*,
                    patients.name AS patient_name

                FROM sessions

                JOIN patients
                ON patients.id = sessions.patient_id

                WHERE sessions.patient_id = ?

                ORDER BY sessions.id DESC

            """, (patient_id,)).fetchall()


        return [dict(row) for row in rows]
