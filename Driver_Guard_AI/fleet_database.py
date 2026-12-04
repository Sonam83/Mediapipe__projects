
import sqlite3
from pathlib import Path
from datetime import datetime, date


# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

DB_PATH = Path(__file__).parent / "driveguard.db"


def get_connection():

    conn = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# ============================================================
# 2. DATABASE INITIALIZATION
# ============================================================

def initialize_database():

    with get_connection() as conn:

        # ----------------------------------------------------
        # EXISTING INCIDENT TABLE
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                event_no INTEGER NOT NULL,
                bus_number TEXT,
                route_name TEXT,
                driver_id TEXT,
                started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                resolved_at TEXT,
                fatigue_level TEXT NOT NULL,
                incident_status TEXT NOT NULL,
                ear REAL,
                perclos REAL,
                eye_closure_seconds REAL,
                acknowledged INTEGER DEFAULT 0,
                acknowledged_by TEXT,
                acknowledged_at TEXT,
                message TEXT
            )
        """)

        # ----------------------------------------------------
        # BUS MASTER TABLE
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS buses (

                bus_number TEXT PRIMARY KEY,

                bus_model TEXT NOT NULL,

                registration_number TEXT UNIQUE NOT NULL,

                seating_capacity INTEGER NOT NULL,

                bus_type TEXT NOT NULL,

                status TEXT DEFAULT 'Active',

                created_at TEXT DEFAULT CURRENT_TIMESTAMP

            )
        """)

        # ----------------------------------------------------
        # STAFF MASTER TABLE
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS staff (

                staff_id TEXT PRIMARY KEY,

                full_name TEXT NOT NULL,

                role TEXT NOT NULL
                    CHECK(role IN ('Driver', 'Conductor')),

                phone TEXT,

                license_number TEXT,

                status TEXT DEFAULT 'Active',

                created_at TEXT DEFAULT CURRENT_TIMESTAMP

            )
        """)

        # ----------------------------------------------------
        # ROUTE MASTER TABLE
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS routes (

                route_id TEXT PRIMARY KEY,

                route_name TEXT NOT NULL,

                origin TEXT NOT NULL,

                destination TEXT NOT NULL,

                distance_km REAL,

                estimated_duration_minutes INTEGER,

                status TEXT DEFAULT 'Active'

            )
        """)

        # ----------------------------------------------------
        # TRIP ASSIGNMENT TABLE
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS trip_assignments (

                assignment_id TEXT PRIMARY KEY,

                service_date TEXT NOT NULL,

                bus_number TEXT NOT NULL,

                route_id TEXT NOT NULL,

                driver_id TEXT NOT NULL,

                conductor_id TEXT NOT NULL,

                departure_time TEXT NOT NULL,

                expected_arrival_time TEXT NOT NULL,

                status TEXT DEFAULT 'Scheduled',

                FOREIGN KEY(bus_number)
                    REFERENCES buses(bus_number),

                FOREIGN KEY(route_id)
                    REFERENCES routes(route_id),

                FOREIGN KEY(driver_id)
                    REFERENCES staff(staff_id),

                FOREIGN KEY(conductor_id)
                    REFERENCES staff(staff_id)

            )
        """)

        # ----------------------------------------------------
        # DATABASE INDEXES
        # ----------------------------------------------------

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_assignment_date
            ON trip_assignments(service_date)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_assignment_bus
            ON trip_assignments(bus_number)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_incident_bus
            ON incidents(bus_number)
        """)

        conn.commit()


# ============================================================
# 3. SAMPLE BUS DATA
# ============================================================

def seed_buses():

    buses = [

        (
            "BUS-001",
            "Ashok Leyland Viking",
            "TS09AB1234",
            52,
            "Express",
            "Active"
        ),

        (
            "BUS-002",
            "Tata Starbus",
            "TS09AB5678",
            45,
            "Ordinary",
            "Active"
        ),

        (
            "BUS-003",
            "Volvo B8R",
            "TS10CD2468",
            50,
            "Luxury",
            "Active"
        ),

        (
            "BUS-004",
            "Ashok Leyland Lynx",
            "TS10CD1357",
            40,
            "Ordinary",
            "Active"
        ),

        (
            "BUS-005",
            "Tata Starbus Ultra",
            "TS11EF9876",
            52,
            "Express",
            "Maintenance"
        )

    ]

    with get_connection() as conn:

        conn.executemany("""

            INSERT OR IGNORE INTO buses

            (
                bus_number,
                bus_model,
                registration_number,
                seating_capacity,
                bus_type,
                status
            )

            VALUES (?, ?, ?, ?, ?, ?)

        """, buses)

        conn.commit()


# ============================================================
# 4. SAMPLE DRIVER AND CONDUCTOR DATA
# ============================================================

def seed_staff():

    staff_members = [

        # DRIVERS

        (
            "DR-001",
            "Rajesh Kumar",
            "Driver",
            "9000000001",
            "DL-TS-10001",
            "Active"
        ),

        (
            "DR-002",
            "Suresh Reddy",
            "Driver",
            "9000000002",
            "DL-TS-10002",
            "Active"
        ),

        (
            "DR-003",
            "Mahesh Rao",
            "Driver",
            "9000000003",
            "DL-TS-10003",
            "Active"
        ),

        (
            "DR-004",
            "Arun Kumar",
            "Driver",
            "9000000004",
            "DL-TS-10004",
            "Active"
        ),

        # CONDUCTORS

        (
            "CON-001",
            "Ramesh Naik",
            "Conductor",
            "9000000011",
            None,
            "Active"
        ),

        (
            "CON-002",
            "Prakash Rao",
            "Conductor",
            "9000000012",
            None,
            "Active"
        ),

        (
            "CON-003",
            "Kiran Kumar",
            "Conductor",
            "9000000013",
            None,
            "Active"
        ),

        (
            "CON-004",
            "Vijay Sharma",
            "Conductor",
            "9000000014",
            None,
            "Active"
        )

    ]

    with get_connection() as conn:

        conn.executemany("""

            INSERT OR IGNORE INTO staff

            (
                staff_id,
                full_name,
                role,
                phone,
                license_number,
                status
            )

            VALUES (?, ?, ?, ?, ?, ?)

        """, staff_members)

        conn.commit()


# ============================================================
# 5. SAMPLE ROUTE DATA
# ============================================================

def seed_routes():

    routes = [

        (
            "RT-001",
            "Hyderabad - Vijayawada",
            "Hyderabad",
            "Vijayawada",
            275,
            330,
            "Active"
        ),

        (
            "RT-002",
            "Hyderabad - Warangal",
            "Hyderabad",
            "Warangal",
            150,
            180,
            "Active"
        ),

        (
            "RT-003",
            "Hyderabad - Karimnagar",
            "Hyderabad",
            "Karimnagar",
            165,
            210,
            "Active"
        ),

        (
            "RT-004",
            "Hyderabad - Nizamabad",
            "Hyderabad",
            "Nizamabad",
            175,
            225,
            "Active"
        )

    ]

    with get_connection() as conn:

        conn.executemany("""

            INSERT OR IGNORE INTO routes

            (
                route_id,
                route_name,
                origin,
                destination,
                distance_km,
                estimated_duration_minutes,
                status
            )

            VALUES (?, ?, ?, ?, ?, ?, ?)

        """, routes)

        conn.commit()


# ============================================================
# 6. SAMPLE TRIP ASSIGNMENTS
# ============================================================

def seed_assignments():

    today = date.today().isoformat()

    assignments = [

        (
            "TRIP-001",
            today,
            "BUS-001",
            "RT-001",
            "DR-001",
            "CON-001",
            "06:00",
            "11:30",
            "Scheduled"
        ),

        (
            "TRIP-002",
            today,
            "BUS-002",
            "RT-002",
            "DR-002",
            "CON-002",
            "07:00",
            "10:00",
            "Scheduled"
        ),

        (
            "TRIP-003",
            today,
            "BUS-003",
            "RT-003",
            "DR-003",
            "CON-003",
            "08:00",
            "11:30",
            "Scheduled"
        ),

        (
            "TRIP-004",
            today,
            "BUS-004",
            "RT-004",
            "DR-004",
            "CON-004",
            "09:00",
            "12:45",
            "Scheduled"
        )

    ]

    with get_connection() as conn:

        conn.executemany("""

            INSERT OR IGNORE INTO trip_assignments

            (
                assignment_id,
                service_date,
                bus_number,
                route_id,
                driver_id,
                conductor_id,
                departure_time,
                expected_arrival_time,
                status
            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

        """, assignments)

        conn.commit()


# ============================================================
# 7. MASTER INITIALIZATION FUNCTION
# ============================================================

def initialize_fleet_database():

    initialize_database()

    seed_buses()

    seed_staff()

    seed_routes()

    seed_assignments()


# ============================================================
# 8. DATA RETRIEVAL FUNCTIONS
# ============================================================

def get_all_buses():

    with get_connection() as conn:

        rows = conn.execute("""

            SELECT *
            FROM buses
            ORDER BY bus_number

        """).fetchall()

        return [dict(row) for row in rows]


def get_all_staff(role=None):

    with get_connection() as conn:

        if role:

            rows = conn.execute("""

                SELECT *
                FROM staff
                WHERE role = ?
                ORDER BY full_name

            """, (role,)).fetchall()

        else:

            rows = conn.execute("""

                SELECT *
                FROM staff
                ORDER BY role, full_name

            """).fetchall()

        return [dict(row) for row in rows]


def get_all_routes():

    with get_connection() as conn:

        rows = conn.execute("""

            SELECT *
            FROM routes
            ORDER BY route_name

        """).fetchall()

        return [dict(row) for row in rows]


def get_all_assignments(service_date=None):

    with get_connection() as conn:

        if service_date is None:
            service_date = date.today().isoformat()

        rows = conn.execute("""

            SELECT

                ta.*,

                b.bus_model,

                b.registration_number,

                r.route_name,

                r.origin,

                r.destination,

                s1.full_name AS driver_name,

                s2.full_name AS conductor_name

            FROM trip_assignments ta

            JOIN buses b
                ON ta.bus_number = b.bus_number

            JOIN routes r
                ON ta.route_id = r.route_id

            JOIN staff s1
                ON ta.driver_id = s1.staff_id

            JOIN staff s2
                ON ta.conductor_id = s2.staff_id

            WHERE ta.service_date = ?

            ORDER BY ta.departure_time

        """, (service_date,)).fetchall()

        return [dict(row) for row in rows]


# ============================================================
# 9. DASHBOARD SUMMARY
# ============================================================

def get_fleet_summary():

    with get_connection() as conn:

        total_buses = conn.execute("""

            SELECT COUNT(*) FROM buses

        """).fetchone()[0]

        active_buses = conn.execute("""

            SELECT COUNT(*)
            FROM buses
            WHERE status = 'Active'

        """).fetchone()[0]

        total_drivers = conn.execute("""

            SELECT COUNT(*)
            FROM staff
            WHERE role = 'Driver'

        """).fetchone()[0]

        total_conductors = conn.execute("""

            SELECT COUNT(*)
            FROM staff
            WHERE role = 'Conductor'

        """).fetchone()[0]

        today_trips = conn.execute("""

            SELECT COUNT(*)
            FROM trip_assignments
            WHERE service_date = ?

        """, (date.today().isoformat(),)).fetchone()[0]

        return {

            "total_buses": total_buses,

            "active_buses": active_buses,

            "total_drivers": total_drivers,

            "total_conductors": total_conductors,

            "today_trips": today_trips

        }


# ============================================================
# 10. RUN INITIALIZATION WHEN EXECUTED DIRECTLY
# ============================================================

if __name__ == "__main__":

    initialize_fleet_database()

    print("\nDRIVEGUARD AI DATABASE INITIALIZED")

    print("\nFLEET SUMMARY")

    print(get_fleet_summary())

    print("\nBUSES")

    for bus in get_all_buses():
        print(bus)

    print("\nDRIVERS")

    for driver in get_all_staff("Driver"):
        print(driver)

    print("\nCONDUCTORS")

    for conductor in get_all_staff("Conductor"):
        print(conductor)

    print("\nROUTES")

    for route in get_all_routes():
        print(route)

    print("\nTODAY'S TRIP ASSIGNMENTS")

    for trip in get_all_assignments():
        print(trip)
