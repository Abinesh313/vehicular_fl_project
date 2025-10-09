# database/db_utils.py
import mysql.connector
from mysql.connector import Error
from datetime import datetime

# -------------------------
# Connection
# -------------------------
def create_connection():
    try:
        conn = mysql.connector.connect(
            host='localhost',
            user='root',           # replace with your MySQL user
            password='Abinesh',    # replace with your MySQL password
            database='vehicular_fl'
        )
        return conn
    except Error as e:
        print(f"Error connecting to MySQL: {e}")
        return None

# -------------------------
# Table Creation
# -------------------------
def create_tables():
    conn = create_connection()
    if conn:
        cursor = conn.cursor()
        # Table 1: Training Dataset
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS vehicle_dataset (
            vehicle_id VARCHAR(20) PRIMARY KEY,
            speed FLOAT NOT NULL,
            location_x FLOAT NOT NULL,
            location_y FLOAT NOT NULL,
            connectivity FLOAT NOT NULL,
            computation_power FLOAT NOT NULL,
            sensor_data FLOAT NOT NULL
        );
        """)
        # Table 2: Vehicle Checks
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS vehicle_checks (
            id INT AUTO_INCREMENT PRIMARY KEY,
            vehicle_id VARCHAR(20) NOT NULL,
            speed FLOAT NOT NULL,
            location_x FLOAT NOT NULL,
            location_y FLOAT NOT NULL,
            connectivity FLOAT NOT NULL,
            computation_power FLOAT NOT NULL,
            sensor_data FLOAT NOT NULL,
            drl_q_not_selected FLOAT,
            drl_q_selected FLOAT,
            fuzzy_score FLOAT,
            drl_selected TINYINT(1),
            final_selection TINYINT(1),
            check_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)
        conn.commit()
        conn.close()
        print("Tables created successfully!")

# -------------------------
# Insert Vehicle into Training Dataset
# -------------------------
def insert_vehicle_dataset(vehicle):
    """
    vehicle: dict with keys
        vehicle_id, speed, location_x, location_y, connectivity, computation_power, sensor_data
    """
    conn = create_connection()
    if conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO vehicle_dataset (vehicle_id, speed, location_x, location_y, connectivity, computation_power, sensor_data)
        VALUES (%s,%s,%s,%s,%s,%s,%s)
        ON DUPLICATE KEY UPDATE
            speed=%s, location_x=%s, location_y=%s, connectivity=%s, computation_power=%s, sensor_data=%s
        """, (
            vehicle['vehicle_id'], vehicle['speed'], vehicle['location_x'], vehicle['location_y'],
            vehicle['connectivity'], vehicle['computation_power'], vehicle['sensor_data'],
            vehicle['speed'], vehicle['location_x'], vehicle['location_y'],
            vehicle['connectivity'], vehicle['computation_power'], vehicle['sensor_data']
        ))
        conn.commit()
        conn.close()

# -------------------------
# Insert Vehicle Check
# -------------------------
def insert_vehicle_check(vehicle, fuzzy_score, drl_q_values, drl_selected, final_selection):
    """
    vehicle: dict with keys vehicle_id, speed, location_x, location_y, connectivity, computation_power, sensor_data
    fuzzy_score: float
    drl_q_values: list/tuple [q_not_selected, q_selected]
    drl_selected: bool
    final_selection: bool
    """
    conn = create_connection()
    if conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO vehicle_checks
        (vehicle_id, speed, location_x, location_y, connectivity, computation_power, sensor_data,
         drl_q_not_selected, drl_q_selected, fuzzy_score, drl_selected, final_selection)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            vehicle['vehicle_id'], vehicle['speed'], vehicle['location_x'], vehicle['location_y'],
            vehicle['connectivity'], vehicle['computation_power'], vehicle['sensor_data'],
            float(drl_q_values[0]), float(drl_q_values[1]), float(fuzzy_score),
            bool(drl_selected), bool(final_selection)
        ))
        conn.commit()
        conn.close()

# -------------------------
# Query Vehicle Checks
# -------------------------
def get_vehicle_checks(vehicle_id=None):
    conn = create_connection()
    results = []
    if conn:
        cursor = conn.cursor(dictionary=True)
        if vehicle_id:
            cursor.execute("SELECT * FROM vehicle_checks WHERE vehicle_id=%s ORDER BY check_time DESC", (vehicle_id,))
        else:
            cursor.execute("SELECT * FROM vehicle_checks ORDER BY check_time DESC")
        results = cursor.fetchall()
        conn.close()
    return results

# -------------------------
# Query Training Dataset
# -------------------------
def get_training_dataset():
    conn = create_connection()
    results = []
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM vehicle_dataset")
        results = cursor.fetchall()
        conn.close()
    return results

# -------------------------
# Example Usage
# -------------------------
if __name__ == "__main__":
    create_tables()
    
    # Example insert into training dataset
    vehicle = {
        'vehicle_id': 'TN30AT0978',
        'speed': 60,
        'location_x': 12.3,
        'location_y': 45.6,
        'connectivity': 0.8,
        'computation_power': 0.7,
        'sensor_data': 1
    }
    insert_vehicle_dataset(vehicle)
    
    # Example insert into vehicle check
    insert_vehicle_check(
        vehicle,
        fuzzy_score=0.48,
        drl_q_values=(0.2, 0.8),
        drl_selected=True,
        final_selection=True
    )
    
    # Query checks
    checks = get_vehicle_checks()
    print(checks)
