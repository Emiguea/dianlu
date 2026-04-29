import os
import sqlite3
from datetime import datetime
from typing import List, Optional
from contextlib import contextmanager

from config import DB_PATH, DETECT_CLASSES
from .models import DetectionRecord, DefectRecord


class DatabaseManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._ensure_data_dir()
        self._init_db()

    def _ensure_data_dir(self):
        data_dir = os.path.dirname(DB_PATH)
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS detection_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    total_defects INTEGER DEFAULT 0,
                    high_risk_count INTEGER DEFAULT 0,
                    medium_risk_count INTEGER DEFAULT 0,
                    low_risk_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS defect_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detection_id INTEGER NOT NULL,
                    class_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    x1 INTEGER NOT NULL,
                    y1 INTEGER NOT NULL,
                    x2 INTEGER NOT NULL,
                    y2 INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (detection_id) REFERENCES detection_records (id)
                )
            ''')

            cursor.execute('CREATE INDEX IF NOT EXISTS idx_detection_created_at ON detection_records(created_at)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_defect_detection_id ON defect_records(detection_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_defect_risk_level ON defect_records(risk_level)')

            conn.commit()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def save_detection(self, file_path: str, file_name: str, file_type: str,
                      defects: List[dict]) -> int:
        high_count = sum(1 for d in defects if d['risk_level'] in ['high', 'critical'])
        medium_count = sum(1 for d in defects if d['risk_level'] == 'medium')
        low_count = sum(1 for d in defects if d['risk_level'] == 'low')

        created_at = datetime.now().isoformat()

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO detection_records 
                (file_path, file_name, file_type, total_defects, 
                 high_risk_count, medium_risk_count, low_risk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (file_path, file_name, file_type, len(defects),
                  high_count, medium_count, low_count, created_at))

            detection_id = cursor.lastrowid

            for defect in defects:
                cursor.execute('''
                    INSERT INTO defect_records
                    (detection_id, class_id, class_name, confidence,
                     x1, y1, x2, y2, risk_level, risk_name, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    detection_id,
                    defect['class_id'],
                    defect['class_name'],
                    defect['confidence'],
                    defect['x1'], defect['y1'], defect['x2'], defect['y2'],
                    defect['risk_level'],
                    defect['risk_name'],
                    created_at
                ))

            conn.commit()
            return detection_id

    def get_detection_by_id(self, detection_id: int) -> Optional[DetectionRecord]:
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute('SELECT * FROM detection_records WHERE id = ?', (detection_id,))
            row = cursor.fetchone()

            if not row:
                return None

            cursor.execute('SELECT * FROM defect_records WHERE detection_id = ?', (detection_id,))
            defect_rows = cursor.fetchall()

            defects = [
                DefectRecord(
                    id=dr['id'],
                    detection_id=dr['detection_id'],
                    class_id=dr['class_id'],
                    class_name=dr['class_name'],
                    confidence=dr['confidence'],
                    x1=dr['x1'], y1=dr['y1'], x2=dr['x2'], y2=dr['y2'],
                    risk_level=dr['risk_level'],
                    risk_name=dr['risk_name'],
                    created_at=datetime.fromisoformat(dr['created_at'])
                )
                for dr in defect_rows
            ]

            return DetectionRecord(
                id=row['id'],
                file_path=row['file_path'],
                file_name=row['file_name'],
                file_type=row['file_type'],
                total_defects=row['total_defects'],
                high_risk_count=row['high_risk_count'],
                medium_risk_count=row['medium_risk_count'],
                low_risk_count=row['low_risk_count'],
                created_at=datetime.fromisoformat(row['created_at']),
                defects=defects
            )

    def get_all_detections(self, limit: int = 100) -> List[DetectionRecord]:
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute('''
                SELECT * FROM detection_records 
                ORDER BY created_at DESC 
                LIMIT ?
            ''', (limit,))

            rows = cursor.fetchall()
            detections = []

            for row in rows:
                cursor.execute('SELECT * FROM defect_records WHERE detection_id = ?', (row['id'],))
                defect_rows = cursor.fetchall()

                defects = [
                    DefectRecord(
                        id=dr['id'],
                        detection_id=dr['detection_id'],
                        class_id=dr['class_id'],
                        class_name=dr['class_name'],
                        confidence=dr['confidence'],
                        x1=dr['x1'], y1=dr['y1'], x2=dr['x2'], y2=dr['y2'],
                        risk_level=dr['risk_level'],
                        risk_name=dr['risk_name'],
                        created_at=datetime.fromisoformat(dr['created_at'])
                    )
                    for dr in defect_rows
                ]

                detections.append(DetectionRecord(
                    id=row['id'],
                    file_path=row['file_path'],
                    file_name=row['file_name'],
                    file_type=row['file_type'],
                    total_defects=row['total_defects'],
                    high_risk_count=row['high_risk_count'],
                    medium_risk_count=row['medium_risk_count'],
                    low_risk_count=row['low_risk_count'],
                    created_at=datetime.fromisoformat(row['created_at']),
                    defects=defects
                ))

            return detections

    def get_detections_by_date_range(self, start_date: datetime, end_date: datetime) -> List[DetectionRecord]:
        start_str = start_date.isoformat()
        end_str = end_date.isoformat()

        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute('''
                SELECT * FROM detection_records 
                WHERE created_at >= ? AND created_at <= ?
                ORDER BY created_at DESC
            ''', (start_str, end_str))

            rows = cursor.fetchall()
            detections = []

            for row in rows:
                cursor.execute('SELECT * FROM defect_records WHERE detection_id = ?', (row['id'],))
                defect_rows = cursor.fetchall()

                defects = [
                    DefectRecord(
                        id=dr['id'],
                        detection_id=dr['detection_id'],
                        class_id=dr['class_id'],
                        class_name=dr['class_name'],
                        confidence=dr['confidence'],
                        x1=dr['x1'], y1=dr['y1'], x2=dr['x2'], y2=dr['y2'],
                        risk_level=dr['risk_level'],
                        risk_name=dr['risk_name'],
                        created_at=datetime.fromisoformat(dr['created_at'])
                    )
                    for dr in defect_rows
                ]

                detections.append(DetectionRecord(
                    id=row['id'],
                    file_path=row['file_path'],
                    file_name=row['file_name'],
                    file_type=row['file_type'],
                    total_defects=row['total_defects'],
                    high_risk_count=row['high_risk_count'],
                    medium_risk_count=row['medium_risk_count'],
                    low_risk_count=row['low_risk_count'],
                    created_at=datetime.fromisoformat(row['created_at']),
                    defects=defects
                ))

            return detections

    def delete_detection(self, detection_id: int) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute('DELETE FROM defect_records WHERE detection_id = ?', (detection_id,))
            cursor.execute('DELETE FROM detection_records WHERE id = ?', (detection_id,))

            conn.commit()
            return cursor.rowcount > 0

    def get_statistics(self) -> dict:
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute('SELECT COUNT(*) FROM detection_records')
            total_detections = cursor.fetchone()[0]

            cursor.execute('SELECT SUM(total_defects) FROM detection_records')
            total_defects = cursor.fetchone()[0] or 0

            cursor.execute('''
                SELECT SUM(high_risk_count), SUM(medium_risk_count), SUM(low_risk_count)
                FROM detection_records
            ''')
            row = cursor.fetchone()
            high_count = row[0] or 0
            medium_count = row[1] or 0
            low_count = row[2] or 0

            cursor.execute('''
                SELECT class_name, COUNT(*) as count
                FROM defect_records
                GROUP BY class_name
                ORDER BY count DESC
            ''')
            defect_types = {row[0]: row[1] for row in cursor.fetchall()}

            return {
                'total_detections': total_detections,
                'total_defects': total_defects,
                'high_risk_count': high_count,
                'medium_risk_count': medium_count,
                'low_risk_count': low_count,
                'defect_types': defect_types
            }
