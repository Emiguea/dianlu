from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional


@dataclass
class DefectRecord:
    id: Optional[int]
    detection_id: int
    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    risk_level: str
    risk_name: str
    created_at: Optional[datetime]

    @property
    def bbox(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self):
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass
class DetectionRecord:
    id: Optional[int]
    file_path: str
    file_name: str
    file_type: str
    total_defects: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    created_at: Optional[datetime]
    defects: List[DefectRecord]

    @property
    def risk_summary(self):
        return {
            "high": self.high_risk_count,
            "medium": self.medium_risk_count,
            "low": self.low_risk_count
        }
