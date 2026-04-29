from typing import Dict, Tuple
from config import RISK_LEVELS, DETECT_CLASSES


HIGH_RISK_DEFECTS = [
    "绝缘子破损",
    "导线断股",
    "金具锈蚀",
    "塔材锈蚀"
]

MEDIUM_RISK_DEFECTS = [
    "风筝",
    "鸟巢",
    "树木隐患"
]


class RiskEvaluator:
    @staticmethod
    def evaluate(confidence: float, class_name: str, 
                 bbox: Tuple[int, int, int, int], 
                 image_size: Tuple[int, int] = (640, 640)) -> Dict:
        x1, y1, x2, y2 = bbox
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        bbox_area = bbox_width * bbox_height
        
        image_area = image_size[0] * image_size[1]
        area_ratio = bbox_area / image_area
        
        base_risk = RiskEvaluator._get_base_risk(class_name)
        
        confidence_factor = RiskEvaluator._get_confidence_factor(confidence)
        size_factor = RiskEvaluator._get_size_factor(area_ratio)
        
        risk_score = base_risk * confidence_factor * size_factor
        
        risk_level, risk_name, color = RiskEvaluator._score_to_level(risk_score)
        
        return {
            "risk_level": risk_level,
            "risk_name": risk_name,
            "risk_score": risk_score,
            "color": color
        }
    
    @staticmethod
    def _get_base_risk(class_name: str) -> float:
        if class_name in HIGH_RISK_DEFECTS:
            return 0.8
        elif class_name in MEDIUM_RISK_DEFECTS:
            return 0.5
        else:
            return 0.3
    
    @staticmethod
    def _get_confidence_factor(confidence: float) -> float:
        if confidence >= 0.9:
            return 1.2
        elif confidence >= 0.7:
            return 1.0
        elif confidence >= 0.5:
            return 0.9
        else:
            return 0.7
    
    @staticmethod
    def _get_size_factor(area_ratio: float) -> float:
        if area_ratio > 0.1:
            return 1.3
        elif area_ratio > 0.05:
            return 1.1
        elif area_ratio > 0.02:
            return 1.0
        else:
            return 0.9
    
    @staticmethod
    def _score_to_level(score: float) -> Tuple[str, str, Tuple[int, int, int]]:
        if score >= RISK_LEVELS["critical"]["threshold"]:
            return "critical", RISK_LEVELS["critical"]["name"], RISK_LEVELS["critical"]["color"]
        elif score >= RISK_LEVELS["high"]["threshold"]:
            return "high", RISK_LEVELS["high"]["name"], RISK_LEVELS["high"]["color"]
        elif score >= RISK_LEVELS["medium"]["threshold"]:
            return "medium", RISK_LEVELS["medium"]["name"], RISK_LEVELS["medium"]["color"]
        else:
            return "low", RISK_LEVELS["low"]["name"], RISK_LEVELS["low"]["color"]
    
    @staticmethod
    def get_risk_color(risk_level: str) -> Tuple[int, int, int]:
        return RISK_LEVELS.get(risk_level, RISK_LEVELS["low"])["color"]
    
    @staticmethod
    def get_risk_name(risk_level: str) -> str:
        return RISK_LEVELS.get(risk_level, RISK_LEVELS["low"])["name"]
