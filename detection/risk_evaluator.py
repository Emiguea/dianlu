from typing import Dict, Tuple, Optional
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

CRITICAL_DISTANCE_M = 0.5
WARNING_DISTANCE_M = 1.0
CAUTION_DISTANCE_M = 2.0


class RiskEvaluator:
    @staticmethod
    def evaluate_with_distance(
        confidence: float,
        class_name: str,
        bbox: Tuple[int, int, int, int],
        image_size: Tuple[int, int] = (640, 640),
        distance_min_m: Optional[float] = None,
        distance_avg_m: Optional[float] = None,
        wire_contact: bool = False,
        tower_contact: bool = False,
        is_above_crossarm: bool = False,
        channel_overlap: Optional[float] = None
    ) -> Dict:
        x1, y1, x2, y2 = bbox
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        bbox_area = bbox_width * bbox_height
        
        image_area = image_size[0] * image_size[1]
        area_ratio = bbox_area / image_area
        
        base_risk = RiskEvaluator._get_base_risk(class_name)
        
        confidence_factor = RiskEvaluator._get_confidence_factor(confidence)
        size_factor = RiskEvaluator._get_size_factor(area_ratio)
        
        distance_factor = 1.0
        distance_bonus = 0.0
        risk_reason = []
        
        if class_name == "风筝":
            if wire_contact:
                distance_factor = 2.0
                risk_reason.append("风筝挂线接触")
            elif distance_min_m is not None:
                if distance_min_m < CRITICAL_DISTANCE_M:
                    distance_factor = 1.8
                    risk_reason.append(f"风筝距导线{distance_min_m:.2f}m<0.5m")
                elif distance_min_m < WARNING_DISTANCE_M:
                    distance_factor = 1.4
                    risk_reason.append(f"风筝距导线{distance_min_m:.2f}m<1.0m")
                elif distance_min_m < CAUTION_DISTANCE_M:
                    distance_factor = 1.1
                    risk_reason.append(f"风筝距导线{distance_min_m:.2f}m<2.0m")
        
        elif class_name == "鸟巢":
            if is_above_crossarm:
                distance_factor = 0.8
                risk_reason.append("鸟巢在横担上方-一般")
            elif tower_contact:
                distance_factor = 1.2
                risk_reason.append("鸟巢接触杆塔")
            elif distance_min_m is not None:
                if distance_min_m < WARNING_DISTANCE_M:
                    distance_factor = 1.3
                    risk_reason.append(f"鸟巢距杆塔{distance_min_m:.2f}m")
        
        elif class_name == "树木隐患":
            if distance_min_m is not None:
                if distance_min_m < CRITICAL_DISTANCE_M:
                    distance_factor = 1.7
                    risk_reason.append(f"树木距导线{distance_min_m:.2f}m<0.5m")
                elif distance_min_m < WARNING_DISTANCE_M:
                    distance_factor = 1.3
                    risk_reason.append(f"树木距导线{distance_min_m:.2f}m<1.0m")
        
        elif class_name in HIGH_RISK_DEFECTS:
            if distance_min_m is not None and distance_min_m < WARNING_DISTANCE_M:
                distance_factor = 1.2
                risk_reason.append(f"缺陷位于关键区域")
        
        if channel_overlap is not None:
            if channel_overlap < 0.3:
                distance_factor *= 0.7
                risk_reason.append(f"通道重叠率{channel_overlap:.1%}较低")
        
        risk_score = base_risk * confidence_factor * size_factor * distance_factor
        risk_score = min(1.0, risk_score)
        
        risk_level, risk_name, color = RiskEvaluator._score_to_level(risk_score)
        
        if class_name == "风筝" and wire_contact:
            risk_level = "critical"
            risk_name = RISK_LEVELS["critical"]["name"]
            color = RISK_LEVELS["critical"]["color"]
            risk_score = 1.0
        elif class_name == "风筝" and distance_min_m is not None and distance_min_m < CRITICAL_DISTANCE_M:
            risk_level = "critical"
            risk_name = RISK_LEVELS["critical"]["name"]
            color = RISK_LEVELS["critical"]["color"]
        elif class_name == "鸟巢" and is_above_crossarm:
            risk_level = "medium"
            risk_name = RISK_LEVELS["medium"]["name"]
            color = RISK_LEVELS["medium"]["color"]
        
        return {
            "risk_level": risk_level,
            "risk_name": risk_name,
            "risk_score": risk_score,
            "color": color,
            "risk_reasons": risk_reason,
            "distance_used": distance_min_m is not None
        }
    
    @staticmethod
    def evaluate(confidence: float, class_name: str, 
                 bbox: Tuple[int, int, int, int], 
                 image_size: Tuple[int, int] = (640, 640)) -> Dict:
        return RiskEvaluator.evaluate_with_distance(
            confidence=confidence,
            class_name=class_name,
            bbox=bbox,
            image_size=image_size,
            distance_min_m=None,
            distance_avg_m=None,
            wire_contact=False,
            tower_contact=False,
            is_above_crossarm=False,
            channel_overlap=None
        )
    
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
    
    @staticmethod
    def get_risk_description(risk_level: str) -> str:
        descriptions = {
            "critical": "紧急隐患 - 需要立即处理",
            "high": "高风险隐患 - 需要尽快处理",
            "medium": "一般隐患 - 需要定期检查",
            "low": "低风险 - 记录观察即可"
        }
        return descriptions.get(risk_level, "未知风险等级")
