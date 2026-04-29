import cv2
import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
import json
import os


@dataclass
class CameraCalibration:
    focal_length_px: float
    sensor_width_mm: float = 36.0
    sensor_height_mm: float = 24.0
    image_width_px: int = 640
    image_height_px: int = 640
    fx: float = 500.0
    fy: float = 500.0
    cx: float = 320.0
    cy: float = 320.0
    working_distance_m: float = 10.0
    default_meters_per_pixel: float = 0.01
    dist_coeffs: np.ndarray = None
    
    def __post_init__(self):
        if self.dist_coeffs is None:
            self.dist_coeffs = np.zeros((4, 1), dtype=np.float32)
    
    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float32)
    
    def calculate_meters_per_pixel(self, distance_m: Optional[float] = None) -> float:
        if distance_m is None:
            distance_m = self.working_distance_m
        
        if self.focal_length_px <= 0 or self.sensor_width_mm <= 0:
            return self.default_meters_per_pixel
        
        fov_width_m = (distance_m * self.sensor_width_mm) / (self.focal_length_px * 1000.0)
        
        if self.image_width_px <= 0:
            return self.default_meters_per_pixel
        
        meters_per_pixel = fov_width_m / self.image_width_px
        
        return meters_per_pixel
    
    def to_dict(self) -> Dict:
        return {
            'focal_length_px': self.focal_length_px,
            'sensor_width_mm': self.sensor_width_mm,
            'sensor_height_mm': self.sensor_height_mm,
            'image_width_px': self.image_width_px,
            'image_height_px': self.image_height_px,
            'fx': self.fx,
            'fy': self.fy,
            'cx': self.cx,
            'cy': self.cy,
            'working_distance_m': self.working_distance_m,
            'default_meters_per_pixel': self.default_meters_per_pixel
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'CameraCalibration':
        return cls(
            focal_length_px=data.get('focal_length_px', 500.0),
            sensor_width_mm=data.get('sensor_width_mm', 36.0),
            sensor_height_mm=data.get('sensor_height_mm', 24.0),
            image_width_px=data.get('image_width_px', 640),
            image_height_px=data.get('image_height_px', 640),
            fx=data.get('fx', 500.0),
            fy=data.get('fy', 500.0),
            cx=data.get('cx', 320.0),
            cy=data.get('cy', 320.0),
            working_distance_m=data.get('working_distance_m', 10.0),
            default_meters_per_pixel=data.get('default_meters_per_pixel', 0.01)
        )


@dataclass
class DistanceEstimate:
    min_distance_m: float
    max_distance_m: float
    avg_distance_m: float
    pixel_distance: float
    wire_contact: bool
    tower_contact: bool
    is_above_crossarm: bool = False
    meters_per_pixel_used: float = 0.01
    calibration_method: str = "default"


class DistanceEstimator:
    STANDARD_WIRE_DIAMETER_M = 0.025
    STANDARD_TOWER_WIDTH_M = 0.5
    STANDARD_INSULATOR_LENGTH_M = 0.3
    
    def __init__(self, calibration: Optional[CameraCalibration] = None):
        self.calibration = calibration or CameraCalibration()
        self._reference_object_cache: Dict[str, Tuple[float, float]] = {}
    
    def load_calibration(self, file_path: str) -> bool:
        if not os.path.exists(file_path):
            return False
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.calibration = CameraCalibration.from_dict(data)
            return True
        except Exception:
            return False
    
    def save_calibration(self, file_path: str) -> bool:
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.calibration.to_dict(), f, indent=2)
            return True
        except Exception:
            return False
    
    def set_working_distance(self, distance_m: float):
        if distance_m > 0:
            self.calibration.working_distance_m = distance_m
    
    def set_default_meters_per_pixel(self, meters_per_pixel: float):
        if meters_per_pixel > 0:
            self.calibration.default_meters_per_pixel = meters_per_pixel
    
    def estimate_object_distance(self, 
                                  object_size_px: float,
                                  object_size_m: float) -> Optional[float]:
        if object_size_px <= 0 or object_size_m <= 0:
            return None
        
        if self.calibration.focal_length_px <= 0:
            return None
        
        distance_m = (self.calibration.focal_length_px * object_size_m * 1000.0) / object_size_px
        distance_m = distance_m / 1000.0
        
        return distance_m
    
    def get_meters_per_pixel(self, 
                              reference_object_size_px: Optional[float] = None,
                              reference_object_size_m: float = STANDARD_WIRE_DIAMETER_M,
                              working_distance_m: Optional[float] = None) -> Tuple[float, str]:
        if reference_object_size_px and reference_object_size_px > 0:
            meters_per_pixel = reference_object_size_m / reference_object_size_px
            return meters_per_pixel, "reference_object"
        
        if working_distance_m is None:
            working_distance_m = self.calibration.working_distance_m
        
        if self.calibration.focal_length_px > 0 and self.calibration.sensor_width_mm > 0:
            meters_per_pixel = self.calibration.calculate_meters_per_pixel(working_distance_m)
            return meters_per_pixel, "focal_length"
        
        return self.calibration.default_meters_per_pixel, "default"
    
    def pixels_to_meters(self, pixel_distance: float,
                         reference_object_size_px: Optional[float] = None,
                         reference_object_size_m: float = STANDARD_WIRE_DIAMETER_M,
                         working_distance_m: Optional[float] = None) -> Tuple[float, str]:
        if pixel_distance <= 0:
            return 0.0, "zero_distance"
        
        meters_per_pixel, method = self.get_meters_per_pixel(
            reference_object_size_px,
            reference_object_size_m,
            working_distance_m
        )
        
        actual_distance_m = pixel_distance * meters_per_pixel
        
        return actual_distance_m, method
    
    @staticmethod
    def point_to_line_distance(point: Tuple[int, int],
                                line_start: Tuple[int, int],
                                line_end: Tuple[int, int]) -> float:
        x0, y0 = point
        x1, y1 = line_start
        x2, y2 = line_end
        
        numerator = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
        denominator = np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
        
        if denominator < 1e-6:
            return np.sqrt((x0 - x1) ** 2 + (y0 - y1) ** 2)
        
        return numerator / denominator
    
    @staticmethod
    def point_to_segment_distance(point: Tuple[int, int],
                                   segment_start: Tuple[int, int],
                                   segment_end: Tuple[int, int]) -> Tuple[float, Tuple[int, int]]:
        x0, y0 = point
        x1, y1 = segment_start
        x2, y2 = segment_end
        
        dx = x2 - x1
        dy = y2 - y1
        
        if dx == 0 and dy == 0:
            dist = np.sqrt((x0 - x1) ** 2 + (y0 - y1) ** 2)
            return dist, (x1, y1)
        
        t = ((x0 - x1) * dx + (y0 - y1) * dy) / (dx * dx + dy * dy)
        t = max(0, min(1, t))
        
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy
        
        dist = np.sqrt((x0 - closest_x) ** 2 + (y0 - closest_y) ** 2)
        
        return dist, (int(closest_x), int(closest_y))
    
    @staticmethod
    def bbox_to_lines_min_distance(bbox: Tuple[int, int, int, int],
                                    lines: List[Tuple[Tuple[int, int], Tuple[int, int]]]) -> Tuple[float, List[float]]:
        x1, y1, x2, y2 = bbox
        
        bbox_center = ((x1 + x2) // 2, (y1 + y2) // 2)
        
        bbox_corners = [
            (x1, y1), (x2, y1), (x1, y2), (x2, y2),
            bbox_center,
            ((x1 + x2) // 2, y1),
            ((x1 + x2) // 2, y2),
            (x1, (y1 + y2) // 2),
            (x2, (y1 + y2) // 2)
        ]
        
        all_distances = []
        
        for line in lines:
            for point in bbox_corners:
                dist, _ = DistanceEstimator.point_to_segment_distance(point, line[0], line[1])
                all_distances.append(dist)
        
        if not all_distances:
            return float('inf'), []
        
        return min(all_distances), all_distances
    
    @staticmethod
    def bbox_to_bboxes_distance(bbox1: Tuple[int, int, int, int],
                                 bboxes2: List[Tuple[int, int, int, int]]) -> Tuple[float, List[float]]:
        x1_1, y1_1, x2_1, y2_1 = bbox1
        center1 = ((x1_1 + x2_1) // 2, (y1_1 + y2_1) // 2)
        
        all_distances = []
        
        for bbox2 in bboxes2:
            x1_2, y1_2, x2_2, y2_2 = bbox2
            center2 = ((x1_2 + x2_2) // 2, (y1_2 + y2_2) // 2)
            
            if DistanceEstimator.bboxes_overlap(bbox1, bbox2):
                all_distances.append(0.0)
            else:
                dx = max(x1_2 - x2_1, x1_1 - x2_2, 0)
                dy = max(y1_2 - y2_1, y1_1 - y2_2, 0)
                dist = np.sqrt(dx * dx + dy * dy)
                all_distances.append(dist)
        
        if not all_distances:
            return float('inf'), []
        
        return min(all_distances), all_distances
    
    @staticmethod
    def bboxes_overlap(bbox1: Tuple[int, int, int, int],
                       bbox2: Tuple[int, int, int, int]) -> bool:
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        return x1_1 < x2_2 and x1_2 < x2_1 and y1_1 < y2_2 and y1_2 < y2_1
    
    @staticmethod
    def is_above_crossarm(bbox: Tuple[int, int, int, int],
                          tower_regions: List[Tuple[int, int, int, int]]) -> bool:
        if not tower_regions:
            return False
        
        x1_det, y1_det, x2_det, y2_det = bbox
        det_center_y = (y1_det + y2_det) // 2
        
        for tower_bbox in tower_regions:
            x1_t, y1_t, x2_t, y2_t = tower_bbox
            
            det_in_tower_x = (x1_det >= x1_t and x1_det <= x2_t) or \
                             (x2_det >= x1_t and x2_det <= x2_t) or \
                             (x1_t >= x1_det and x1_t <= x2_det)
            
            if det_in_tower_x:
                tower_mid_y = (y1_t + y2_t) // 2
                
                if det_center_y < tower_mid_y:
                    return True
        
        return False
    
    def estimate_distance(self,
                          detection_bbox: Tuple[int, int, int, int],
                          wire_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]],
                          tower_regions: List[Tuple[int, int, int, int]],
                          insulator_regions: List[Tuple[int, int, int, int]],
                          reference_size_px: Optional[float] = None,
                          reference_size_m: float = STANDARD_WIRE_DIAMETER_M,
                          working_distance_m: Optional[float] = None) -> DistanceEstimate:
        wire_dist_px, all_wire_dists = self.bbox_to_lines_min_distance(detection_bbox, wire_lines)
        tower_dist_px, all_tower_dists = self.bbox_to_bboxes_distance(detection_bbox, tower_regions)
        insulator_dist_px, all_insulator_dists = self.bbox_to_bboxes_distance(detection_bbox, insulator_regions)
        
        all_dists_px = []
        if all_wire_dists:
            all_dists_px.extend(all_wire_dists)
        if all_tower_dists:
            all_dists_px.extend(all_tower_dists)
        if all_insulator_dists:
            all_dists_px.extend(all_insulator_dists)
        
        if not all_dists_px:
            all_dists_px = [1000.0]
        
        min_dist_px = min(all_dists_px)
        max_dist_px = max(all_dists_px)
        avg_dist_px = sum(all_dists_px) / len(all_dists_px)
        
        meters_per_pixel, method = self.get_meters_per_pixel(
            reference_size_px, reference_size_m, working_distance_m
        )
        
        min_dist_m = min_dist_px * meters_per_pixel
        max_dist_m = max_dist_px * meters_per_pixel
        avg_dist_m = avg_dist_px * meters_per_pixel
        
        wire_contact = wire_dist_px < 5.0
        tower_contact = tower_dist_px < 5.0
        
        is_above_crossarm = self.is_above_crossarm(detection_bbox, tower_regions)
        
        return DistanceEstimate(
            min_distance_m=min_dist_m,
            max_distance_m=max_dist_m,
            avg_distance_m=avg_dist_m,
            pixel_distance=min_dist_px,
            wire_contact=wire_contact,
            tower_contact=tower_contact,
            is_above_crossarm=is_above_crossarm,
            meters_per_pixel_used=meters_per_pixel,
            calibration_method=method
        )
    
    def estimate_multiple_distances(self,
                                     detections: List[Dict],
                                     wire_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]],
                                     tower_regions: List[Tuple[int, int, int, int]],
                                     insulator_regions: List[Tuple[int, int, int, int]],
                                     reference_size_px: Optional[float] = None,
                                     reference_size_m: float = STANDARD_WIRE_DIAMETER_M,
                                     working_distance_m: Optional[float] = None) -> List[Dict]:
        results = []
        
        for det in detections:
            bbox = (det['x1'], det['y1'], det['x2'], det['y2'])
            
            distance_est = self.estimate_distance(
                bbox, wire_lines, tower_regions, insulator_regions,
                reference_size_px, reference_size_m, working_distance_m
            )
            
            det_with_distance = det.copy()
            det_with_distance.update({
                'distance_min_m': distance_est.min_distance_m,
                'distance_max_m': distance_est.max_distance_m,
                'distance_avg_m': distance_est.avg_distance_m,
                'pixel_distance': distance_est.pixel_distance,
                'wire_contact': distance_est.wire_contact,
                'tower_contact': distance_est.tower_contact,
                'is_above_crossarm': distance_est.is_above_crossarm,
                'meters_per_pixel': distance_est.meters_per_pixel_used,
                'calibration_method': distance_est.calibration_method
            })
            
            results.append(det_with_distance)
        
        return results
    
    @staticmethod
    def draw_distance_overlay(image: np.ndarray,
                               detection: Dict,
                               wire_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]],
                               color: Tuple[int, int, int] = (0, 255, 255)) -> np.ndarray:
        overlay = image.copy()
        
        x1, y1, x2, y2 = detection['x1'], detection['y1'], detection['x2'], detection['y2']
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        distance_m = detection.get('distance_min_m', 0)
        wire_contact = detection.get('wire_contact', False)
        is_above_crossarm = detection.get('is_above_crossarm', False)
        calibration_method = detection.get('calibration_method', 'default')
        
        if wire_contact:
            status_text = "CONTACT!"
            text_color = (0, 0, 255)
        else:
            status_text = f"{distance_m:.2f}m"
            text_color = color
        
        label = f"Dist: {status_text}"
        if is_above_crossarm:
            label += " [ABOVE]"
        if calibration_method != 'default':
            label += f" [{calibration_method}]"
        
        cv2.putText(overlay, label, (x1, y1 - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
        
        if wire_lines:
            min_dist = float('inf')
            closest_point = None
            closest_line_start = None
            closest_line_end = None
            
            bbox_corners = [
                (x1, y1), (x2, y1), (x1, y2), (x2, y2),
                (center_x, center_y),
                ((x1 + x2) // 2, y1),
                ((x1 + x2) // 2, y2),
                (x1, (y1 + y2) // 2),
                (x2, (y1 + y2) // 2)
            ]
            
            for line in wire_lines:
                for point in bbox_corners:
                    dist, closest_pt = DistanceEstimator.point_to_segment_distance(point, line[0], line[1])
                    if dist < min_dist:
                        min_dist = dist
                        closest_point = closest_pt
                        closest_line_start = line[0]
                        closest_line_end = line[1]
            
            if closest_point is not None:
                cv2.line(overlay, (center_x, center_y), closest_point, color, 1, cv2.LINE_AA)
                cv2.circle(overlay, closest_point, 5, color, -1)
        
        return overlay
