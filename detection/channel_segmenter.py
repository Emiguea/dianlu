import cv2
import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class ChannelSegment:
    mask: np.ndarray
    wire_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    tower_regions: List[Tuple[int, int, int, int]]
    insulator_regions: List[Tuple[int, int, int, int]]
    channel_roi: Tuple[int, int, int, int]


class ChannelSegmenter:
    WIRE_LOW_HSV = np.array([0, 0, 0])
    WIRE_HIGH_HSV = np.array([180, 50, 150])
    
    TOWER_LOW_HSV = np.array([0, 0, 50])
    TOWER_HIGH_HSV = np.array([180, 50, 200])
    
    INSULATOR_LOW_HSV = np.array([0, 0, 100])
    INSULATOR_HIGH_HSV = np.array([180, 80, 255])
    
    def __init__(self, enable_channel_filter: bool = True):
        self.enable_channel_filter = enable_channel_filter
    
    @staticmethod
    def enhance_wire_contrast(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        return enhanced
    
    @staticmethod
    def detect_wires(image: np.ndarray, 
                     rho: float = 1,
                     theta: float = np.pi / 180,
                     threshold: int = 50,
                     min_line_length: int = 100,
                     max_line_gap: int = 20) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        enhanced = ChannelSegmenter.enhance_wire_contrast(image)
        
        edges = cv2.Canny(enhanced, 50, 150, apertureSize=3)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        lines = cv2.HoughLinesP(edges, rho, theta, threshold, 
                                minLineLength=min_line_length, maxLineGap=max_line_gap)
        
        detected_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                detected_lines.append(((x1, y1), (x2, y2)))
        
        return detected_lines
    
    @staticmethod
    def filter_vertical_horizontal_lines(lines: List[Tuple[Tuple[int, int], Tuple[int, int]]],
                                         angle_threshold: float = 15.0) -> Tuple[List, List]:
        vertical_lines = []
        horizontal_lines = []
        
        for (pt1, pt2) in lines:
            x1, y1 = pt1
            x2, y2 = pt2
            
            dx = x2 - x1
            dy = y2 - y1
            
            if abs(dx) < 1e-6:
                angle = 90.0
            else:
                angle = abs(np.degrees(np.arctan(dy / dx)))
            
            if angle > (90 - angle_threshold) or angle < angle_threshold:
                if angle > 45:
                    vertical_lines.append((pt1, pt2))
                else:
                    horizontal_lines.append((pt1, pt2))
        
        return vertical_lines, horizontal_lines
    
    @staticmethod
    def detect_towers(image: np.ndarray,
                      min_area: int = 500,
                      max_area: int = 50000) -> List[Tuple[int, int, int, int]]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        tower_mask = cv2.inRange(hsv, ChannelSegmenter.TOWER_LOW_HSV, ChannelSegmenter.TOWER_HIGH_HSV)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        tower_mask = cv2.morphologyEx(tower_mask, cv2.MORPH_CLOSE, kernel)
        tower_mask = cv2.morphologyEx(tower_mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(tower_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        tower_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                x, y, w, h = cv2.boundingRect(contour)
                tower_regions.append((x, y, x + w, y + h))
        
        return tower_regions
    
    @staticmethod
    def detect_insulators(image: np.ndarray,
                          min_area: int = 100,
                          max_area: int = 5000) -> List[Tuple[int, int, int, int]]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        insulator_mask = cv2.inRange(hsv, ChannelSegmenter.INSULATOR_LOW_HSV, ChannelSegmenter.INSULATOR_HIGH_HSV)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        insulator_mask = cv2.morphologyEx(insulator_mask, cv2.MORPH_CLOSE, kernel)
        insulator_mask = cv2.morphologyEx(insulator_mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(insulator_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        insulator_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                x, y, w, h = cv2.boundingRect(contour)
                insulator_regions.append((x, y, x + w, y + h))
        
        return insulator_regions
    
    @staticmethod
    def create_channel_mask(image: np.ndarray,
                           wire_lines: List[Tuple[Tuple[int, int], Tuple[int, int]]],
                           tower_regions: List[Tuple[int, int, int, int]],
                           insulator_regions: List[Tuple[int, int, int, int]],
                           expansion_pixels: int = 50) -> np.ndarray:
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for (pt1, pt2) in wire_lines:
            x1, y1 = pt1
            x2, y2 = pt2
            
            cv2.line(mask, (x1, y1), (x2, y2), 255, expansion_pixels * 2)
        
        for (x1, y1, x2, y2) in tower_regions:
            cv2.rectangle(mask, (x1 - expansion_pixels, y1 - expansion_pixels),
                         (x2 + expansion_pixels, y2 + expansion_pixels), 255, -1)
        
        for (x1, y1, x2, y2) in insulator_regions:
            cv2.rectangle(mask, (x1 - expansion_pixels // 2, y1 - expansion_pixels // 2),
                         (x2 + expansion_pixels // 2, y2 + expansion_pixels // 2), 255, -1)
        
        if len(wire_lines) > 0 or len(tower_regions) > 0:
            all_x = []
            all_y = []
            
            for (pt1, pt2) in wire_lines:
                all_x.extend([pt1[0], pt2[0]])
                all_y.extend([pt1[1], pt2[1]])
            
            for (x1, y1, x2, y2) in tower_regions:
                all_x.extend([x1, x2])
                all_y.extend([y1, y2])
            
            if all_x and all_y:
                min_x = max(0, min(all_x) - expansion_pixels * 2)
                max_x = min(w, max(all_x) + expansion_pixels * 2)
                min_y = max(0, min(all_y) - expansion_pixels)
                max_y = min(h, max(all_y) + expansion_pixels)
                
                cv2.rectangle(mask, (min_x, min_y), (max_x, max_y), 255, -1)
        
        return mask
    
    @staticmethod
    def get_channel_roi(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        coords = cv2.findNonZero(mask)
        if coords is None:
            return None
        
        x, y, w, h = cv2.boundingRect(coords)
        return (x, y, x + w, y + h)
    
    def segment(self, image: np.ndarray) -> ChannelSegment:
        if not self.enable_channel_filter:
            h, w = image.shape[:2]
            return ChannelSegment(
                mask=np.ones((h, w), dtype=np.uint8) * 255,
                wire_lines=[],
                tower_regions=[],
                insulator_regions=[],
                channel_roi=(0, 0, w, h)
            )
        
        wire_lines = self.detect_wires(image)
        
        tower_regions = self.detect_towers(image)
        
        insulator_regions = self.detect_insulators(image)
        
        mask = self.create_channel_mask(image, wire_lines, tower_regions, insulator_regions)
        
        channel_roi = self.get_channel_roi(mask)
        if channel_roi is None:
            h, w = image.shape[:2]
            channel_roi = (0, 0, w, h)
        
        return ChannelSegment(
            mask=mask,
            wire_lines=wire_lines,
            tower_regions=tower_regions,
            insulator_regions=insulator_regions,
            channel_roi=channel_roi
        )
    
    def is_in_channel(self, bbox: Tuple[int, int, int, int], 
                      channel_segment: ChannelSegment,
                      overlap_threshold: float = 0.3) -> Tuple[bool, float]:
        x1, y1, x2, y2 = bbox
        h, w = channel_segment.mask.shape[:2]
        
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        if x1 >= x2 or y1 >= y2:
            return False, 0.0
        
        bbox_mask = np.zeros_like(channel_segment.mask)
        cv2.rectangle(bbox_mask, (x1, y1), (x2, y2), 255, -1)
        
        overlap = cv2.bitwise_and(channel_segment.mask, bbox_mask)
        
        overlap_area = np.count_nonzero(overlap)
        bbox_area = (x2 - x1) * (y2 - y1)
        
        if bbox_area == 0:
            return False, 0.0
        
        overlap_ratio = overlap_area / bbox_area
        
        return overlap_ratio >= overlap_threshold, overlap_ratio
    
    def filter_detections_by_channel(self, 
                                      detections: List[Dict],
                                      channel_segment: ChannelSegment,
                                      overlap_threshold: float = 0.3) -> Tuple[List[Dict], List[Dict]]:
        if not self.enable_channel_filter:
            return detections, []
        
        in_channel = []
        filtered_out = []
        
        for det in detections:
            bbox = (det['x1'], det['y1'], det['x2'], det['y2'])
            is_in, ratio = self.is_in_channel(bbox, channel_segment, overlap_threshold)
            
            det_with_ratio = det.copy()
            det_with_ratio['channel_overlap'] = ratio
            
            if is_in:
                in_channel.append(det_with_ratio)
            else:
                filtered_out.append(det_with_ratio)
        
        return in_channel, filtered_out
    
    @staticmethod
    def draw_segmentation_overlay(image: np.ndarray,
                                   channel_segment: ChannelSegment,
                                   show_mask: bool = True,
                                   show_wires: bool = True,
                                   show_towers: bool = True,
                                   show_insulators: bool = True) -> np.ndarray:
        overlay = image.copy()
        
        if show_mask and channel_segment.mask is not None:
            colored_mask = np.zeros_like(overlay)
            colored_mask[channel_segment.mask > 0] = (0, 255, 0)
            overlay = cv2.addWeighted(overlay, 0.7, colored_mask, 0.3, 0)
        
        if show_wires:
            for (pt1, pt2) in channel_segment.wire_lines:
                cv2.line(overlay, pt1, pt2, (255, 0, 0), 2)
        
        if show_towers:
            for (x1, y1, x2, y2) in channel_segment.tower_regions:
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(overlay, "Tower", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        if show_insulators:
            for (x1, y1, x2, y2) in channel_segment.insulator_regions:
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(overlay, "Insulator", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        x1, y1, x2, y2 = channel_segment.channel_roi
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(overlay, "Channel ROI", (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        return overlay
