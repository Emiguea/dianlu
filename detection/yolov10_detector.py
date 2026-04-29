import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    YOLO = None

from config import (
    MODEL_PATH, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
    DETECT_CLASSES, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS,
    ENABLE_CHANNEL_FILTER, CHANNEL_OVERLAP_THRESHOLD,
    ENABLE_DISTANCE_ESTIMATION
)
from .preprocessor import ImagePreprocessor
from .risk_evaluator import RiskEvaluator
from .channel_segmenter import ChannelSegmenter, ChannelSegment
from .distance_estimator import DistanceEstimator, CameraCalibration


class YOLOv10Detector:
    def __init__(self, model_path: Optional[str] = None, 
                 confidence_threshold: float = CONFIDENCE_THRESHOLD,
                 iou_threshold: float = IOU_THRESHOLD,
                 device: str = 'cpu',
                 enable_channel_filter: bool = ENABLE_CHANNEL_FILTER,
                 enable_distance_estimation: bool = ENABLE_DISTANCE_ESTIMATION,
                 channel_overlap_threshold: float = CHANNEL_OVERLAP_THRESHOLD,
                 calibration: Optional[CameraCalibration] = None):
        
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                "ultralytics 库未安装。请运行: pip install ultralytics"
            )
        
        self.model_path = model_path or MODEL_PATH
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        
        self.enable_channel_filter = enable_channel_filter
        self.enable_distance_estimation = enable_distance_estimation
        self.channel_overlap_threshold = channel_overlap_threshold
        
        self.channel_segmenter = ChannelSegmenter(enable_channel_filter=enable_channel_filter)
        self.distance_estimator = DistanceEstimator(calibration=calibration)
        
        self.model = None
        self._load_model()
    
    def _load_model(self):
        model_file = Path(self.model_path)
        
        if model_file.exists():
            self.model = YOLO(str(model_file))
        else:
            print(f"模型文件 {self.model_path} 不存在，将下载默认模型...")
            self.model = YOLO('yolov10n.pt')
        
        self.model.to(self.device)
    
    def set_thresholds(self, confidence: Optional[float] = None,
                       iou: Optional[float] = None):
        if confidence is not None:
            self.confidence_threshold = confidence
        if iou is not None:
            self.iou_threshold = iou_threshold
    
    def _raw_detect(self, image: np.ndarray, 
                    preprocess: bool = True) -> List[Dict]:
        if self.model is None:
            raise RuntimeError("模型未加载")
        
        if preprocess:
            input_image = ImagePreprocessor.preprocess(image, to_rgb=True, normalize=False)
        else:
            input_image = image
        
        results = self.model(
            input_image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        detections = []
        h, w = image.shape[:2]
        
        for result in results:
            boxes = result.boxes
            
            if boxes is None:
                continue
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                class_name = DETECT_CLASSES.get(class_id, f"未知_{class_id}")
                
                detection = {
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': (x1, y1, x2, y2),
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                    'area': (x2 - x1) * (y2 - y1)
                }
                
                detections.append(detection)
        
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections
    
    def detect(self, image: np.ndarray, 
               preprocess: bool = True,
               with_risk: bool = True,
               return_segmentation: bool = False) -> Tuple[List[Dict], Optional[ChannelSegment]]:
        
        raw_detections = self._raw_detect(image, preprocess)
        
        channel_segment = None
        if self.enable_channel_filter or self.enable_distance_estimation:
            channel_segment = self.channel_segmenter.segment(image)
        
        filtered_detections = raw_detections
        filtered_out = []
        
        if self.enable_channel_filter and channel_segment is not None:
            filtered_detections, filtered_out = self.channel_segmenter.filter_detections_by_channel(
                raw_detections, channel_segment, self.channel_overlap_threshold
            )
        
        detections_with_distance = filtered_detections
        if self.enable_distance_estimation and channel_segment is not None:
            detections_with_distance = self.distance_estimator.estimate_multiple_distances(
                filtered_detections,
                channel_segment.wire_lines,
                channel_segment.tower_regions,
                channel_segment.insulator_regions
            )
        
        final_detections = []
        h, w = image.shape[:2]
        
        for det in detections_with_distance:
            detection = det.copy()
            
            if with_risk:
                distance_min_m = detection.get('distance_min_m')
                distance_avg_m = detection.get('distance_avg_m')
                wire_contact = detection.get('wire_contact', False)
                tower_contact = detection.get('tower_contact', False)
                is_above_crossarm = detection.get('is_above_crossarm', False)
                channel_overlap = detection.get('channel_overlap')
                
                risk_info = RiskEvaluator.evaluate_with_distance(
                    confidence=detection['confidence'],
                    class_name=detection['class_name'],
                    bbox=(detection['x1'], detection['y1'], detection['x2'], detection['y2']),
                    image_size=(w, h),
                    distance_min_m=distance_min_m,
                    distance_avg_m=distance_avg_m,
                    wire_contact=wire_contact,
                    tower_contact=tower_contact,
                    is_above_crossarm=is_above_crossarm,
                    channel_overlap=channel_overlap
                )
                
                detection.update({
                    'risk_level': risk_info['risk_level'],
                    'risk_name': risk_info['risk_name'],
                    'risk_score': risk_info['risk_score'],
                    'color': risk_info['color'],
                    'risk_reasons': risk_info.get('risk_reasons', []),
                    'distance_used': risk_info.get('distance_used', False)
                })
            else:
                detection['color'] = (0, 255, 0)
            
            if filtered_out:
                for f_det in filtered_out:
                    if f_det['class_name'] == detection['class_name'] and f_det['confidence'] == detection['confidence']:
                        detection['filtered_out'] = True
                        detection['filter_reason'] = '通道外检测'
                        break
            
            final_detections.append(detection)
        
        if return_segmentation:
            return final_detections, channel_segment
        return final_detections, None
    
    def detect_image_file(self, image_path: str,
                          with_risk: bool = True,
                          return_segmentation: bool = False) -> Tuple[np.ndarray, List[Dict], Optional[ChannelSegment]]:
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像文件: {image_path}")
        
        detections, segment = self.detect(
            image, with_risk=with_risk, return_segmentation=return_segmentation
        )
        
        return image, detections, segment
    
    def detect_video_file(self, video_path: str,
                          output_path: Optional[str] = None,
                          with_risk: bool = True,
                          callback=None) -> Dict:
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        all_detections = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            detections, _ = self.detect(frame, with_risk=with_risk)
            
            frame_info = {
                'frame_id': frame_count,
                'detections': detections
            }
            all_detections.append(frame_info)
            
            if writer:
                annotated = ImagePreprocessor.draw_detections(frame, detections)
                writer.write(annotated)
            
            if callback:
                callback(frame_count, total_frames, detections, frame)
            
            frame_count += 1
        
        cap.release()
        if writer:
            writer.release()
        
        total_defects = sum(len(fd['detections']) for fd in all_detections)
        high_risk = sum(
            sum(1 for d in fd['detections'] if d.get('risk_level') in ['high', 'critical'])
            for fd in all_detections
        )
        medium_risk = sum(
            sum(1 for d in fd['detections'] if d.get('risk_level') == 'medium')
            for fd in all_detections
        )
        low_risk = sum(
            sum(1 for d in fd['detections'] if d.get('risk_level') == 'low')
            for fd in all_detections
        )
        
        critical_risk = sum(
            sum(1 for d in fd['detections'] if d.get('risk_level') == 'critical')
            for fd in all_detections
        )
        
        return {
            'video_path': video_path,
            'total_frames': frame_count,
            'total_defects': total_defects,
            'critical_risk_count': critical_risk,
            'high_risk_count': high_risk,
            'medium_risk_count': medium_risk,
            'low_risk_count': low_risk,
            'frame_detections': all_detections
        }
    
    def annotate_image(self, image: np.ndarray, detections: List[Dict],
                       show_confidence: bool = True,
                       show_risk: bool = True,
                       show_distance: bool = True,
                       channel_segment: Optional[ChannelSegment] = None) -> np.ndarray:
        
        output = ImagePreprocessor.draw_detections(
            image, detections, show_confidence=show_confidence, show_risk=show_risk
        )
        
        if show_distance and self.enable_distance_estimation:
            for det in detections:
                if 'distance_min_m' in det:
                    wire_lines = channel_segment.wire_lines if channel_segment else []
                    output = self.distance_estimator.draw_distance_overlay(
                        output, det, wire_lines
                    )
        
        if channel_segment is not None:
            output = self.channel_segmenter.draw_segmentation_overlay(
                output, channel_segment,
                show_mask=False,
                show_wires=True,
                show_towers=True,
                show_insulators=True
            )
        
        return output
    
    def get_channel_segmenter(self) -> ChannelSegmenter:
        return self.channel_segmenter
    
    def get_distance_estimator(self) -> DistanceEstimator:
        return self.distance_estimator
