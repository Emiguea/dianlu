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
    DETECT_CLASSES, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
)
from .preprocessor import ImagePreprocessor
from .risk_evaluator import RiskEvaluator


class YOLOv10Detector:
    def __init__(self, model_path: Optional[str] = None, 
                 confidence_threshold: float = CONFIDENCE_THRESHOLD,
                 iou_threshold: float = IOU_THRESHOLD,
                 device: str = 'cpu'):
        
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                "ultralytics 库未安装。请运行: pip install ultralytics"
            )
        
        self.model_path = model_path or MODEL_PATH
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        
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
            self.iou_threshold = iou
    
    def detect(self, image: np.ndarray, 
               preprocess: bool = True,
               with_risk: bool = True) -> List[Dict]:
        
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
                
                if with_risk:
                    risk_info = RiskEvaluator.evaluate(
                        confidence, class_name, (x1, y1, x2, y2), (w, h)
                    )
                    detection.update({
                        'risk_level': risk_info['risk_level'],
                        'risk_name': risk_info['risk_name'],
                        'risk_score': risk_info['risk_score'],
                        'color': risk_info['color']
                    })
                else:
                    detection['color'] = (0, 255, 0)
                
                detections.append(detection)
        
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections
    
    def detect_image_file(self, image_path: str,
                          with_risk: bool = True) -> Tuple[np.ndarray, List[Dict]]:
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像文件: {image_path}")
        
        detections = self.detect(image, with_risk=with_risk)
        
        return image, detections
    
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
            
            detections = self.detect(frame, with_risk=with_risk)
            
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
        
        return {
            'video_path': video_path,
            'total_frames': frame_count,
            'total_defects': total_defects,
            'high_risk_count': high_risk,
            'medium_risk_count': medium_risk,
            'low_risk_count': low_risk,
            'frame_detections': all_detections
        }
    
    def annotate_image(self, image: np.ndarray, detections: List[Dict],
                       show_confidence: bool = True,
                       show_risk: bool = True) -> np.ndarray:
        return ImagePreprocessor.draw_detections(
            image, detections, show_confidence=show_confidence, show_risk=show_risk
        )
