import cv2
import numpy as np
from typing import Tuple, Optional


class ImagePreprocessor:
    @staticmethod
    def preprocess(image: np.ndarray, target_size: Tuple[int, int] = (640, 640),
                   normalize: bool = True, to_rgb: bool = True) -> np.ndarray:
        processed = image.copy()
        
        if to_rgb and len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        
        processed = ImagePreprocessor.resize_with_pad(processed, target_size)
        
        if normalize:
            processed = processed.astype(np.float32) / 255.0
        
        return processed
    
    @staticmethod
    def resize_with_pad(image: np.ndarray, target_size: Tuple[int, int],
                        pad_color: Tuple[int, int, int] = (114, 114, 114)) -> np.ndarray:
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2
        
        if len(resized.shape) == 2:
            padded = np.full((target_h, target_w), pad_color[0], dtype=np.uint8)
        else:
            padded = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
        
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        
        return padded
    
    @staticmethod
    def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0,
                         tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            l = clahe.apply(l)
            
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            enhanced = clahe.apply(image)
        
        return enhanced
    
    @staticmethod
    def reduce_noise(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    @staticmethod
    def sharpen(image: np.ndarray) -> np.ndarray:
        kernel = np.array([[-1, -1, -1],
                          [-1, 9, -1],
                          [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)
    
    @staticmethod
    def adjust_brightness_contrast(image: np.ndarray, brightness: float = 0.0,
                                    contrast: float = 1.0) -> np.ndarray:
        adjusted = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
        return adjusted
    
    @staticmethod
    def draw_detections(image: np.ndarray, detections: list, 
                        show_confidence: bool = True,
                        show_risk: bool = True) -> np.ndarray:
        output = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']
            color = det['color']
            risk_name = det.get('risk_name', '')
            
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            label = class_name
            if show_confidence:
                label += f' {confidence:.2f}'
            if show_risk and risk_name:
                label += f' [{risk_name}]'
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2
            
            (label_width, label_height), baseline = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )
            
            cv2.rectangle(output, 
                         (x1, y1 - label_height - 10), 
                         (x1 + label_width, y1), 
                         color, -1)
            
            text_color = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
            cv2.putText(output, label, (x1, y1 - 5),
                       font, font_scale, text_color, font_thickness)
        
        return output
    
    @staticmethod
    def draw_roi(image: np.ndarray, bbox: Tuple[int, int, int, int],
                 color: Tuple[int, int, int] = (0, 255, 0),
                 thickness: int = 2) -> np.ndarray:
        output = image.copy()
        x1, y1, x2, y2 = bbox
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        return output
