import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QScrollArea, QSizePolicy,
    QFrame, QHBoxLayout
)
from PyQt5.QtCore import Qt, QPoint, QRect, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont


class ImageViewer(QWidget):
    roi_selected = pyqtSignal(object)
    selection_cleared = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.image = None
        self.pixmap = None
        self.scale_factor = 1.0
        self.selection_start = None
        self.selection_end = None
        self.is_selecting = False
        self.current_detections = []
        self.show_labels = True
        self.show_confidence = True
        self.show_risk = True
        
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignCenter)
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setMouseTracking(True)
        self.image_label.installEventFilter(self)
        
        self.scroll_area.setWidget(self.image_label)
        layout.addWidget(self.scroll_area)
        
        self.setMinimumSize(640, 480)
    
    def eventFilter(self, source, event):
        if source is self.image_label:
            if event.type() == event.MouseButtonPress:
                if event.button() == Qt.LeftButton:
                    self.selection_start = event.pos()
                    self.selection_end = None
                    self.is_selecting = True
                elif event.button() == Qt.RightButton:
                    self.clear_selection()
            elif event.type() == event.MouseMove and self.is_selecting:
                self.selection_end = event.pos()
                self.update_display()
            elif event.type() == event.MouseButtonRelease:
                if event.button() == Qt.LeftButton and self.is_selecting:
                    self.is_selecting = False
                    if self.selection_start and self.selection_end:
                        if self.selection_start != self.selection_end:
                            roi = self._get_roi_coords()
                            if roi:
                                self.roi_selected.emit(roi)
                        else:
                            self.clear_selection()
        return super().eventFilter(source, event)
    
    def _get_roi_coords(self):
        if not self.pixmap or not self.selection_start or not self.selection_end:
            return None
        
        label_size = self.image_label.size()
        pixmap_size = self.pixmap.size()
        
        scaled_width = int(pixmap_size.width() * self.scale_factor)
        scaled_height = int(pixmap_size.height() * self.scale_factor)
        
        offset_x = (label_size.width() - scaled_width) // 2
        offset_y = (label_size.height() - scaled_height) // 2
        
        x1 = int((self.selection_start.x() - offset_x) / self.scale_factor)
        y1 = int((self.selection_start.y() - offset_y) / self.scale_factor)
        x2 = int((self.selection_end.x() - offset_x) / self.scale_factor)
        y2 = int((self.selection_end.y() - offset_y) / self.scale_factor)
        
        x1, x2 = sorted([x1, x2])
        y1, y2 = sorted([y1, y2])
        
        img_width = self.pixmap.width()
        img_height = self.pixmap.height()
        
        x1 = max(0, min(x1, img_width))
        x2 = max(0, min(x2, img_width))
        y1 = max(0, min(y1, img_height))
        y2 = max(0, min(y2, img_height))
        
        if x2 - x1 > 5 and y2 - y1 > 5:
            return (x1, y1, x2, y2)
        return None
    
    def set_image(self, image):
        if image is None:
            self.image = None
            self.pixmap = None
            self.image_label.clear()
            self.current_detections = []
            return
        
        if isinstance(image, np.ndarray):
            self.image = image.copy()
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]
            bytes_per_line = 3 * w
            q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.pixmap = QPixmap.fromImage(q_image)
        elif isinstance(image, QPixmap):
            self.pixmap = image
            self.image = self._qpixmap_to_numpy(image)
        else:
            return
        
        self.scale_factor = 1.0
        self.update_display()
    
    def _qpixmap_to_numpy(self, pixmap):
        image = pixmap.toImage()
        image = image.convertToFormat(QImage.Format_RGB888)
        width = image.width()
        height = image.height()
        
        ptr = image.bits()
        ptr.setsize(image.byteCount())
        arr = np.array(ptr).reshape(height, width, 3)
        return arr
    
    def set_detections(self, detections):
        self.current_detections = detections if detections else []
        self.update_display()
    
    def clear_selection(self):
        self.selection_start = None
        self.selection_end = None
        self.is_selecting = False
        self.update_display()
        self.selection_cleared.emit()
    
    def zoom_in(self):
        if self.pixmap:
            self.scale_factor *= 1.25
            self.update_display()
    
    def zoom_out(self):
        if self.pixmap:
            self.scale_factor /= 1.25
            self.update_display()
    
    def fit_to_view(self):
        if self.pixmap:
            label_size = self.scroll_area.viewport().size()
            pixmap_size = self.pixmap.size()
            
            scale_x = (label_size.width() - 20) / pixmap_size.width()
            scale_y = (label_size.height() - 20) / pixmap_size.height()
            
            self.scale_factor = min(scale_x, scale_y)
            self.update_display()
    
    def reset_zoom(self):
        self.scale_factor = 1.0
        self.update_display()
    
    def update_display(self):
        if not self.pixmap:
            return
        
        temp_pixmap = self.pixmap.copy()
        
        if self.current_detections and self.show_labels:
            temp_pixmap = self._draw_detections_on_pixmap(temp_pixmap)
        
        if self.selection_start and self.selection_end:
            temp_pixmap = self._draw_selection_on_pixmap(temp_pixmap)
        
        scaled_size = temp_pixmap.size() * self.scale_factor
        scaled_pixmap = temp_pixmap.scaled(
            scaled_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)
    
    def _draw_detections_on_pixmap(self, pixmap):
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        
        font = QFont("Microsoft YaHei", 10, QFont.Bold)
        painter.setFont(font)
        
        for det in self.current_detections:
            x1, y1, x2, y2 = det['bbox']
            color = det['color']
            
            q_color = QColor(*color)
            pen = QPen(q_color, 3)
            painter.setPen(pen)
            
            rect = QRect(x1, y1, x2 - x1, y2 - y1)
            painter.drawRect(rect)
            
            label = det['class_name']
            if self.show_confidence:
                label += f' {det["confidence"]:.2f}'
            if self.show_risk and 'risk_name' in det:
                label += f' [{det["risk_name"]}]'
            
            fm = painter.fontMetrics()
            label_width = fm.horizontalAdvance(label)
            label_height = fm.height()
            
            fill_rect = QRect(x1, y1 - label_height - 5, label_width + 10, label_height + 5)
            painter.fillRect(fill_rect, q_color)
            
            text_color = QColor(255, 255, 255) if sum(color) < 400 else QColor(0, 0, 0)
            painter.setPen(text_color)
            painter.drawText(x1 + 5, y1 - 5, label)
        
        painter.end()
        return pixmap
    
    def _draw_selection_on_pixmap(self, pixmap):
        if not self.selection_start or not self.selection_end:
            return pixmap
        
        painter = QPainter(pixmap)
        
        label_size = self.image_label.size()
        pixmap_size = pixmap.size()
        
        scaled_width = int(pixmap_size.width() * self.scale_factor)
        scaled_height = int(pixmap_size.height() * self.scale_factor)
        
        offset_x = (label_size.width() - scaled_width) // 2
        offset_y = (label_size.height() - scaled_height) // 2
        
        x1 = int((self.selection_start.x() - offset_x) / self.scale_factor)
        y1 = int((self.selection_start.y() - offset_y) / self.scale_factor)
        x2 = int((self.selection_end.x() - offset_x) / self.scale_factor)
        y2 = int((self.selection_end.y() - offset_y) / self.scale_factor)
        
        x1, x2 = sorted([x1, x2])
        y1, y2 = sorted([y1, y2])
        
        pen = QPen(QColor(0, 255, 0), 2, Qt.DashLine)
        painter.setPen(pen)
        
        rect = QRect(x1, y1, x2 - x1, y2 - y1)
        painter.drawRect(rect)
        
        painter.end()
        return pixmap
