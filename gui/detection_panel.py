import threading
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QSlider, QLabel, QSpinBox,
    QCheckBox, QComboBox, QProgressBar, QFileDialog,
    QMessageBox, QSplitter, QTableWidget, QTableWidgetItem,
    QHeaderView, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QFont

from config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, CONFIDENCE_THRESHOLD, IOU_THRESHOLD
from database import DatabaseManager


class DetectionThread(QThread):
    progress_updated = pyqtSignal(int, int)
    detection_finished = pyqtSignal(object, object)
    error_occurred = pyqtSignal(str)

    def __init__(self, detector, file_path, file_type, confidence, iou):
        super().__init__()
        self.detector = detector
        self.file_path = file_path
        self.file_type = file_type
        self.confidence = confidence
        self.iou = iou
        self._is_running = threading.Event()
        self._is_running.set()
    
    @property
    def is_running(self):
        return self._is_running.is_set()
    
    def run(self):
        try:
            self.detector.set_thresholds(self.confidence, self.iou)
            
            if self.file_type == 'image':
                image, detections = self.detector.detect_image_file(self.file_path)
                self.detection_finished.emit(image, detections)
            else:
                def video_callback(frame, total, dets, img):
                    if not self._is_running.is_set():
                        return
                    self.progress_updated.emit(frame, total)
                
                result = self.detector.detect_video_file(
                    self.file_path, callback=video_callback
                )
                self.detection_finished.emit(None, result)
                
        except Exception as e:
            self.error_occurred.emit(str(e))
    
    def stop(self):
        self._is_running.clear()


class DetectionPanel(QWidget):
    file_loaded = pyqtSignal(str, str)
    detection_started = pyqtSignal()
    detection_completed = pyqtSignal(object, object)
    save_requested = pyqtSignal()

    def __init__(self, detector, parent=None):
        super().__init__(parent)
        
        self.detector = detector
        self.current_file_path = None
        self.current_file_type = None
        self.current_image = None
        self.current_detections = []
        self.detection_thread = None
        self.db_manager = DatabaseManager()
        
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        file_group = QGroupBox("文件操作")
        file_layout = QVBoxLayout(file_group)
        
        btn_layout = QHBoxLayout()
        
        self.btn_load_image = QPushButton("导入图像")
        self.btn_load_image.setMinimumHeight(35)
        self.btn_load_image.clicked.connect(self._load_image)
        
        self.btn_load_video = QPushButton("导入视频")
        self.btn_load_video.setMinimumHeight(35)
        self.btn_load_video.clicked.connect(self._load_video)
        
        btn_layout.addWidget(self.btn_load_image)
        btn_layout.addWidget(self.btn_load_video)
        
        file_layout.addLayout(btn_layout)
        
        self.lbl_file_info = QLabel("未加载文件")
        self.lbl_file_info.setStyleSheet("color: gray;")
        file_layout.addWidget(self.lbl_file_info)
        
        layout.addWidget(file_group)
        
        settings_group = QGroupBox("检测参数")
        settings_layout = QVBoxLayout(settings_group)
        
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("置信度阈值:"))
        
        self.slider_conf = QSlider(Qt.Horizontal)
        self.slider_conf.setMinimum(10)
        self.slider_conf.setMaximum(95)
        self.slider_conf.setValue(int(CONFIDENCE_THRESHOLD * 100))
        self.slider_conf.valueChanged.connect(self._update_conf_label)
        
        self.lbl_conf_value = QLabel(f"{CONFIDENCE_THRESHOLD:.2f}")
        self.lbl_conf_value.setMinimumWidth(50)
        
        conf_layout.addWidget(self.slider_conf)
        conf_layout.addWidget(self.lbl_conf_value)
        settings_layout.addLayout(conf_layout)
        
        iou_layout = QHBoxLayout()
        iou_layout.addWidget(QLabel("IOU阈值:"))
        
        self.slider_iou = QSlider(Qt.Horizontal)
        self.slider_iou.setMinimum(10)
        self.slider_iou.setMaximum(90)
        self.slider_iou.setValue(int(IOU_THRESHOLD * 100))
        self.slider_iou.valueChanged.connect(self._update_iou_label)
        
        self.lbl_iou_value = QLabel(f"{IOU_THRESHOLD:.2f}")
        self.lbl_iou_value.setMinimumWidth(50)
        
        iou_layout.addWidget(self.slider_iou)
        iou_layout.addWidget(self.lbl_iou_value)
        settings_layout.addLayout(iou_layout)
        
        display_layout = QHBoxLayout()
        self.chk_show_conf = QCheckBox("显示置信度")
        self.chk_show_conf.setChecked(True)
        self.chk_show_risk = QCheckBox("显示风险等级")
        self.chk_show_risk.setChecked(True)
        
        display_layout.addWidget(self.chk_show_conf)
        display_layout.addWidget(self.chk_show_risk)
        settings_layout.addLayout(display_layout)
        
        layout.addWidget(settings_group)
        
        action_group = QGroupBox("检测控制")
        action_layout = QVBoxLayout(action_group)
        
        btn_row1 = QHBoxLayout()
        
        self.btn_detect = QPushButton("开始检测")
        self.btn_detect.setMinimumHeight(40)
        self.btn_detect.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_detect.clicked.connect(self._start_detection)
        
        self.btn_stop = QPushButton("停止检测")
        self.btn_stop.setMinimumHeight(40)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #f44336; color: white; font-weight: bold;")
        self.btn_stop.clicked.connect(self._stop_detection)
        
        btn_row1.addWidget(self.btn_detect)
        btn_row1.addWidget(self.btn_stop)
        action_layout.addLayout(btn_row1)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        action_layout.addWidget(self.progress_bar)
        
        btn_row2 = QHBoxLayout()
        
        self.btn_save_result = QPushButton("保存结果")
        self.btn_save_result.setMinimumHeight(35)
        self.btn_save_result.clicked.connect(self._save_result)
        
        self.btn_export_report = QPushButton("导出报告")
        self.btn_export_report.setMinimumHeight(35)
        self.btn_export_report.clicked.connect(self._export_report)
        
        btn_row2.addWidget(self.btn_save_result)
        btn_row2.addWidget(self.btn_export_report)
        action_layout.addLayout(btn_row2)
        
        layout.addWidget(action_group)
        
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout(result_group)
        
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(5)
        self.result_table.setHorizontalHeaderLabels([
            "类别", "置信度", "风险等级", "位置", "面积"
        ])
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.result_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.result_table.setMinimumHeight(150)
        
        result_layout.addWidget(self.result_table)
        
        stats_layout = QHBoxLayout()
        
        self.lbl_total = QLabel("总数: 0")
        self.lbl_high = QLabel("高风险: 0")
        self.lbl_medium = QLabel("中风险: 0")
        self.lbl_low = QLabel("低风险: 0")
        
        self.lbl_high.setStyleSheet("color: #FF5722; font-weight: bold;")
        self.lbl_medium.setStyleSheet("color: #FFC107; font-weight: bold;")
        self.lbl_low.setStyleSheet("color: #4CAF50; font-weight: bold;")
        
        stats_layout.addWidget(self.lbl_total)
        stats_layout.addWidget(self.lbl_high)
        stats_layout.addWidget(self.lbl_medium)
        stats_layout.addWidget(self.lbl_low)
        
        result_layout.addLayout(stats_layout)
        
        layout.addWidget(result_group)
        
        layout.addStretch()
    
    def _update_conf_label(self, value):
        self.lbl_conf_value.setText(f"{value / 100:.2f}")
    
    def _update_iou_label(self, value):
        self.lbl_iou_value.setText(f"{value / 100:.2f}")
    
    def _load_image(self):
        file_filter = "图像文件 (" + " ".join(f"*{ext}" for ext in IMAGE_EXTENSIONS) + ")"
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像文件", "", file_filter
        )
        
        if file_path:
            self.current_file_path = file_path
            self.current_file_type = 'image'
            self.lbl_file_info.setText(f"已加载: {file_path}")
            self.lbl_file_info.setStyleSheet("color: green;")
            self.file_loaded.emit(file_path, 'image')
    
    def _load_video(self):
        file_filter = "视频文件 (" + " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS) + ")"
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "", file_filter
        )
        
        if file_path:
            self.current_file_path = file_path
            self.current_file_type = 'video'
            self.lbl_file_info.setText(f"已加载: {file_path}")
            self.lbl_file_info.setStyleSheet("color: green;")
            self.file_loaded.emit(file_path, 'video')
    
    def _start_detection(self):
        if not self.current_file_path:
            QMessageBox.warning(self, "警告", "请先导入图像或视频文件")
            return
        
        confidence = self.slider_conf.value() / 100
        iou = self.slider_iou.value() / 100
        
        self.btn_detect.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(0)
        self.detection_started.emit()
        
        self.detection_thread = DetectionThread(
            self.detector, self.current_file_path,
            self.current_file_type, confidence, iou
        )
        
        self.detection_thread.progress_updated.connect(self._on_progress)
        self.detection_thread.detection_finished.connect(self._on_detection_finished)
        self.detection_thread.error_occurred.connect(self._on_detection_error)
        
        self.detection_thread.start()
    
    def _stop_detection(self):
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait()
        
        self.btn_detect.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setValue(0)
    
    def _on_progress(self, current, total):
        if total > 0:
            progress = int((current / total) * 100)
            self.progress_bar.setValue(progress)
    
    def _on_detection_finished(self, image, result):
        self.btn_detect.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setValue(100)
        
        if self.current_file_type == 'image':
            self.current_image = image
            self.current_detections = result
            self._update_result_table(result)
            self.detection_completed.emit(image, result)
        else:
            self.current_detections = result.get('frame_detections', [])
            self._update_video_stats(result)
            self.detection_completed.emit(None, result)
    
    def _on_detection_error(self, error_msg):
        self.btn_detect.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setValue(0)
        QMessageBox.critical(self, "错误", f"检测过程中发生错误:\n{error_msg}")
    
    def _update_result_table(self, detections):
        self.result_table.setRowCount(len(detections))
        
        high_count = 0
        medium_count = 0
        low_count = 0
        
        for i, det in enumerate(detections):
            risk_level = det.get('risk_level', 'low')
            if risk_level in ['high', 'critical']:
                high_count += 1
            elif risk_level == 'medium':
                medium_count += 1
            else:
                low_count += 1
            
            self.result_table.setItem(i, 0, QTableWidgetItem(det['class_name']))
            self.result_table.setItem(i, 1, QTableWidgetItem(f"{det['confidence']:.3f}"))
            self.result_table.setItem(i, 2, QTableWidgetItem(det.get('risk_name', '未知')))
            self.result_table.setItem(i, 3, QTableWidgetItem(
                f"({det['x1']}, {det['y1']})-({det['x2']}, {det['y2']})"
            ))
            self.result_table.setItem(i, 4, QTableWidgetItem(str(det['area'])))
            
            risk_item = self.result_table.item(i, 2)
            if risk_level in ['high', 'critical']:
                risk_item.setForeground(Qt.red)
            elif risk_level == 'medium':
                risk_item.setForeground(Qt.darkYellow)
        
        self.lbl_total.setText(f"总数: {len(detections)}")
        self.lbl_high.setText(f"高风险: {high_count}")
        self.lbl_medium.setText(f"中风险: {medium_count}")
        self.lbl_low.setText(f"低风险: {low_count}")
    
    def _update_video_stats(self, result):
        total_defects = result.get('total_defects', 0)
        high_count = result.get('high_risk_count', 0)
        medium_count = result.get('medium_risk_count', 0)
        low_count = result.get('low_risk_count', 0)
        
        self.lbl_total.setText(f"总数: {total_defects}")
        self.lbl_high.setText(f"高风险: {high_count}")
        self.lbl_medium.setText(f"中风险: {medium_count}")
        self.lbl_low.setText(f"低风险: {low_count}")
    
    def _save_result(self):
        if not self.current_detections:
            QMessageBox.warning(self, "警告", "没有检测结果可保存")
            return
        
        import os
        file_name = os.path.basename(self.current_file_path)
        
        if self.current_file_type == 'image':
            defects_data = []
            for det in self.current_detections:
                defects_data.append({
                    'class_id': det['class_id'],
                    'class_name': det['class_name'],
                    'confidence': det['confidence'],
                    'x1': det['x1'], 'y1': det['y1'],
                    'x2': det['x2'], 'y2': det['y2'],
                    'risk_level': det.get('risk_level', 'low'),
                    'risk_name': det.get('risk_name', '低风险')
                })
            
            try:
                self.db_manager.save_detection(
                    self.current_file_path, file_name,
                    self.current_file_type, defects_data
                )
                QMessageBox.information(self, "成功", "检测结果已保存到数据库")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败:\n{str(e)}")
        else:
            QMessageBox.information(self, "提示", "视频检测结果保存功能开发中")
    
    def _export_report(self):
        if not self.current_detections:
            QMessageBox.warning(self, "警告", "没有检测结果可导出")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出报告", "", "文本文件 (*.txt);;CSV文件 (*.csv)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("输电线路异物检测报告\n")
                    f.write("=" * 50 + "\n")
                    f.write(f"文件: {self.current_file_path}\n")
                    f.write(f"类型: {self.current_file_type}\n")
                    f.write(f"检测时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("=" * 50 + "\n")
                    
                    if self.current_file_type == 'image':
                        for i, det in enumerate(self.current_detections, 1):
                            f.write(f"\n--- 缺陷 {i} ---\n")
                            f.write(f"类别: {det['class_name']}\n")
                            f.write(f"置信度: {det['confidence']:.3f}\n")
                            f.write(f"风险等级: {det.get('risk_name', '未知')}\n")
                            f.write(f"位置: ({det['x1']}, {det['y1']}) - ({det['x2']}, {det['y2']})\n")
                    else:
                        f.write(f"\n总帧数: {self.current_detections[-1].get('frame_id', 0) + 1 if self.current_detections else 0}\n")
                        f.write(f"总缺陷数: {sum(len(fd['detections']) for fd in self.current_detections)}\n")
                
                QMessageBox.information(self, "成功", f"报告已导出到:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败:\n{str(e)}")
    
    def get_show_confidence(self):
        return self.chk_show_conf.isChecked()
    
    def get_show_risk(self):
        return self.chk_show_risk.isChecked()
    
    def get_current_detections(self):
        return self.current_detections
