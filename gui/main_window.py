import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QStatusBar, QToolBar, QAction,
    QMenu, QMenuBar, QMessageBox, QFileDialog,
    QSplitter, QLabel, QPushButton, QSlider, QFrame
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QIcon, QKeySequence, QFont

from config import WINDOW_WIDTH, WINDOW_HEIGHT
from detection import YOLOv10Detector
from .image_viewer import ImageViewer
from .detection_panel import DetectionPanel
from .history_panel import HistoryPanel
from .statistics_panel import StatisticsPanel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.detector = None
        self.current_image = None
        self.current_detections = []
        
        self._init_ui()
        self._init_detector()
        self._connect_signals()
    
    def _init_ui(self):
        self.setWindowTitle("输电线路异物检测系统")
        self.setMinimumSize(WINDOW_WIDTH, WINDOW_HEIGHT)
        
        self._create_menu_bar()
        self._create_tool_bar()
        self._create_status_bar()
        self._create_central_widget()
    
    def _create_menu_bar(self):
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("文件(&F)")
        
        load_image_action = QAction("导入图像", self)
        load_image_action.setShortcut(QKeySequence.Open)
        load_image_action.triggered.connect(self._load_image)
        file_menu.addAction(load_image_action)
        
        load_video_action = QAction("导入视频", self)
        load_video_action.setShortcut("Ctrl+Shift+O")
        load_video_action.triggered.connect(self._load_video)
        file_menu.addAction(load_video_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("退出", self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        view_menu = menubar.addMenu("视图(&V)")
        
        zoom_in_action = QAction("放大", self)
        zoom_in_action.setShortcut(QKeySequence.ZoomIn)
        zoom_in_action.triggered.connect(self._zoom_in)
        view_menu.addAction(zoom_in_action)
        
        zoom_out_action = QAction("缩小", self)
        zoom_out_action.setShortcut(QKeySequence.ZoomOut)
        zoom_out_action.triggered.connect(self._zoom_out)
        view_menu.addAction(zoom_out_action)
        
        fit_view_action = QAction("适应窗口", self)
        fit_view_action.setShortcut("Ctrl+0")
        fit_view_action.triggered.connect(self._fit_to_view)
        view_menu.addAction(fit_view_action)
        
        reset_zoom_action = QAction("重置缩放", self)
        reset_zoom_action.setShortcut("Ctrl+R")
        reset_zoom_action.triggered.connect(self._reset_zoom)
        view_menu.addAction(reset_zoom_action)
        
        help_menu = menubar.addMenu("帮助(&H)")
        
        about_action = QAction("关于", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)
    
    def _create_tool_bar(self):
        toolbar = self.addToolBar("主工具栏")
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(24, 24))
        
        load_image_btn = QPushButton("导入图像")
        load_image_btn.setMinimumHeight(30)
        load_image_btn.clicked.connect(self._load_image)
        toolbar.addWidget(load_image_btn)
        
        load_video_btn = QPushButton("导入视频")
        load_video_btn.setMinimumHeight(30)
        load_video_btn.clicked.connect(self._load_video)
        toolbar.addWidget(load_video_btn)
        
        toolbar.addSeparator()
        
        zoom_in_btn = QPushButton("放大")
        zoom_in_btn.setMinimumHeight(30)
        zoom_in_btn.clicked.connect(self._zoom_in)
        toolbar.addWidget(zoom_in_btn)
        
        zoom_out_btn = QPushButton("缩小")
        zoom_out_btn.setMinimumHeight(30)
        zoom_out_btn.clicked.connect(self._zoom_out)
        toolbar.addWidget(zoom_out_btn)
        
        fit_btn = QPushButton("适应窗口")
        fit_btn.setMinimumHeight(30)
        fit_btn.clicked.connect(self._fit_to_view)
        toolbar.addWidget(fit_btn)
        
        toolbar.addSeparator()
        
        self.toolbar_label = QLabel("就绪")
        self.toolbar_label.setStyleSheet("color: #666; padding-left: 10px;")
        toolbar.addWidget(self.toolbar_label)
    
    def _create_status_bar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")
    
    def _create_central_widget(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)
        
        self.tab_widget = QTabWidget()
        self.tab_widget.setDocumentMode(True)
        self.tab_widget.setTabsClosable(False)
        
        self._create_detection_tab()
        self._create_history_tab()
        self._create_statistics_tab()
        
        main_layout.addWidget(self.tab_widget)
    
    def _create_detection_tab(self):
        detection_widget = QWidget()
        detection_layout = QHBoxLayout(detection_widget)
        detection_layout.setContentsMargins(0, 0, 0, 0)
        detection_layout.setSpacing(5)
        
        left_splitter = QSplitter(Qt.Vertical)
        
        self.image_viewer = ImageViewer()
        left_splitter.addWidget(self.image_viewer)
        
        self.detection_panel = DetectionPanel(self.detector)
        left_splitter.addWidget(self.detection_panel)
        
        left_splitter.setSizes([600, 400])
        
        detection_layout.addWidget(left_splitter, 3)
        
        self.tab_widget.addTab(detection_widget, "检测面板")
    
    def _create_history_tab(self):
        self.history_panel = HistoryPanel()
        self.tab_widget.addTab(self.history_panel, "历史记录")
    
    def _create_statistics_tab(self):
        self.statistics_panel = StatisticsPanel()
        self.tab_widget.addTab(self.statistics_panel, "数据统计")
    
    def _init_detector(self):
        try:
            self.status_bar.showMessage("正在加载 YOLOv10 模型...")
            self.detector = YOLOv10Detector(device='cpu')
            
            if hasattr(self, 'detection_panel') and self.detection_panel:
                self.detection_panel.detector = self.detector
            
            self.status_bar.showMessage("模型加载完成，系统就绪")
            self.toolbar_label.setText("模型加载完成")
            
        except ImportError as e:
            QMessageBox.warning(
                self, "警告",
                f"依赖库未安装: {e}\n\n"
                "请运行以下命令安装依赖:\n"
                "pip install ultralytics opencv-python torch torchvision"
            )
            self.status_bar.showMessage("模型加载失败")
            self.toolbar_label.setText("模型加载失败")
        except Exception as e:
            QMessageBox.critical(
                self, "错误",
                f"模型加载失败: {e}\n\n"
                "请确保已安装所有依赖库。"
            )
            self.status_bar.showMessage("模型加载失败")
            self.toolbar_label.setText("模型加载失败")
    
    def _connect_signals(self):
        if hasattr(self, 'detection_panel') and self.detection_panel:
            self.detection_panel.file_loaded.connect(self._on_file_loaded)
            self.detection_panel.detection_completed.connect(self._on_detection_completed)
        
        if hasattr(self, 'image_viewer') and self.image_viewer:
            self.image_viewer.roi_selected.connect(self._on_roi_selected)
        
        if hasattr(self, 'history_panel') and self.history_panel:
            self.history_panel.image_requested.connect(self._load_image_from_path)
    
    def _load_image(self):
        from config import IMAGE_EXTENSIONS
        file_filter = "图像文件 (" + " ".join(f"*{ext}" for ext in IMAGE_EXTENSIONS) + ")"
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像文件", "", file_filter
        )
        
        if file_path:
            self._load_image_from_path(file_path)
    
    def _load_image_from_path(self, file_path):
        try:
            image = cv2.imread(file_path)
            if image is None:
                QMessageBox.warning(self, "错误", f"无法读取图像文件: {file_path}")
                return
            
            self.current_image = image
            self.current_detections = []
            self.image_viewer.set_image(image)
            
            if hasattr(self, 'detection_panel') and self.detection_panel:
                self.detection_panel.current_file_path = file_path
                self.detection_panel.current_file_type = 'image'
                self.detection_panel.current_image = image
                self.detection_panel.lbl_file_info.setText(f"已加载: {file_path}")
                self.detection_panel.lbl_file_info.setStyleSheet("color: green;")
            
            self.status_bar.showMessage(f"已加载图像: {file_path}")
            self.toolbar_label.setText("图像已加载")
            
            self.tab_widget.setCurrentIndex(0)
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载图像失败: {e}")
    
    def _load_video(self):
        if hasattr(self, 'detection_panel') and self.detection_panel:
            self.detection_panel._load_video()
    
    def _on_file_loaded(self, file_path, file_type):
        if file_type == 'image':
            self._load_image_from_path(file_path)
    
    def _on_detection_completed(self, image, result):
        if image is not None:
            self.current_image = image
            self.current_detections = result
            self.image_viewer.set_detections(result)
            
            high_count = sum(1 for d in result if d.get('risk_level') in ['high', 'critical'])
            self.status_bar.showMessage(
                f"检测完成: 共 {len(result)} 个缺陷, 其中高风险 {high_count} 个"
            )
            self.toolbar_label.setText("检测完成")
    
    def _on_roi_selected(self, roi):
        x1, y1, x2, y2 = roi
        self.status_bar.showMessage(f"选择区域: ({x1}, {y1}) - ({x2}, {y2})")
    
    def _zoom_in(self):
        if self.image_viewer:
            self.image_viewer.zoom_in()
    
    def _zoom_out(self):
        if self.image_viewer:
            self.image_viewer.zoom_out()
    
    def _fit_to_view(self):
        if self.image_viewer:
            self.image_viewer.fit_to_view()
    
    def _reset_zoom(self):
        if self.image_viewer:
            self.image_viewer.reset_zoom()
    
    def _show_about(self):
        QMessageBox.about(
            self, "关于",
            "输电线路异物检测系统 v1.0\n\n"
            "功能特性:\n"
            "• PyQt5 图形界面\n"
            "• YOLOv10 目标检测\n"
            "• OpenCV 图像预处理\n"
            "• SQLite 数据存储\n\n"
            "支持检测类别:\n"
            "• 风筝、鸟巢、树木隐患\n"
            "• 绝缘子破损、导线断股\n"
            "• 金具锈蚀、塔材锈蚀\n\n"
            "© 2024 输电线路智能检测系统"
        )
    
    def closeEvent(self, event):
        reply = QMessageBox.question(
            self, "确认退出",
            "确定要退出系统吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            event.accept()
        else:
            event.ignore()
