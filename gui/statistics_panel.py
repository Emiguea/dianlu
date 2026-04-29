from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QLabel, QFrame, QScrollArea, QGridLayout, QPushButton
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor

from database import DatabaseManager


class StatisticsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.db_manager = DatabaseManager()
        
        self._init_ui()
        self._load_statistics()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        
        header_layout = QHBoxLayout()
        
        title = QLabel("数据统计")
        title.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        header_layout.addWidget(title)
        
        header_layout.addStretch()
        
        self.btn_refresh = QPushButton("刷新数据")
        self.btn_refresh.clicked.connect(self._load_statistics)
        header_layout.addWidget(self.btn_refresh)
        
        layout.addLayout(header_layout)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setSpacing(20)
        
        overview_group = QGroupBox("总览统计")
        overview_layout = QGridLayout(overview_group)
        overview_layout.setSpacing(20)
        
        self.card_detections = self._create_stat_card(
            "总检测次数", "0", "#2196F3"
        )
        self.card_defects = self._create_stat_card(
            "总缺陷数", "0", "#F44336"
        )
        self.card_high_risk = self._create_stat_card(
            "高风险缺陷", "0", "#FF5722"
        )
        self.card_medium_risk = self._create_stat_card(
            "中风险缺陷", "0", "#FFC107"
        )
        
        overview_layout.addWidget(self.card_detections, 0, 0)
        overview_layout.addWidget(self.card_defects, 0, 1)
        overview_layout.addWidget(self.card_high_risk, 0, 2)
        overview_layout.addWidget(self.card_medium_risk, 0, 3)
        
        content_layout.addWidget(overview_group)
        
        defect_types_group = QGroupBox("缺陷类型分布")
        defect_types_layout = QVBoxLayout(defect_types_group)
        
        self.defect_types_widget = QWidget()
        self.defect_types_layout = QVBoxLayout(self.defect_types_widget)
        self.defect_types_layout.setSpacing(10)
        
        defect_types_layout.addWidget(self.defect_types_widget)
        defect_types_layout.addStretch()
        
        content_layout.addWidget(defect_types_group)
        
        content_layout.addStretch()
        
        scroll.setWidget(content)
        layout.addWidget(scroll)
    
    def _create_stat_card(self, title: str, value: str, color: str) -> QFrame:
        frame = QFrame()
        frame.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        frame.setMinimumHeight(100)
        frame.setStyleSheet(f"""
            QFrame {{
                background-color: white;
                border-radius: 8px;
                border: 1px solid #e0e0e0;
            }}
        """)
        
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(15, 15, 15, 15)
        
        title_label = QLabel(title)
        title_label.setFont(QFont("Microsoft YaHei", 10))
        title_label.setStyleSheet("color: #666;")
        
        value_label = QLabel(value)
        value_label.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        value_label.setStyleSheet(f"color: {color};")
        
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        layout.addStretch()
        
        return frame
    
    def _load_statistics(self):
        stats = self.db_manager.get_statistics()
        
        self._update_card(self.card_detections, str(stats['total_detections']))
        self._update_card(self.card_defects, str(stats['total_defects']))
        self._update_card(self.card_high_risk, str(stats['high_risk_count']))
        self._update_card(self.card_medium_risk, str(stats['medium_risk_count']))
        
        self._update_defect_types(stats['defect_types'])
    
    def _update_card(self, frame: QFrame, value: str):
        layout = frame.layout()
        if layout and layout.count() > 1:
            value_label = layout.itemAt(1).widget()
            if value_label:
                value_label.setText(value)
    
    def _update_defect_types(self, defect_types: dict):
        for i in reversed(range(self.defect_types_layout.count())):
            self.defect_types_layout.itemAt(i).widget().setParent(None)
        
        if not defect_types:
            empty_label = QLabel("暂无数据")
            empty_label.setStyleSheet("color: #999; padding: 20px;")
            empty_label.setAlignment(Qt.AlignCenter)
            self.defect_types_layout.addWidget(empty_label)
            return
        
        total = sum(defect_types.values())
        
        colors = [
            "#F44336", "#FF5722", "#FF9800", "#FFC107",
            "#8BC34A", "#4CAF50", "#2196F3", "#9C27B0"
        ]
        
        for i, (defect_type, count) in enumerate(sorted(
            defect_types.items(), key=lambda x: x[1], reverse=True
        )):
            percentage = (count / total * 100) if total > 0 else 0
            color = colors[i % len(colors)]
            
            item_widget = QWidget()
            item_layout = QHBoxLayout(item_widget)
            item_layout.setContentsMargins(0, 0, 0, 0)
            
            name_label = QLabel(defect_type)
            name_label.setMinimumWidth(100)
            name_label.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
            
            bar_container = QFrame()
            bar_container.setMinimumWidth(200)
            bar_container.setMaximumHeight(20)
            bar_container.setStyleSheet(f"""
                QFrame {{
                    background-color: #e0e0e0;
                    border-radius: 10px;
                }}
            """)
            
            bar_layout = QHBoxLayout(bar_container)
            bar_layout.setContentsMargins(2, 2, 2, 2)
            
            bar = QFrame()
            bar.setStyleSheet(f"""
                QFrame {{
                    background-color: {color};
                    border-radius: 8px;
                }}
            """)
            bar.setMinimumWidth(int(percentage * 2))
            
            bar_layout.addWidget(bar)
            bar_layout.addStretch()
            
            count_label = QLabel(f"{count} 个 ({percentage:.1f}%)")
            count_label.setMinimumWidth(120)
            count_label.setAlignment(Qt.AlignRight)
            count_label.setStyleSheet(f"color: {color}; font-weight: bold;")
            
            item_layout.addWidget(name_label)
            item_layout.addWidget(bar_container, 1)
            item_layout.addWidget(count_label)
            
            self.defect_types_layout.addWidget(item_widget)
    
    def refresh(self):
        self._load_statistics()
