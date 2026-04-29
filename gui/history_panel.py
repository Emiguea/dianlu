from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QTableWidget, QTableWidgetItem,
    QHeaderView, QDateEdit, QSplitter, QMessageBox,
    QMenu, QAction, QFileDialog
)
from PyQt5.QtCore import Qt, QDate, pyqtSignal
from PyQt5.QtGui import QFont

from datetime import datetime, date, timedelta
from typing import Optional

from database import DatabaseManager


class HistoryPanel(QWidget):
    record_selected = pyqtSignal(object)
    image_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.db_manager = DatabaseManager()
        self.current_records = []
        
        self._init_ui()
        self._load_records()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        filter_group = QGroupBox("筛选条件")
        filter_layout = QHBoxLayout(filter_group)
        
        filter_layout.addWidget(QLabel("开始日期:"))
        self.date_start = QDateEdit()
        self.date_start.setCalendarPopup(True)
        self.date_start.setDate(QDate.currentDate().addDays(-30))
        filter_layout.addWidget(self.date_start)
        
        filter_layout.addWidget(QLabel("结束日期:"))
        self.date_end = QDateEdit()
        self.date_end.setCalendarPopup(True)
        self.date_end.setDate(QDate.currentDate())
        filter_layout.addWidget(self.date_end)
        
        self.btn_filter = QPushButton("筛选")
        self.btn_filter.clicked.connect(self._filter_records)
        filter_layout.addWidget(self.btn_filter)
        
        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.clicked.connect(self._load_records)
        filter_layout.addWidget(self.btn_refresh)
        
        filter_layout.addStretch()
        
        layout.addWidget(filter_group)
        
        table_group = QGroupBox("历史检测记录")
        table_layout = QVBoxLayout(table_group)
        
        self.records_table = QTableWidget()
        self.records_table.setColumnCount(7)
        self.records_table.setHorizontalHeaderLabels([
            "ID", "文件名", "类型", "总缺陷", "高风险", "中风险", "检测时间"
        ])
        self.records_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.records_table.horizontalHeader().setStretchLastSection(True)
        self.records_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.records_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.records_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.records_table.customContextMenuRequested.connect(self._show_context_menu)
        self.records_table.itemDoubleClicked.connect(self._on_record_double_clicked)
        
        table_layout.addWidget(self.records_table)
        
        button_layout = QHBoxLayout()
        
        self.btn_view_detail = QPushButton("查看详情")
        self.btn_view_detail.clicked.connect(self._view_detail)
        
        self.btn_delete = QPushButton("删除记录")
        self.btn_delete.setStyleSheet("color: red;")
        self.btn_delete.clicked.connect(self._delete_record)
        
        self.btn_export = QPushButton("导出报告")
        self.btn_export.clicked.connect(self._export_report)
        
        button_layout.addWidget(self.btn_view_detail)
        button_layout.addWidget(self.btn_delete)
        button_layout.addWidget(self.btn_export)
        button_layout.addStretch()
        
        table_layout.addLayout(button_layout)
        
        layout.addWidget(table_group)
        
        detail_group = QGroupBox("缺陷详情")
        detail_layout = QVBoxLayout(detail_group)
        
        self.defect_table = QTableWidget()
        self.defect_table.setColumnCount(6)
        self.defect_table.setHorizontalHeaderLabels([
            "类别", "置信度", "风险等级", "X1", "Y1", "区域"
        ])
        self.defect_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.defect_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.defect_table.setEditTriggers(QTableWidget.NoEditTriggers)
        
        detail_layout.addWidget(self.defect_table)
        
        layout.addWidget(detail_group)
    
    def _load_records(self):
        records = self.db_manager.get_all_detections(limit=100)
        self._display_records(records)
    
    def _filter_records(self):
        start_date = self.date_start.date().toPyDate()
        end_date = self.date_end.date().toPyDate()
        
        start_datetime = datetime.combine(start_date, datetime.min.time())
        end_datetime = datetime.combine(end_date, datetime.max.time())
        
        records = self.db_manager.get_detections_by_date_range(start_datetime, end_datetime)
        self._display_records(records)
    
    def _display_records(self, records):
        self.current_records = records
        self.records_table.setRowCount(len(records))
        
        for i, record in enumerate(records):
            self.records_table.setItem(i, 0, QTableWidgetItem(str(record.id)))
            self.records_table.setItem(i, 1, QTableWidgetItem(record.file_name))
            self.records_table.setItem(i, 2, QTableWidgetItem(
                "图像" if record.file_type == 'image' else "视频"
            ))
            self.records_table.setItem(i, 3, QTableWidgetItem(str(record.total_defects)))
            
            high_item = QTableWidgetItem(str(record.high_risk_count))
            high_item.setForeground(Qt.red)
            self.records_table.setItem(i, 4, high_item)
            
            medium_item = QTableWidgetItem(str(record.medium_risk_count))
            medium_item.setForeground(Qt.darkYellow)
            self.records_table.setItem(i, 5, medium_item)
            
            time_str = record.created_at.strftime("%Y-%m-%d %H:%M:%S") if record.created_at else ""
            self.records_table.setItem(i, 6, QTableWidgetItem(time_str))
        
        self.records_table.resizeColumnsToContents()
    
    def _get_selected_record(self):
        selected_rows = self.records_table.selectedItems()
        if not selected_rows:
            return None
        
        row = selected_rows[0].row()
        if row < len(self.current_records):
            return self.current_records[row]
        return None
    
    def _view_detail(self):
        record = self._get_selected_record()
        if not record:
            QMessageBox.warning(self, "提示", "请先选择一条记录")
            return
        
        self._display_defects(record)
        self.record_selected.emit(record)
    
    def _on_record_double_clicked(self, item):
        record = self._get_selected_record()
        if record:
            self._display_defects(record)
            self.record_selected.emit(record)
    
    def _display_defects(self, record):
        defects = record.defects
        self.defect_table.setRowCount(len(defects))
        
        for i, defect in enumerate(defects):
            self.defect_table.setItem(i, 0, QTableWidgetItem(defect.class_name))
            self.defect_table.setItem(i, 1, QTableWidgetItem(f"{defect.confidence:.3f}"))
            
            risk_item = QTableWidgetItem(defect.risk_name)
            if defect.risk_level in ['high', 'critical']:
                risk_item.setForeground(Qt.red)
            elif defect.risk_level == 'medium':
                risk_item.setForeground(Qt.darkYellow)
            self.defect_table.setItem(i, 2, risk_item)
            
            self.defect_table.setItem(i, 3, QTableWidgetItem(str(defect.x1)))
            self.defect_table.setItem(i, 4, QTableWidgetItem(str(defect.y1)))
            
            area = (defect.x2 - defect.x1) * (defect.y2 - defect.y1)
            self.defect_table.setItem(i, 5, QTableWidgetItem(str(area)))
    
    def _show_context_menu(self, pos):
        record = self._get_selected_record()
        if not record:
            return
        
        menu = QMenu(self)
        
        view_action = QAction("查看详情", self)
        view_action.triggered.connect(self._view_detail)
        menu.addAction(view_action)
        
        if record.file_type == 'image':
            load_action = QAction("加载原始图像", self)
            load_action.triggered.connect(lambda: self.image_requested.emit(record.file_path))
            menu.addAction(load_action)
        
        menu.addSeparator()
        
        delete_action = QAction("删除记录", self)
        delete_action.triggered.connect(self._delete_record)
        menu.addAction(delete_action)
        
        menu.exec_(self.records_table.mapToGlobal(pos))
    
    def _delete_record(self):
        record = self._get_selected_record()
        if not record:
            QMessageBox.warning(self, "提示", "请先选择一条记录")
            return
        
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除记录 ID={record.id} 吗？\n此操作不可恢复。",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            if self.db_manager.delete_detection(record.id):
                self._load_records()
                self.defect_table.setRowCount(0)
                QMessageBox.information(self, "成功", "记录已删除")
            else:
                QMessageBox.warning(self, "失败", "删除失败")
    
    def _export_report(self):
        record = self._get_selected_record()
        if not record:
            QMessageBox.warning(self, "提示", "请先选择一条记录")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出报告", "", "文本文件 (*.txt);;CSV文件 (*.csv)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("输电线路异物检测报告\n")
                    f.write("=" * 60 + "\n")
                    f.write(f"记录ID: {record.id}\n")
                    f.write(f"文件名: {record.file_name}\n")
                    f.write(f"文件路径: {record.file_path}\n")
                    f.write(f"文件类型: {'图像' if record.file_type == 'image' else '视频'}\n")
                    f.write(f"检测时间: {record.created_at.strftime('%Y-%m-%d %H:%M:%S') if record.created_at else ''}\n")
                    f.write("-" * 60 + "\n")
                    f.write(f"统计信息:\n")
                    f.write(f"  总缺陷数: {record.total_defects}\n")
                    f.write(f"  高风险: {record.high_risk_count}\n")
                    f.write(f"  中风险: {record.medium_risk_count}\n")
                    f.write(f"  低风险: {record.low_risk_count}\n")
                    f.write("-" * 60 + "\n")
                    f.write("缺陷详情:\n")
                    
                    for i, defect in enumerate(record.defects, 1):
                        f.write(f"\n--- 缺陷 {i} ---\n")
                        f.write(f"  类别: {defect.class_name}\n")
                        f.write(f"  置信度: {defect.confidence:.3f}\n")
                        f.write(f"  风险等级: {defect.risk_name}\n")
                        f.write(f"  坐标: ({defect.x1}, {defect.y1}) - ({defect.x2}, {defect.y2})\n")
                        f.write(f"  面积: {defect.area} 像素\n")
                
                QMessageBox.information(self, "成功", f"报告已导出到:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败:\n{str(e)}")
    
    def refresh(self):
        self._load_records()
