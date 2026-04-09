import sys
import os
import re
import pandas as pd
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
    QComboBox, QLabel, QLineEdit, QDoubleSpinBox, QTextEdit,
    QMessageBox, QSplitter, QGroupBox, QInputDialog
)
from PyQt5.QtGui import QFont
    # noqa
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pyqtgraph as pg

def _safe_filename(name: str) -> str:
    base, ext = os.path.splitext(name)
    base = re.sub(r'[^A-Za-z0-9_.-]+', '_', base).strip('_')
    return base + ext

class IVAnalyzer(QWidget):
    def __init__(self):
        super().__init__()

        pg.setConfigOption('background', 'w')
        pg.setConfigOption('foreground', 'k')

        self.setWindowTitle("OPV IV Curve Analyzer")
        self.setGeometry(100, 100, 1300, 800)

        self.layout = QVBoxLayout()
        self.layout.setSpacing(5)

        # --- Metadata Layout ---
        meta_layout = QHBoxLayout()
        self.area_input = QDoubleSpinBox()
        self.area_input.setValue(0.1)
        self.area_input.setSuffix(" cm²")
        self.area_input.setDecimals(3)
        meta_layout.addWidget(QLabel("Cell Area:"))
        meta_layout.addWidget(self.area_input)

        self.irr_input = QDoubleSpinBox()
        self.irr_input.setValue(0.1)
        self.irr_input.setSingleStep(0.001)
        self.irr_input.setSuffix(" W/cm²")
        self.irr_input.setDecimals(5)
        meta_layout.addWidget(QLabel("Irradiance:"))
        meta_layout.addWidget(self.irr_input)

        self.author_input = QLineEdit("Your Name")
        meta_layout.addWidget(QLabel("Author:"))
        meta_layout.addWidget(self.author_input)

        self.desc_input = QLineEdit("Standard Test")
        meta_layout.addWidget(QLabel("Description:"))
        meta_layout.addWidget(self.desc_input)

        self.layout.addLayout(meta_layout)

        # --- File Buttons ---
        file_row = QHBoxLayout()
        self.load_button = QPushButton("Load up to 9 IV Data Files")  # updated
        self.load_button.clicked.connect(self.load_files)
        file_row.addWidget(self.load_button)

        self.file_selector = QComboBox()
        self.file_selector.addItem("Select File")
        self.file_selector.addItem("All Files Combined")
        self.file_selector.currentIndexChanged.connect(self.update_plot)
        file_row.addWidget(self.file_selector)

        # Rename button
        self.rename_button = QPushButton("Rename Selected")
        self.rename_button.setToolTip("Rename the currently selected file label")
        self.rename_button.clicked.connect(self.rename_selected)
        file_row.addWidget(self.rename_button)

        self.layout.addLayout(file_row)

        self.export_button = QPushButton("Export Parameters + Metadata + Plots")
        self.export_button.clicked.connect(self.export_all)
        self.layout.addWidget(self.export_button)

        # --- Split layout for Table and Plots ---
        splitter = QSplitter(Qt.Horizontal)

        # === Left Side: Table + Details ===
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(5)

        table_header = QLabel("Device Performance Parameters")
        table_header.setFont(QFont("Arial", 10, QFont.Bold))
        table_header.setStyleSheet("QLabel { padding: 2px; background-color: #f0f0f0; border: 1px solid lightgray; }")
        left_layout.addWidget(table_header)

        param_group = QHBoxLayout()

        # === Results Table ===
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(8)
        self.results_table.setHorizontalHeaderLabels([
            "File Name", "Voc (V)", "Jsc (mA/cm²)", "Pmax (mW/cm²)", "FF (%)", "PCE (%)", "Rs (Ω·cm²)", "Rsh (Ω·cm²)"
        ])
        self.results_table.setFont(QFont("Arial", 9))
        self.results_table.setAlternatingRowColors(True)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.horizontalHeader().setStretchLastSection(False)
        self.results_table.resizeColumnsToContents()
        row_height = self.results_table.verticalHeader().defaultSectionSize()
        header_height = self.results_table.horizontalHeader().height()
        self.results_table.setFixedHeight(header_height + row_height * 9 + 4)  # increased from 6 -> 9

        # === Summary Table ===
        self.summary_table = QTableWidget()
        self.summary_table.setColumnCount(3)
        self.summary_table.setRowCount(5)
        self.summary_table.setHorizontalHeaderLabels(["Parameters", "Mean", "Std. Deviation"])
        self.summary_table.setFont(QFont("Arial", 9))
        self.summary_table.verticalHeader().setVisible(False)

        # === Device Performance Section ===
        results_layout = QVBoxLayout()
        results_label = QLabel("Device Performance")
        results_label.setFont(QFont("Arial", 9))
        results_label.setStyleSheet("QLabel { padding: 2px; }")
        results_layout.addWidget(results_label)
        results_layout.addWidget(self.results_table)
        results_widget = QWidget()
        results_widget.setLayout(results_layout)
        param_group.addWidget(results_widget)

        # === Summary Section ===
        summary_layout = QVBoxLayout()
        summary_label = QLabel("Average Device Performance")
        summary_label.setFont(QFont("Arial", 9))
        summary_label.setStyleSheet("QLabel { padding: 2px; }")
        summary_layout.addWidget(summary_label)
        summary_layout.addWidget(self.summary_table)
        summary_widget = QWidget()
        summary_widget.setLayout(summary_layout)
        param_group.addWidget(summary_widget)

        left_layout.addLayout(param_group)

        # === Details Section ===
        details_group = QGroupBox("Details")
        details_layout = QVBoxLayout()

        self.sample_desc = QLineEdit()
        self.sample_type = QLineEdit()
        self.curve_type = QComboBox()
        self.curve_type.addItems(["illuminated", "dark"])
        # Recompute sign/axes/parameters if curve type changes
        self.curve_type.currentIndexChanged.connect(self._recalculate_from_raw)

        self.device_area = QLineEdit()
        self.thickness = QLineEdit()
        self.material = QLineEdit()
        self.date = QLineEdit()
        self.temperature = QLineEdit()
        self.irrad_details = QLineEdit()
        self.comments = QTextEdit()

        for label, widget in [
            ("Sample Description", self.sample_desc),
            ("Sample Type", self.sample_type),
            ("Curve", self.curve_type),
            ("Device Area", self.device_area),
            ("Thickness", self.thickness),
            ("Material", self.material),
            ("Date", self.date),
            ("Temperature", self.temperature),
            ("Irradiance Detail", self.irrad_details),
            ("Comments", self.comments),
        ]:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(widget)
            details_layout.addLayout(row)

        details_group.setLayout(details_layout)
        left_layout.addWidget(details_group)

        left_widget.setLayout(left_layout)
        splitter.addWidget(left_widget)

        # === Right Side: Plot Area ===
        right_widget = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(2)

        self.iv_plot = pg.PlotWidget(title="I-V Curve")
        self.iv_plot.setLabel('left', 'Current Density', units='mA/cm²')
        self.iv_plot.setLabel('bottom', 'Voltage', units='V')
        self.iv_plot.showGrid(x=True, y=True)
        right_layout.addWidget(self.iv_plot)

        self.log_plot = pg.PlotWidget(title="log(I)-V Curve")
        self.log_plot.setLabel('left', 'log₁₀(|J|) (A/cm²)')
        self.log_plot.setLabel('bottom', 'Voltage', units='V')
        self.log_plot.showGrid(x=True, y=True)
        right_layout.addWidget(self.log_plot)

        self.iv_legend = pg.LegendItem(offset=(60, 20))
        self.iv_legend.setParentItem(self.iv_plot.graphicsItem())
        self.log_legend = pg.LegendItem(offset=(60, 20))
        self.log_legend.setParentItem(self.log_plot.graphicsItem())

        self.trend_canvas = FigureCanvas(Figure(figsize=(8, 4)))
        self.trend_axs = self.trend_canvas.figure.subplots(2, 2)
        right_layout.addWidget(self.trend_canvas)

        right_widget.setLayout(right_layout)
        splitter.addWidget(right_widget)

        splitter.setSizes([self.results_table.sizeHint().width() + 50, 600])
        self.layout.addWidget(splitter)

        self.setLayout(self.layout)

        # Data stores
        # raw: list of (label, V, I) [I in A]
        self.loaded_raw = []
        # processed: list of (label, V, J_Acm2) for plotting/analysis
        self.loaded_data = []
        self.analysis_results = []

    # ---------- helpers ----------
    @staticmethod
    def _sort_by_voltage(V, Y):
        idx = np.argsort(V)
        return V[idx], Y[idx]

    def _add_zero_axes(self, plt_widget):
        vline = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('k', width=1))
        hline = pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen('k', width=1))
        plt_widget.addItem(vline); plt_widget.addItem(hline)

    # Fixed linear I–V axis window
    def _pv_axis_limits(self):
        """
        Linear I–V plot axis frames  
        Illuminated:
            X: –0.1 → +1.0 V   (ticks every 0.2)
            Y: –0.2 → +90 mA/cm²
        Dark:
            X: –0.6 → +1.2 V
            Y: –1 → +3 mA/cm²
        """
        if self.curve_type.currentText() == "dark":
            return (-0.2, 1.2), (-0.5, 5)
        else:
            return (-0.1, 1.0), (-0.05, 0.40)

    # Fixed log(|J|) axis window (literature-style)
    def _log_axis_limits(self):
        return (-0.5, 1.5), (-4.5, 0.3)  # log10(A/cm²): 10^-4 ... 10^2

    # ---- Robust Voc estimation (works even without true J=0 crossing)
    def _voc_from_crossing(self, V, J):
        x = np.asarray(V); y = np.asarray(J)
        s = np.sign(y)
        idx = np.where(np.diff(s) != 0)[0]
        if len(idx) == 0:
            return np.nan
        i = idx[np.argmin(np.abs(y[idx]))]
        x0, x1 = x[i], x[i+1]
        y0, y1 = y[i], y[i+1]
        t = (0.0 - y0) / (y1 - y0)
        return x0 + t * (x1 - x0)

    def _estimate_voc(self, V, J):
        V = np.asarray(V); J = np.asarray(J)
        voc = self._voc_from_crossing(V, J)
        if np.isfinite(voc):
            return voc

        k = max(5, int(0.1 * len(V)))
        sel1 = np.argsort(np.abs(J))[:k]
        voc1 = np.nan
        try:
            a, b = np.polyfit(V[sel1], J[sel1], 1)  # J ≈ a*V + b
            if abs(a) > 1e-12:
                voc1 = -b / a
        except Exception:
            pass

        tail = np.argsort(V)[-k:]
        voc2 = np.nan
        try:
            a2, b2 = np.polyfit(V[tail], J[tail], 1)
            if abs(a2) > 1e-12:
                voc2 = -b2 / a2
        except Exception:
            pass

        vmin, vmax = np.nanmin(V), np.nanmax(V)
        candidates = [voc1, voc2]
        scores = []
        for vc in candidates:
            if not np.isfinite(vc):
                scores.append(np.inf)
            elif vmin <= vc <= vmax:
                scores.append(0.0)
            else:
                d = min(abs(vc - vmin), abs(vc - vmax))
                scores.append(d)
        best = candidates[int(np.argmin(scores))]
        return best if np.isfinite(best) else np.nan

    def _interp_y_at_x(self, x, y, x0):
        x = np.asarray(x); y = np.asarray(y)
        i = np.searchsorted(x, x0)
        if i == 0 or i >= len(x): return np.nan
        x0_, x1 = x[i-1], x[i]; y0, y1 = y[i-1], y[i]
        t = (x0 - x0_) / (x1 - x0_)
        return y0 + t * (y1 - y0)

    def _existing_labels(self):
        return [label for (label, _, _) in self.loaded_data]

    def _unique_label(self, desired: str) -> str:
        desired = desired.strip()
        if not desired:
            return ""
        existing = set(self._existing_labels() + [label for (label, _, _) in self.loaded_raw])
        if desired not in existing:
            return desired
        n = 2
        while f"{desired} ({n})" in existing:
            n += 1
        return f"{desired} ({n})"

    def update_param_trend_plot(self):
        if not self.analysis_results:
            return
        labels = [row[0] for row in self.analysis_results]
        data = np.array(self.analysis_results)[:, 1:].astype(float)
        metrics = ["Voc (V)", "Jsc (mA/cm²)", "FF (%)", "PCE (%)"]
        axes = self.trend_axs.ravel()
        for i, ax in enumerate(axes):
            ax.clear()
            x_vals = range(len(labels))
            y_vals = data[:, i]
            ax.plot(list(x_vals), y_vals, marker='o', linestyle='-')
            ax.set_xlabel("File", fontsize=10, labelpad=6)
            ax.set_ylabel(metrics[i], fontsize=10, labelpad=8)
            ax.set_xticks(list(x_vals))
            short = [os.path.basename(lbl) for lbl in labels]
            ax.set_xticklabels(short, fontsize=8, rotation=25, ha='right')
            ax.tick_params(axis='both', labelsize=9)
            ax.grid(True)
            ax.annotate(metrics[i], xy=(0, 1.02), xycoords='axes fraction',
                        fontsize=10, ha='left', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='gray', lw=0.5))
        self.trend_canvas.figure.tight_layout(pad=3.0)
        self.trend_canvas.draw()

    def _get_V_I_columns(self, df):
        df.columns = [str(c).strip().lower() for c in df.columns]
        vcol = next((c for c in df.columns if 'volt' in c or c == 'v' or c == 'voltage'), None)
        icol = next((c for c in df.columns if 'curr' in c or c == 'i' or c == 'current'), None)
        if vcol is not None and icol is not None:
            return vcol, icol
        if df.shape[1] >= 3:
            return df.columns[0], df.columns[2]
        num = df.select_dtypes(include=[np.number])
        if num.shape[1] >= 2:
            return num.columns[0], num.columns[1]
        raise ValueError("Could not infer voltage/current columns. Need either headers or at least 3 columns.")

    # ----------- Load & (re)calculate pipeline -----------
    def load_files(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Open IV Data Files", "", "CSV Files (*.csv);;Excel Files (*.xlsx *.xls)"
        )
        if not file_paths:
            return

        # Reset stores
        self.loaded_raw.clear()
        self.loaded_data.clear()
        self.analysis_results.clear()
        self.file_selector.clear()
        self.file_selector.addItem("Select File")
        self.file_selector.addItem("All Files Combined")
        self.results_table.setRowCount(0)

        # Load raw V,I
        for path in file_paths[:9]:  # increased from 6 -> 9
            if path.endswith('.csv'):
                df = pd.read_csv(path, engine='python', sep=None, skip_blank_lines=True)
            else:
                df = pd.read_excel(path)

            try:
                vcol, icol = self._get_V_I_columns(df)
            except Exception as e:
                print(f"Skipping {os.path.basename(path)}: {e}")
                continue

            V = pd.to_numeric(df[vcol], errors='coerce').to_numpy()
            I = pd.to_numeric(df[icol], errors='coerce').to_numpy()

            mask = np.isfinite(V) & np.isfinite(I)
            V, I = V[mask], I[mask]
            V, I = self._sort_by_voltage(V, I)

            base_label = os.path.basename(path)
            label = self._unique_label(base_label)

            self.loaded_raw.append((label, V, I))
            self.file_selector.addItem(label)

        # Process raw into J depending on curve type, then compute params
        self._recalculate_from_raw()

    def _recalculate_from_raw(self):
        """Rebuild processed data and tables when curve type or area changes."""
        # Clear processed stores
        self.loaded_data.clear()
        self.analysis_results.clear()
        self.results_table.setRowCount(0)

        is_light = (self.curve_type.currentText() == "illuminated")
        area = self.area_input.value() if self.area_input.value() > 0 else 1.0

        for (label, V, I) in self.loaded_raw:
            # Current density in A/cm² (measured sign)
            J_Acm2 = I / area

            # Only flip sign for illuminated
            if is_light:
                near0_idx = np.argsort(np.abs(V))[:max(5, int(0.05 * len(V)))]
                if near0_idx.size and np.nanmean(J_Acm2[near0_idx]) > 0:
                    J_Acm2 = -J_Acm2

            self.loaded_data.append((label, V, J_Acm2))
            self.calculate_parameters(V, J_Acm2, label)

        self.update_summary_table()
        self.update_plot(self.file_selector.currentIndex())
        self.update_param_trend_plot()

    # ---------- parameter calculations ----------
    def calculate_parameters(self, V, J_Acm2, file_label: str):
        irr = self.irr_input.value()  # W/cm²
        V, J_Acm2 = self._sort_by_voltage(V, J_Acm2)

        # Robust Voc even without exact crossing
        Voc = self._estimate_voc(V, J_Acm2)
        # Jsc via interpolation at V=0
        Jsc_Acm2 = self._interp_y_at_x(V, J_Acm2, 0.0)

        # Power & MPP
        P_Wcm2 = V * J_Acm2
        mpp_idx = np.nanargmin(P_Wcm2)  # most negative power
        Vmp = V[mpp_idx]; Jmp_Acm2 = J_Acm2[mpp_idx]
        Pmax_mWcm2 = -P_Wcm2[mpp_idx] * 1e3  # positive

        # FF & PCE (numeric when definable)
        if np.isfinite(Voc) and np.isfinite(Jsc_Acm2) and Voc != 0 and Jsc_Acm2 != 0:
            FF = (Vmp * abs(Jmp_Acm2)) / (Voc * abs(Jsc_Acm2)) * 100
        else:
            FF = np.nan
        PCE = (Pmax_mWcm2 / (irr * 1e3)) * 100 if irr > 0 else np.nan

        # Rs near J≈0 (Ω·cm²): dV/dJ
        try:
            idx_voc = np.argsort(np.abs(J_Acm2))[:max(6, int(0.05 * len(J_Acm2)))]
            Rs = np.polyfit(J_Acm2[idx_voc], V[idx_voc], 1)[0]
            if not (0 <= Rs <= 1e6):
                Rs = np.nan
        except Exception:
            Rs = np.nan

        # Rsh near V≈0 (Ω·cm²): 1/(dJ/dV)
        try:
            idx_zero = np.where(np.abs(V) < 0.1)[0]
            if len(idx_zero) >= 2:
                slope = np.polyfit(V[idx_zero], J_Acm2[idx_zero], 1)[0]
                Rsh = abs(1.0 / slope) if abs(slope) > 1e-12 else np.nan
                if Rsh > 1e9:
                    Rsh = np.nan
            else:
                Rsh = np.nan
        except Exception:
            Rsh = np.nan

        Jsc_mAcm2 = abs(Jsc_Acm2) * 1e3 if np.isfinite(Jsc_Acm2) else np.nan

        values = [
            file_label,
            round(Voc, 3) if np.isfinite(Voc) else np.nan,
            round(Jsc_mAcm2, 2) if np.isfinite(Jsc_mAcm2) else np.nan,
            round(Pmax_mWcm2, 3) if np.isfinite(Pmax_mWcm2) else np.nan,
            round(FF, 2) if np.isfinite(FF) else np.nan,
            round(PCE, 3) if np.isfinite(PCE) else np.nan,
            round(Rs, 2) if np.isfinite(Rs) else np.nan,
            round(Rsh, 2) if np.isfinite(Rsh) else np.nan
        ]
        self.analysis_results.append(values)

        row_idx = self.results_table.rowCount()
        self.results_table.insertRow(row_idx)
        for j, val in enumerate(values):
            self.results_table.setItem(row_idx, j, QTableWidgetItem(str(val)))

        self.results_table.resizeColumnsToContents()
        total_width = sum([self.results_table.columnWidth(i) for i in range(self.results_table.columnCount())])
        self.results_table.setFixedWidth(total_width + 4)

    def update_summary_table(self):
        if not self.analysis_results:
            return
        data = np.array(self.analysis_results)[:, 1:].astype(float)
        means = np.nanmean(data, axis=0)
        stds = np.nanstd(data, axis=0, ddof=1)
        parameters = ["Voc (V)", "Jsc (mA/cm²)", "Pmax (mW/cm²)", "FF (%)", "PCE (%)", "Rs (Ω·cm²)", "Rsh (Ω·cm²)"]
        self.summary_table.setColumnCount(3)
        self.summary_table.setRowCount(7)
        self.summary_table.setHorizontalHeaderLabels(["Parameters", "Mean", "Std. Deviation"])
        self.summary_table.verticalHeader().setVisible(False)
        for row in range(7):
            self.summary_table.setItem(row, 0, QTableWidgetItem(parameters[row]))
            self.summary_table.setItem(row, 1, QTableWidgetItem(f"{means[row]:.3f}" if np.isfinite(means[row]) else "nan"))
            self.summary_table.setItem(row, 2, QTableWidgetItem(f"{stds[row]:.3f}" if np.isfinite(stds[row]) else "nan"))
        for row in range(7):
            for col in range(3):
                item = self.summary_table.item(row, col)
                if item:
                    item.setTextAlignment(Qt.AlignCenter)
        self.summary_table.resizeColumnsToContents()
        self.summary_table.setFixedWidth(420)
        self.summary_table.resizeRowsToContents()
        self.summary_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.summary_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table_height = self.summary_table.horizontalHeader().height()
        for row in range(self.summary_table.rowCount()):
            table_height += self.summary_table.rowHeight(row)
        self.summary_table.setFixedHeight(table_height + 2)
        table_width = 0
        for col in range(self.summary_table.columnCount()):
            table_width += self.summary_table.columnWidth(col)
        self.summary_table.setFixedWidth(table_width + 2)
        self.summary_table.setFixedHeight(self.results_table.height())

    def update_plot(self, index):
        self.iv_plot.clear()
        self.log_plot.clear()
        self.iv_legend.clear()
        self.log_legend.clear()

        self.iv_plot.setTitle("I-V Curve")
        self.iv_plot.setLabel("bottom", "Voltage (V)")
        self.iv_plot.setLabel("left", "Current Density (mA/cm²)")
        self.iv_plot.showGrid(x=True, y=True)
        self._add_zero_axes(self.iv_plot)

        self.log_plot.setTitle("log(I)-V Curve")
        self.log_plot.setLabel("bottom", "Voltage (V)")
        self.log_plot.setLabel("left", "log₁₀(|J|) (A/cm²)")
        self.log_plot.showGrid(x=True, y=True)
        self._add_zero_axes(self.log_plot)

        color_cycle = ['b', 'r', 'g', 'm', 'c', 'k', 'y', '#ff7f0e', '#2ca02c']  # extended to 9

        def plot_one(label, V, J_Acm2, color):
            pen = pg.mkPen(color=color, width=2)
            iv_item = self.iv_plot.plot(V, J_Acm2 * 1e3, pen=pen)  # mA/cm²
            self.iv_legend.addItem(iv_item, label)
            mask = np.abs(J_Acm2) > 0
            if np.any(mask):
                log_item = self.log_plot.plot(V[mask], np.log10(np.abs(J_Acm2[mask])), pen=pen)
                self.log_legend.addItem(log_item, label)

        if index == 1:  # All Files Combined
            for i, (label, V, J_Acm2) in enumerate(self.loaded_data):
                plot_one(label, V, J_Acm2, color_cycle[i % len(color_cycle)])
        elif index > 1 and index - 2 < len(self.loaded_data):
            label, V, J_Acm2 = self.loaded_data[index - 2]
            plot_one(label, V, J_Acm2, 'b')

        # Fixed axis windows
        (x0, x1), (y0, y1) = self._pv_axis_limits()
        self.iv_plot.setXRange(x0, x1, padding=0)
        self.iv_plot.setYRange(y0, y1, padding=0)

        (lx0, lx1), (ly0, ly1) = self._log_axis_limits()
        self.log_plot.setXRange(lx0, lx1, padding=0)
        self.log_plot.setYRange(ly0, ly1, padding=0)

    # ---------- rename feature ----------
    def rename_selected(self):
        idx = self.file_selector.currentIndex()
        if idx <= 1:
            QMessageBox.information(self, "Rename", "Please select a specific file label (not 'Select File' or 'All Files Combined').")
            return

        old_label = self.file_selector.currentText()
        new_label, ok = QInputDialog.getText(self, "Rename File", "New name:", text=old_label)
        if not ok:
            return
        new_label = new_label.strip()

        if new_label in ("", "Select File", "All Files Combined"):
            QMessageBox.warning(self, "Invalid name", "Please choose a non-empty name that is not reserved.")
            return

        if new_label != old_label:
            new_label = self._unique_label(new_label)

        # Update combo text
        self.file_selector.setItemText(idx, new_label)

        # Update raw labels
        for i, (label, V, I) in enumerate(self.loaded_raw):
            if label == old_label:
                self.loaded_raw[i] = (new_label, V, I)

        # Rebuild processed data (labels propagate everywhere)
        self._recalculate_from_raw()

    # ---------- export ----------
    def export_all(self):
        if not self.analysis_results:
            QMessageBox.warning(self, "No Data", "No analysis results to export.")
            return

        base_name, _ = QFileDialog.getSaveFileName(self, "Save Excel", "iv_results", "Excel Files (*.xlsx)")
        if not base_name:
            return
        if not base_name.endswith(".xlsx"):
            base_name += ".xlsx"
        base_path = os.path.splitext(base_name)[0]

        # --- Prepare metadata ---
        metadata = {
            "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Author": self.author_input.text(),
            "Description": self.desc_input.text(),
            "Cell Area (cm²)": self.area_input.value(),
            "Irradiance (W/cm²)": self.irr_input.value(),
            "Sample Description": self.sample_desc.text(),
            "Sample Type": self.sample_type.text(),
            "Curve": self.curve_type.currentText(),
            "Device Area": self.device_area.text(),
            "Thickness": self.thickness.text(),
            "Material": self.material.text(),
            "Date": self.date.text(),
            "Temperature": self.temperature.text(),
            "Irradiance Detail": self.irrad_details.text(),
            "Comments": self.comments.toPlainText()
        }

        metadata_df = pd.DataFrame(metadata.items(), columns=["Parameter", "Value"])

        headers = ["File Name", "Voc (V)", "Jsc (mA/cm²)", "Pmax (mW/cm²)", "FF (%)", "PCE (%)", "Rs (Ω·cm²)", "Rsh (Ω·cm²)"]
        results_df = pd.DataFrame(self.analysis_results, columns=headers)

        data = np.array(self.analysis_results)[:, 1:].astype(float)
        means = np.nanmean(data, axis=0)
        stds = np.nanstd(data, axis=0, ddof=1)
        summary_df = pd.DataFrame({
            "Metric": headers[1:],
            "Mean": np.round(means, 3),
            "Std Dev": np.round(stds, 3)
        })

        raw_rows = []
        for label, V, J_Acm2 in self.loaded_data:
            for v, j in zip(V, J_Acm2):
                raw_rows.append([label, v, j])
        raw_df = pd.DataFrame(raw_rows, columns=["File Name", "Voltage (V)", "Current Density (A/cm²)"])

        with pd.ExcelWriter(base_name, engine='xlsxwriter') as writer:
            metadata_df.to_excel(writer, index=False, sheet_name="Metadata")
            results_df.to_excel(writer, index=False, sheet_name="Results")
            summary_df.to_excel(writer, index=False, sheet_name="Summary")
            raw_df.to_excel(writer, index=False, sheet_name="Raw Data")

        # Fixed axis windows
        (x0, x1), (y0, y1) = self._pv_axis_limits()
        (lx0, lx1), (ly0, ly1) = self._log_axis_limits()

        # --- Export PDF ---
        pdf_path = f"{base_path}_all_plots.pdf"
        with PdfPages(pdf_path) as pdf:
            # grid page (linear IV)
            fig_grid, axs = plt.subplots(3, 3, figsize=(12, 12))  # updated to 3x3 grid
            axs = axs.flatten()
            for i, (label, V, J_Acm2) in enumerate(self.loaded_data):
                ax = axs[i]
                ax.plot(V, J_Acm2 * 1e3, label=label)
                ax.axhline(0, color='k', lw=1); ax.axvline(0, color='k', lw=1)
                ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
                ax.set_title(label); ax.set_xlabel("V (V)"); ax.set_ylabel("J (mA/cm²)")
                ax.grid(True); ax.legend(fontsize=8)
            for j in range(len(self.loaded_data), len(axs)):
                axs[j].axis("off")
            fig_grid.tight_layout(); pdf.savefig(fig_grid); plt.close(fig_grid)

            # combined plots + tables
            fig_combined = plt.figure(figsize=(11.7, 8.3))
            gs = fig_combined.add_gridspec(2, 2, height_ratios=[1, 1.2])

            # combined linear IV
            ax1 = fig_combined.add_subplot(gs[0, 0])
            for label, V, J_Acm2 in self.loaded_data:
                ax1.plot(V, J_Acm2 * 1e3, label=label)
            ax1.axhline(0, color='k', lw=1); ax1.axvline(0, color='k', lw=1)
            ax1.set_xlim(x0, x1); ax1.set_ylim(y0, y1)
            ax1.set_title("Combined I-V Curve"); ax1.set_xlabel("Voltage (V)"); ax1.set_ylabel("Current Density (mA/cm²)")
            ax1.grid(True); ax1.legend(fontsize=8)

            # combined log(|J|)
            ax2 = fig_combined.add_subplot(gs[0, 1])
            for label, V, J_Acm2 in self.loaded_data:
                m = np.abs(J_Acm2) > 0
                ax2.plot(V[m], np.log10(np.abs(J_Acm2[m])), label=label)
            ax2.axhline(0, color='k', lw=1); ax2.axvline(0, color='k', lw=1)
            ax2.set_xlim(lx0, lx1); ax2.set_ylim(ly0, ly1)
            ax2.set_title("Combined log(|J|)-V Curve"); ax2.set_xlabel("Voltage (V)"); ax2.set_ylabel("log₁₀(|J|) (A/cm²)")
            ax2.grid(True)

            ax_table1 = fig_combined.add_subplot(gs[1, 0]); ax_table1.axis('off')
            t1 = ax_table1.table(cellText=self.analysis_results, colLabels=headers, loc='center', cellLoc='center')
            t1.auto_set_font_size(False); t1.set_fontsize(8); t1.scale(1.1, 1.5)

            ax_table2 = fig_combined.add_subplot(gs[1, 1]); ax_table2.axis('off')
            summary_data = [["Metric", "Mean", "Std Dev"]]
            for i in range(len(headers[1:])):
                summary_data.append([headers[1:][i], f"{means[i]:.3f}", f"{stds[i]:.3f}"])
            t2 = ax_table2.table(cellText=summary_data, loc='center', cellLoc='center')
            t2.auto_set_font_size(False); t2.set_fontsize(9); t2.scale(1.2, 1.5)

            fig_combined.tight_layout(); pdf.savefig(fig_combined); plt.close(fig_combined)

        # --- Standalone images ---
        # Linear combined
        fig_civ, ax_civ = plt.subplots(figsize=(7, 5))
        for label, V, J_Acm2 in self.loaded_data:
            ax_civ.plot(V, J_Acm2 * 1e3, label=label)
        ax_civ.axhline(0, color='k', lw=1); ax_civ.axvline(0, color='k', lw=1)
        ax_civ.set_xlim(x0, x1); ax_civ.set_ylim(y0, y1)
        ax_civ.set_title("Combined I-V Curve"); ax_civ.set_xlabel("Voltage (V)"); ax_civ.set_ylabel("Current Density (mA/cm²)")
        ax_civ.grid(True); ax_civ.legend(fontsize=8)
        fig_civ.tight_layout(); fig_civ.savefig(f"{base_path}_combined_IV.png", dpi=300); plt.close(fig_civ)

        # Log combined
        fig_clog, ax_clog = plt.subplots(figsize=(7, 5))
        for label, V, J_Acm2 in self.loaded_data:
            m = np.abs(J_Acm2) > 0
            ax_clog.plot(V[m], np.log10(np.abs(J_Acm2[m])), label=label)
        ax_clog.axhline(0, color='k', lw=1); ax_clog.axvline(0, color='k', lw=1)
        ax_clog.set_xlim(lx0, lx1); ax_clog.set_ylim(ly0, ly1)
        ax_clog.set_title("Combined log(|J|)-V Curve"); ax_clog.set_xlabel("Voltage (V)"); ax_clog.set_ylabel("log₁₀(|J|) (A/cm²)")
        ax_clog.grid(True); ax_clog.legend(fontsize=8)
        fig_clog.tight_layout(); fig_clog.savefig(f"{base_path}_combined_logIV.png", dpi=300); plt.close(fig_clog)

        try:
            self.trend_canvas.figure.savefig(f"{base_path}_parameter_trends.png", dpi=300, bbox_inches='tight')
        except Exception as e:
            print("Trend export failed:", e)

        # Per-file IV & log plots
        for label, V, J_Acm2 in self.loaded_data:
            safe = _safe_filename(label).replace('.', '_', 1)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

            # linear
            ax1.plot(V, J_Acm2 * 1e3, label=label)
            ax1.axhline(0, color='k', lw=1); ax1.axvline(0, color='k', lw=1)
            ax1.set_xlim(x0, x1); ax1.set_ylim(y0, y1)
            ax1.set_title(f"I-V Curve: {label}")
            ax1.set_xlabel("Voltage (V)")
            ax1.set_ylabel("Current Density (mA/cm²)")
            ax1.grid(True); ax1.legend(fontsize=8)

            # log
            m = np.abs(J_Acm2) > 0
            ax2.plot(V[m], np.log10(np.abs(J_Acm2[m])), label=label)
            ax2.axhline(0, color='k', lw=1); ax2.axvline(0, color='k', lw=1)
            ax2.set_xlim(lx0, lx1); ax2.set_ylim(ly0, ly1)
            ax2.set_title(f"log(|J|)-V Curve: {label}")
            ax2.set_xlabel("Voltage (V)")
            ax2.set_ylabel("log₁₀(|J|) (A/cm²)")
            ax2.grid(True); ax2.legend(fontsize=8)

            fig.tight_layout(); fig.savefig(f"{base_path}_{safe}_iv_log.png", dpi=300); plt.close(fig)

        QMessageBox.information(
            self,
            "Export Complete",
            "All results exported to:\n"
            f"{base_path}.xlsx\n"
            f"{base_path}_all_plots.pdf\n"
            f"{base_path}_combined_IV.png\n"
            f"{base_path}_combined_logIV.png\n"
            f"{base_path}_parameter_trends.png"
        )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IVAnalyzer()
    window.show()
    sys.exit(app.exec_())
