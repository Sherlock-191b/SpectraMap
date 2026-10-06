
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QGroupBox, QLabel, QVBoxLayout, QWidget


class InitialPreviewPanel(QWidget):
    """Display parsed header metadata and a structural grid preview."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(5, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)
        self.metadata_label = QLabel("No dataset loaded")
        self.metadata_label.setWordWrap(True)
        metadata_group = QGroupBox("Header information")
        metadata_layout = QVBoxLayout(metadata_group)
        metadata_layout.addWidget(self.metadata_label)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas, stretch=3)
        layout.addWidget(metadata_group, stretch=1)

    def show_header_information(self, metadata):
        """Display interpreted metadata in a readable summary."""
        text = (
            f"Spatial size: {metadata.size_x} × {metadata.size_y} pixels<br>"
            f"Spectral points: {metadata.size_graph}<br>"
            f"Scan width: {metadata.scan_width:g} {metadata.scan_unit}<br>"
            f"Scan height: {metadata.scan_height:g} {metadata.scan_unit}<br>"
            f"Scan origin X: {metadata.scan_origin_x:g}<br>"
            f"Scan origin Y: {metadata.scan_origin_y:g}<br>"
            f"Scan origin Z: {metadata.scan_origin_z:g}<br>"
            f"Spectral unit: {metadata.x_axis_unit}<br>"
            f"Intensity unit: {metadata.data_unit}"
        )
        self.metadata_label.setText(text)

    def show_representative_grid(self, metadata):
        """Draw a structural grid without displaying measured values."""
        self.axes.clear()
        self.axes.set_xlim(
            0,
            metadata.scan_width,
        )

        self.axes.set_ylim(
            0,
            metadata.scan_height,
        )

        if metadata.size_x <= 0 or metadata.size_y <= 0:
            raise ValueError(
                "Preview grid dimensions must be positive"
            )

        pixel_box_aspect = (
            metadata.size_y
            / metadata.size_x
        )

        self.axes.set_box_aspect(
            pixel_box_aspect
        )

        self.axes.set_aspect(
            "auto",
        )
        self.axes.set_xticks([i * metadata.scan_width / metadata.size_x for i in range(metadata.size_x + 1)], minor=True)
        self.axes.set_yticks([i * metadata.scan_height / metadata.size_y for i in range(metadata.size_y + 1)], minor=True)
        self.axes.grid(which="minor", color="lightgray", linewidth=0.4)
        for spine in self.axes.spines.values():
            spine.set_color("black")
            spine.set_linewidth(1.5)
        self.axes.set_xlabel(f"X position ({metadata.scan_unit})")
        self.axes.set_ylabel(f"Y position ({metadata.scan_unit})")
        self.axes.set_title(f"Representative grid: {metadata.size_x} × {metadata.size_y}")
        self.canvas.draw_idle()

    def clear_preview(self):
        """Remove the current grid and metadata summary."""
        self.axes.clear()
        self.axes.set_axis_off()
        self.metadata_label.setText("No dataset loaded")
        self.canvas.draw_idle()