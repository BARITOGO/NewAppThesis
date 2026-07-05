"""Sidebar panel showing live detection counts as colored cards."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from streaming_engine import SessionStats


class _CountCard(QFrame):
    def __init__(self, label_text: str, bg_color: str, fg_color: str, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            f"background-color: {bg_color}; border-radius: 8px;"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)

        self.count_label = QLabel("0")
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.count_label.setStyleSheet(f"color: {fg_color}; font-size: 48px; font-weight: bold; background: transparent;")

        self.title_label = QLabel(label_text)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet(f"color: {fg_color}; font-size: 14px; background: transparent;")

        layout.addWidget(self.count_label)
        layout.addWidget(self.title_label)

    def set_count(self, value: int) -> None:
        self.count_label.setText(str(value))


class StatsPanel(QWidget):
    """Displays TOTAL/HIGH/MID/LOW counts as styled cards."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        self.total_card = _CountCard("TOTAL DETECTED TREES", "#2d2d44", "#ffffff")
        self.high_card = _CountCard("HIGH RISK", "#8b0000", "#ffffff")
        self.mid_card = _CountCard("MID RISK", "#b8860b", "#1a1a2e")
        self.low_card = _CountCard("LOW RISK", "#1a5c1a", "#ffffff")

        for card in (self.total_card, self.high_card, self.mid_card, self.low_card):
            layout.addWidget(card)

    def update(self, stats: SessionStats) -> None:  # noqa: A003 (matches spec API)
        self.total_card.set_count(stats.total)
        self.high_card.set_count(stats.counts.get("HIGH", 0))
        self.mid_card.set_count(stats.counts.get("MID", 0))
        self.low_card.set_count(stats.counts.get("LOW", 0))
