"""Offscreen checks for monochrome controls and full-color camera content."""

from pathlib import Path
import unittest

from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QApplication

from preview import PreviewPanel, application_icon, camera_icon
from reference import ReferencePanel
from theme import apply_theme
from window import SelectionBox


class ThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["theme-test", "-platform", "offscreen"])
        apply_theme(cls.app)

    def test_icons_are_monochrome_at_all_launcher_sizes(self):
        icon = application_icon()
        self.assertTrue(camera_icon(40).toImage().allGray())
        self.assertIn(QSize(16, 16), icon.availableSizes())
        self.assertIn(QSize(256, 256), icon.availableSizes())
        for size in icon.availableSizes():
            image = icon.pixmap(size).toImage()
            self.assertFalse(image.isNull())
            self.assertTrue(image.allGray())

    def test_dropdown_draws_a_contrasting_selected_row(self):
        box = SelectionBox()
        self.addCleanup(box.close)
        box.addItems(["Classic", "SimSwap"])
        box.resize(200, 36)
        box.show()
        box.showPopup()
        self.addCleanup(box.hidePopup)
        self.app.processEvents()
        view = box.view()
        image = view.viewport().grab().toImage()
        self.assertTrue(image.allGray())
        # Sample both backgrounds clear of text and the focus rectangle.
        samples = []
        for row in (0, 1):
            rect = view.visualRect(box.model().index(row, 0))
            x, y = rect.right() - 12, rect.center().y()
            scale = image.devicePixelRatio()
            samples.append(image.pixelColor(round(x * scale), round(y * scale)).lightness())
        self.assertGreater(samples[0] - samples[1], 140)

    def test_camera_and_reference_images_keep_their_colors(self):
        color = QColor(35, 116, 205)
        image = QImage(160, 120, QImage.Format.Format_RGB888)
        image.fill(color)
        for portrait in (False, True):
            panel = PreviewPanel("Camera", "FPS", portrait=portrait)
            self.addCleanup(panel.close)
            panel.resize(420, 300)
            panel.show()
            self.app.processEvents()
            self.assertTrue(panel.grab().toImage().allGray())
            panel.show_frame(QPixmap.fromImage(image))
            self.app.processEvents()
            rendered = panel._video.grab().toImage()
            self.assertEqual(rendered.pixelColor(rendered.rect().center()), color)

        reference = ReferencePanel()
        reference._pending = (Path("portrait.png"), image)
        reference.finish_check(object(), "")
        thumbnail = reference._thumbnail.pixmap().toImage()
        self.assertEqual(thumbnail.pixelColor(thumbnail.rect().center()), color)
