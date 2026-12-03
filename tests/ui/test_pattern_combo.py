"""The pattern picker: headings, readable names, saved names as values, and
typing to filter."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import pytest

pytest.importorskip("qtpy.QtWidgets")

from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from fibsem.milling.patterning import get_pattern_names
from fibsem.ui.widgets import pattern_combo
from fibsem.ui.widgets.pattern_combo import PatternComboBox

_app = QApplication.instance() or QApplication(sys.argv)


def test_every_built_in_pattern_has_a_heading():
    names = get_pattern_names()
    groups = pattern_combo.grouped(names)
    assert [g for g, _ in groups] == [
        "Basic",
        "Lamella",
        "Stress Relief",
        "Liftout",
        "Fiducial",
        "Other",
    ]
    listed = [n for _, members in groups for n in members]
    assert sorted(listed) == sorted(names)


def test_a_plugin_pattern_goes_last_under_more():
    groups = pattern_combo.grouped(["Rectangle", "zeta", "Alpha"])
    assert groups == [("Basic", ["Rectangle"]), ("More", ["Alpha", "zeta"])]


def test_names_read_as_words():
    assert pattern_combo.label("SerialSection") == "Serial Section"
    assert pattern_combo.label("ArrayPattern") == "Array"
    assert pattern_combo.label("TriForce") == "TriForce"
    assert pattern_combo.label("Dotted Fiducial") == "Dotted Fiducial"


def test_headings_cannot_be_picked_and_values_are_saved_names():
    combo = PatternComboBox(get_pattern_names(), value="SerialSection")
    assert combo.value() == "SerialSection"
    assert combo.currentText() == "Serial Section"
    assert combo.itemText(0) == "BASIC"
    assert not combo.model().item(0).isEnabled()
    assert PatternComboBox(get_pattern_names()).value() == "Rectangle"


def test_typing_filters_and_picking_sets_the_pattern():
    combo = PatternComboBox(get_pattern_names(), value="Rectangle", filterable=True)
    combo.show()
    edit = combo.lineEdit()
    edit.setFocus()
    edit.clear()
    QTest.keyClicks(edit, "tre")
    _app.processEvents()
    model = combo.completer().completionModel()
    found = [model.index(i, 0).data() for i in range(model.rowCount())]
    assert found == ["Trench", "Trapezoid Trench", "Trench Bitmap"]
    combo.completer().activated.emit("Trapezoid Trench")
    assert combo.value() == "TrapezoidTrench"
    assert edit.text() == "Trapezoid Trench"
    combo.deleteLater()
