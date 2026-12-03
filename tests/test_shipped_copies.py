"""Copies of the shipped files in the settings folder: made once, kept when
edited, brought up to a newer shipped file when not."""

import os

from fibsem import config as cfg
from fibsem import shipped_copies
from fibsem.applications.autolamella import config as al_cfg
from fibsem.applications.autolamella.experiment_setup import default_protocol_path


def _folders(tmp_path):
    source, target = tmp_path / "shipped", tmp_path / "home"
    source.mkdir()
    (source / "a.yaml").write_text("a: 1\n")
    (source / "b.yaml").write_text("b: 1\n")
    (source / "notes.txt").write_text("not copied\n")
    return source, target


def test_missing_copies_are_made(tmp_path):
    source, target = _folders(tmp_path)
    copies = shipped_copies.copy_shipped(str(source), str(target))
    assert sorted(copies) == ["a.yaml", "b.yaml"]
    assert (target / "a.yaml").read_text() == "a: 1\n"
    assert not (target / "notes.txt").exists()


def test_an_unedited_copy_follows_a_newer_shipped_file(tmp_path):
    source, target = _folders(tmp_path)
    shipped_copies.copy_shipped(str(source), str(target))
    (source / "a.yaml").write_text("a: 2\n")
    shipped_copies.copy_shipped(str(source), str(target))
    assert (target / "a.yaml").read_text() == "a: 2\n"


def test_an_edited_copy_is_kept(tmp_path, caplog):
    source, target = _folders(tmp_path)
    shipped_copies.copy_shipped(str(source), str(target))
    (target / "a.yaml").write_text("a: mine\n")
    (source / "a.yaml").write_text("a: 2\n")
    with caplog.at_level("INFO"):
        shipped_copies.copy_shipped(str(source), str(target))
    assert (target / "a.yaml").read_text() == "a: mine\n"
    assert "newer a.yaml" in caplog.text
    caplog.clear()
    with caplog.at_level("INFO"):
        shipped_copies.copy_shipped(str(source), str(target))
    assert "newer a.yaml" not in caplog.text  # said once
    (source / "a.yaml").write_text("a: 3\n")
    shipped_copies.copy_shipped(str(source), str(target))
    assert (target / "a.yaml").read_text() == "a: mine\n"


def test_a_file_the_operator_made_is_never_touched(tmp_path):
    source, target = _folders(tmp_path)
    target.mkdir()
    (target / "a.yaml").write_text("a: theirs\n")
    copies = shipped_copies.copy_shipped(str(source), str(target))
    assert (target / "a.yaml").read_text() == "a: theirs\n"
    assert "a.yaml" not in copies


def test_home_copy_maps_only_shipped_files_with_a_copy(tmp_path):
    source, target = _folders(tmp_path)
    shipped_copies.copy_shipped(str(source), str(target))
    assert shipped_copies.home_copy(
        str(source / "a.yaml"), str(source), str(target)
    ) == str(target / "a.yaml")
    other = str(tmp_path / "elsewhere.yaml")
    assert shipped_copies.home_copy(other, str(source), str(target)) == other
    assert shipped_copies.home_copy(None, str(source), str(target)) is None


def test_the_settings_folder_holds_the_shipped_configurations():
    copy = cfg.home_configuration(cfg.MICROSCOPE_CONFIGURATION_PATH)
    assert os.path.dirname(copy) == cfg.HOME_MICROSCOPE_CONFIG_PATH
    assert os.path.isfile(copy)


def test_a_new_experiment_starts_from_the_protocol_copy():
    assert default_protocol_path() == os.path.join(
        al_cfg.USER_PROTOCOL_PATH, os.path.basename(al_cfg.TASK_PROTOCOL_PATH)
    )
