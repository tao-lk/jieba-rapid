# -*- coding: utf-8 -*-
import os
import pathlib
import subprocess
import sys

import jieba_rapid as jieba
from jieba_rapid import _skill_install

REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])


def test_bundled_skill_layout_and_metadata():
    source = pathlib.Path(_skill_install.skill_source())
    assert source.is_dir()
    skill_md = source / "SKILL.md"
    assert skill_md.is_file()
    text = skill_md.read_text(encoding="utf-8")
    assert "name: jieba-rapid" in text
    assert "version: %s" % jieba.__version__ in text
    for name in ("api.md", "analysis.md", "parallel.md", "pitfalls.md"):
        assert (source / "references" / name).is_file()


def test_skill_install_skips_same_version_and_preserves_user_files(tmp_path):
    dest = _skill_install.install(jieba.__version__, dest_root=str(tmp_path))
    assert dest is not None
    dest_path = pathlib.Path(dest)
    assert (dest_path / "SKILL.md").is_file()
    assert (dest_path / "references" / "analysis.md").is_file()
    stamp = dest_path / ".jieba-rapid-version"
    assert stamp.read_text(encoding="utf-8") == jieba.__version__
    user_file = dest_path / "notes.md"
    user_file.write_text("keep me", encoding="utf-8")
    assert _skill_install.install(jieba.__version__, dest_root=str(tmp_path)) is None
    assert user_file.read_text(encoding="utf-8") == "keep me"
    forced = _skill_install.install(
        jieba.__version__, dest_root=str(tmp_path), force=True
    )
    assert forced == dest
    assert user_file.read_text(encoding="utf-8") == "keep me"


def test_skill_install_respects_env_and_version_change(tmp_path, monkeypatch):
    monkeypatch.setenv("JIEBA_RAPID_NO_SKILL", "1")
    assert _skill_install.install(jieba.__version__, dest_root=str(tmp_path)) is None
    monkeypatch.delenv("JIEBA_RAPID_NO_SKILL", raising=False)
    first_version = jieba.__version__
    second_version = first_version + ".1"
    dest = _skill_install.install(first_version, dest_root=str(tmp_path))
    assert dest is not None
    stamp = pathlib.Path(dest) / ".jieba-rapid-version"
    assert stamp.read_text(encoding="utf-8") == first_version
    dest_new = _skill_install.install(second_version, dest_root=str(tmp_path))
    assert dest_new == dest
    assert stamp.read_text(encoding="utf-8") == second_version


def test_import_syncs_bundled_skill_to_user_directory(tmp_path):
    env = os.environ.copy()
    env.pop("JIEBA_RAPID_NO_SKILL", None)
    env["HOME"] = str(tmp_path)
    env["USERPROFILE"] = str(tmp_path)
    env["PYTHONPATH"] = REPO_ROOT
    result = subprocess.run(
        [sys.executable, "-c", "import jieba_rapid"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    dest = tmp_path / ".agents" / "skills" / "jieba-rapid"
    assert (dest / "SKILL.md").is_file()
    assert (dest / ".jieba-rapid-version").read_text(encoding="utf-8") == jieba.__version__
