# -*- coding: utf-8 -*-
import os
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])


def run_cli(args, tmp_path, stdin_text=None):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "jieba_rapid", "-q"] + list(args),
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(tmp_path),
        env=env,
    )


@pytest.fixture
def input_file(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("我来到北京清华大学\n他来到了网易杭研大厦\n", encoding="utf-8")
    return str(path)


def test_cli_default(input_file, tmp_path):
    result = run_cli([input_file], tmp_path)
    assert result.returncode == 0
    assert result.stdout == "我 / 来到 / 北京 / 清华大学\n他 / 来到 / 了 / 网易 / 杭研 / 大厦\n"
    assert result.stderr == ""


def test_cli_delimiter_and_no_hmm(input_file, tmp_path):
    result = run_cli(["-d", "|", "-n", input_file], tmp_path)
    assert result.returncode == 0
    assert result.stdout == "我|来到|北京|清华大学\n他|来到|了|网易|杭|研|大厦\n"


def test_cli_cut_all(input_file, tmp_path):
    result = run_cli(["-a", input_file], tmp_path)
    assert result.returncode == 0
    assert result.stdout.splitlines()[0] == "我 / 来到 / 北京 / 清华 / 清华大学 / 华大 / 大学"


def test_cli_pos(input_file, tmp_path):
    result = run_cli(["-p", ":", input_file], tmp_path)
    assert result.returncode == 0
    assert result.stdout == (
        "我:r / 来到:v / 北京:ns / 清华大学:nt\n"
        "他:r / 来到:v / 了:ul / 网易:n / 杭:j / 研:vn / 大厦:n\n"
    )


def test_cli_user_dict(tmp_path):
    user_dict = tmp_path / "user.txt"
    user_dict.write_text("量子计算平台 100 nz\n", encoding="utf-8")
    result = run_cli(["-p", ":", "-u", str(user_dict)], tmp_path, stdin_text="量子计算平台很强大\n")
    assert result.returncode == 0
    assert result.stdout.startswith("量子计算平台:nz / ")


def test_cli_custom_dict(tmp_path):
    dictionary = tmp_path / "dict.txt"
    dictionary.write_text("编程 100 n\n语言 50 n\n", encoding="utf-8")
    result = run_cli(["-D", str(dictionary), "-n"], tmp_path, stdin_text="编程语言\n")
    assert result.returncode == 0
    assert result.stdout == "编程 / 语言\n"


def test_cli_version(tmp_path):
    result = run_cli(["-V"], tmp_path)
    assert result.returncode == 0
    assert "0.0.5" in result.stdout
