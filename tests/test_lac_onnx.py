# -*- coding: utf-8 -*-
import importlib.util
import subprocess
import sys

import pytest

import jieba_rapid as jieba
import jieba_rapid.posseg as posseg

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None
    or importlib.util.find_spec("numpy") is None,
    reason="onnxruntime and numpy are required",
)

SAMPLES = [
    ("张三在北京市工作", [("张三", "PER"), ("在", "p"), ("北京市", "LOC"), ("工作", "n")]),
    ("我爱北京天安门", [("我", "r"), ("爱", "v"), ("北京", "LOC"), ("天安门", "LOC")]),
    (
        "今天天气不错，我们去公园散步。",
        [
            ("今天", "TIME"),
            ("天气", "n"),
            ("不错", "a"),
            ("，", "v"),
            ("我们", "r"),
            ("去", "v"),
            ("公园", "n"),
            ("散步", "v"),
            ("。", "v"),
        ],
    ),
    (
        "hello world 123 ABC-xyz",
        [("hello world 123 ABC", "nz"), ("-", "w"), ("xyz", "nz")],
    ),
    (
        "全角ＡＢＣ１２３，测试",
        [("全角ＡＢＣ１２３，测试", "nz")],
    ),
]


def test_import_does_not_initialize_onnx_runtime():
    code = (
        "import sys; import jieba_rapid; "
        "print('onnxruntime' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_local_lac_cut_and_posseg_consistency():
    assert jieba.enable_paddle() is None
    assert jieba.check_paddle_install["is_paddle_installed"] is True
    for text, expected in SAMPLES:
        assert jieba.lcut(text, use_paddle=True) == [word for word, _ in expected]
        got = [(p.word, p.flag) for p in posseg.lcut(text, use_paddle=True)]
        assert got == expected
        assert jieba.cut_parallel([text], use_paddle=True, progress=False) == [
            [word for word, _ in expected]
        ]


def test_empty_text_with_local_lac():
    assert jieba.enable_paddle() is None
    assert jieba.lcut("", use_paddle=True) == []
    assert list(jieba.cut("", use_paddle=True)) == []
    assert list(posseg.cut("", use_paddle=True)) == []
    assert posseg.lcut("", use_paddle=True) == []


def test_whitespace_and_oov_with_local_lac():
    assert jieba.enable_paddle() is None
    assert jieba.lcut("  首尾空格  ", use_paddle=True) == ["首尾", "空格"]
    assert jieba.lcut("   ", use_paddle=True) == []
    assert posseg.lcut("   ", use_paddle=True) == []
    text = "囧rz 生僻字 𠀀 测试"
    assert jieba.lcut(text, use_paddle=True) == ["囧rz 生僻字   测试"]
    assert [(p.word, p.flag) for p in posseg.lcut(text, use_paddle=True)] == [
        ("囧rz 生僻字   测试", "nz")
    ]
    from jieba_rapid.lac_small import predict

    result = predict.get_result("张三在北京市工作")
    assert isinstance(result, list)
    assert result == [["张三", "在", "北京市", "工作"], ["PER", "p", "LOC", "n"]]
