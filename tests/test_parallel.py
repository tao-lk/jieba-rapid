# -*- coding: utf-8 -*-
import io
import os
import pathlib
import subprocess
import sys

import pytest

import jieba_rapid as jieba
import jieba_rapid.finalseg as finalseg


SAMPLES = [
    "我来到北京清华大学",
    "他来到了网易杭研大厦",
    "小明硕士毕业于中国科学院计算所",
    "abc 3.14% 中文混合 English-test",
    "关键词抽取和特征词抽取是文本分析任务",
    "",
    "!!!",
    "第一行\n第二行  空格",
]


def test_cut_parallel_matches_sequential_modes():
    for cut_all, HMM in ((False, True), (False, False), (True, True), (True, False)):
        got = jieba.cut_parallel(
            SAMPLES,
            threads="auto",
            cut_all=cut_all,
            HMM=HMM,
            progress=False,
        )
        expected = [jieba.lcut(sentence, cut_all=cut_all, HMM=HMM) for sentence in SAMPLES]
        assert got == expected


def test_cut_parallel_preserves_order_for_generator_bytes_and_single():
    items = [
        SAMPLES[0].encode("gbk"),
        "abc 3.14% 中文".encode("utf-8"),
        b"",
        "",
        b"!!!",
        SAMPLES[1],
    ]
    got = jieba.cut_parallel((item for item in items), threads=3, progress=False)
    expected = [jieba.lcut(item) for item in items]
    assert got == expected
    assert jieba.cut_parallel(SAMPLES[0], progress=False) == [jieba.lcut(SAMPLES[0])]
    assert jieba.lcut_parallel(SAMPLES, threads=2, progress=False) == [
        jieba.lcut(sentence) for sentence in SAMPLES
    ]
    assert jieba.cut_parallel([], progress=False) == []


def test_cut_parallel_custom_tokenizer_and_dictionary_path(tmp_path):
    dict_path = tmp_path / "mini_dict.txt"
    dict_path.write_bytes("编程 100 n\n语言 50 n\n中文 80 n\n".encode("utf-8"))
    tokenizer = jieba.Tokenizer(str(dict_path))
    docs = ["编程语言", "中文编程语言", "!!!", "编程 语言"]
    got = jieba.cut_parallel(docs, model=tokenizer, threads=2, progress=False)
    expected = [tokenizer.lcut(sentence) for sentence in docs]
    assert got == expected
    assert tokenizer.initialized is True

    by_path = jieba.cut_parallel(["编程语言"], model=str(dict_path), threads="auto", progress=False)
    assert by_path == [["编程", "语言"]]

    fresh = jieba.Tokenizer()
    jieba.cut_parallel(["!!!"], model=fresh, threads=1, progress=False)
    assert fresh.initialized is False


def test_cut_parallel_honors_user_dict_and_force_split():
    tokenizer = jieba.Tokenizer()
    word = "并发测试词条"
    tokenizer.load_userdict(io.BytesIO(("%s 100 n\n" % word).encode("utf-8")))
    try:
        docs = [word, "我来到北京清华大学", word + "和" + word]
        got = jieba.cut_parallel(docs, model=tokenizer, threads=2, progress=False)
        assert got == [tokenizer.lcut(sentence) for sentence in docs]
        tokenizer.del_word(word)
        got_split = jieba.cut_parallel(docs, model=tokenizer, threads="auto", progress=False)
        assert got_split == [tokenizer.lcut(sentence) for sentence in docs]
    finally:
        tokenizer.del_word(word)
        finalseg.Force_Split_Words.discard(word)


def test_cut_parallel_subclass_fallback_and_progress_switch():
    class CustomTokenizer(jieba.Tokenizer):
        def lcut(self, sentence, cut_all=False, HMM=True, use_paddle=False):
            return ["custom", sentence]

    tokenizer = CustomTokenizer()
    got = jieba.cut_parallel(["甲乙", "丙丁"], model=tokenizer, threads=2, progress=False)
    assert got == [["custom", "甲乙"], ["custom", "丙丁"]]

    class CustomCutTokenizer(jieba.Tokenizer):
        def cut(self, sentence, cut_all=False, HMM=True, use_paddle=False):
            yield "cut"
            yield sentence

    tokenizer2 = CustomCutTokenizer()
    got2 = jieba.cut_parallel(["甲乙"], model=tokenizer2, threads=1, progress=False)
    assert got2 == [["cut", "甲乙"]]


def test_cut_parallel_argument_validation():
    for bad in ("x", "manual", "", 0, -1):
        if isinstance(bad, str):
            with pytest.raises(ValueError):
                jieba.cut_parallel(["分词"], threads=bad, progress=False)
        else:
            with pytest.raises(ValueError):
                jieba.cut_parallel(["分词"], threads=bad, progress=False)
    assert jieba.cut_parallel(["分词"], threads="AUTO", progress=False) == [jieba.lcut("分词")]
    for bad in (True, 1.5, object()):
        with pytest.raises(TypeError):
            jieba.cut_parallel(["分词"], threads=bad, progress=False)
    with pytest.raises(TypeError):
        jieba.cut_parallel(["分词"], model=object(), progress=False)
    with pytest.raises(TypeError):
        jieba.cut_parallel(["分词"], threads="auto", progress=False, HMM="bad")


def test_cut_parallel_native_progress_on_stderr():
    repo_root = str(pathlib.Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    code_on = (
        "import jieba_rapid as j; j.setLogLevel(60); "
        "r=j.cut_parallel(['我来到北京清华大学']*30, threads='auto', progress=True); "
        "print(len(r))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code_on],
        capture_output=True,
        cwd=repo_root,
        env=env,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == b"30"
    assert b"100%" in result.stderr
    assert b"ETA" in result.stderr
    assert b"\r" in result.stderr

    code_off = (
        "import jieba_rapid as j; j.setLogLevel(60); "
        "r=j.cut_parallel(['我来到北京清华大学']*30, threads='auto', progress=False); "
        "print(len(r))"
    )
    result_off = subprocess.run(
        [sys.executable, "-c", code_off],
        capture_output=True,
        cwd=repo_root,
        env=env,
    )
    assert result_off.returncode == 0
    assert result_off.stdout.strip() == b"30"
    assert result_off.stderr == b""


LONG_TEXT = "".join(SAMPLES) * 1500


def _restore_parallel_config(config):
    jieba.set_parallel(config["enabled"], threads=config["threads"])


def test_default_cut_parallel_equivalence_and_progress_hidden():
    old = jieba.get_parallel_config()
    try:
        jieba.set_parallel(True, threads="auto")
        for cut_all, HMM in ((False, True), (False, False), (True, True), (True, False)):
            serial = jieba.lcut(LONG_TEXT, cut_all=cut_all, HMM=HMM, parallel=False)
            auto = jieba.lcut(LONG_TEXT, cut_all=cut_all, HMM=HMM)
            auto4 = jieba.lcut(
                LONG_TEXT, cut_all=cut_all, HMM=HMM, parallel=True, threads=4
            )
            generator = list(jieba.cut(LONG_TEXT, cut_all=cut_all, HMM=HMM))
            assert serial == auto == auto4 == generator
        for HMM in (True, False):
            serial_search = jieba.lcut_for_search(LONG_TEXT, HMM=HMM, parallel=False)
            auto_search = jieba.lcut_for_search(LONG_TEXT, HMM=HMM)
            assert serial_search == auto_search
            assert list(jieba.cut_for_search(LONG_TEXT, HMM=HMM)) == auto_search
    finally:
        _restore_parallel_config(old)


def test_default_cut_parallel_user_dict_force_split_and_bytes():
    old = jieba.get_parallel_config()
    word = "默认并发测试词条"
    try:
        jieba.set_parallel(True, threads="auto")
        jieba.add_word(word)
        assert jieba.lcut(LONG_TEXT + word) == jieba.lcut(
            LONG_TEXT + word, parallel=False
        )
        jieba.del_word(word)
        jieba.suggest_freq((word[0], word[1]), True)
        try:
            assert jieba.lcut(LONG_TEXT + word) == jieba.lcut(
                LONG_TEXT + word, parallel=False
            )
        finally:
            jieba.suggest_freq((word[0], word[1]), False)
        text_bytes = LONG_TEXT.encode("utf-8")
        assert jieba.lcut(text_bytes) == jieba.lcut(text_bytes, parallel=False)
    finally:
        jieba.del_word(word)
        finalseg.Force_Split_Words.discard(word)
        _restore_parallel_config(old)


def test_default_cut_parallel_config_switch_and_validation():
    old = jieba.get_parallel_config()
    try:
        jieba.set_parallel(False)
        assert jieba.get_parallel_config()["enabled"] is False
        assert jieba.get_parallel_config()["progress"] is False
        assert jieba.lcut(LONG_TEXT) == jieba.lcut(LONG_TEXT, parallel=True)
        assert list(jieba.cut(LONG_TEXT)) == jieba.lcut(LONG_TEXT, parallel=True)
        assert jieba.lcut_for_search(LONG_TEXT) == jieba.lcut_for_search(
            LONG_TEXT, parallel=True
        )

        jieba.set_parallel(True, threads=3)
        assert jieba.get_parallel_config()["threads"] == 3
        assert jieba.lcut(LONG_TEXT) == jieba.lcut(LONG_TEXT, parallel=False)
        assert jieba.lcut(LONG_TEXT, threads=2) == jieba.lcut(
            LONG_TEXT, parallel=False
        )
        assert jieba.lcut(LONG_TEXT, parallel=False) == jieba.lcut(
            LONG_TEXT, parallel=False, threads="auto"
        )

        with pytest.raises(TypeError):
            jieba.set_parallel(1)
        for bad in ("manual", "", 0, -1):
            with pytest.raises(ValueError):
                jieba.set_parallel(True, threads=bad)
        for bad in (True, 1.5, object()):
            with pytest.raises(TypeError):
                jieba.set_parallel(True, threads=bad)
            with pytest.raises(TypeError):
                jieba.lcut("中文", threads=bad)
        with pytest.raises(TypeError):
            jieba.lcut("中文", parallel="yes")
        with pytest.raises(ValueError):
            jieba.lcut("中文", threads=0)
    finally:
        _restore_parallel_config(old)


def test_default_cut_parallel_emits_no_progress_and_matches_serial_in_subprocess():
    repo_root = str(pathlib.Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    code = r"""
import io, contextlib, jieba_rapid as j
j.setLogLevel(60)
text = '我来到北京清华大学，他来到了网易杭研大厦。\n' * 2000
err = io.StringIO()
with contextlib.redirect_stderr(err):
    a = j.lcut(text)
    b = list(j.cut(text))
    c = j.lcut_for_search(text)
    d = j.lcut(text, parallel=False)
    e = j.lcut_for_search(text, parallel=False)
assert a == b == d and c == e and err.getvalue() == ''
print('ok')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        cwd=repo_root,
        env=env,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert result.stdout.strip() == b"ok"
    assert result.stderr == b""
