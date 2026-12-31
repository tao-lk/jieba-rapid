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
