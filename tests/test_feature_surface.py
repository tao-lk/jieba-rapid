# -*- coding: utf-8 -*-
import importlib.util
import io
import os
import pathlib
import subprocess
import sys

import pytest

import jieba_rapid as jieba
import jieba_rapid.finalseg as finalseg
import jieba_rapid.posseg as pseg

REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])


def tagged_cut(sentence, HMM=True):
    return [(item.word, item.flag) for item in pseg.cut(sentence, HMM=HMM)]


def test_module_level_aliases_and_dict_helpers():
    assert jieba.get_FREQ("清华大学") > 0
    assert jieba.get_FREQ("不存在的词条", 7) == 7
    assert jieba.user_word_tag_tab is jieba.dt.user_word_tag_tab
    sentence = "我来到北京清华大学"
    dag = jieba.get_DAG(sentence)
    assert set(dag) == set(range(len(sentence)))
    route = {}
    jieba.calc(sentence, dag, route)
    assert len(route) == len(sentence) + 1
    assert route[len(sentence)] == (0, 0)
    assert callable(jieba.initialize)
    assert callable(jieba.get_dict_file)
    assert callable(jieba.set_dictionary)
    assert jieba.lcut("我来到北京清华大学") == ["我", "来到", "北京", "清华大学"]


def test_gen_pfdict_and_invalid_dictionary():
    stream = io.BytesIO("北京 10 ns\n大学 20 n\n".encode("utf-8"))
    lfreq, ltotal = jieba.Tokenizer.gen_pfdict(stream)
    assert lfreq["北京"] == 10
    assert lfreq["大学"] == 20
    assert lfreq["北"] == 0
    assert lfreq["大"] == 0
    assert ltotal == 30
    assert stream.closed
    bad = io.BytesIO("没有词频的非法行\n".encode("utf-8"))
    with pytest.raises(ValueError, match="invalid dictionary entry"):
        jieba.Tokenizer.gen_pfdict(bad)


def test_userdict_edge_cases_and_pos_sync():
    tokenizer = jieba.Tokenizer()
    postokenizer = pseg.POSTokenizer(tokenizer)
    data = "\ufeff测试词 30 n\n\n另一词 nz\n只有词\n".encode("utf-8")
    tokenizer.load_userdict(io.BytesIO(data))
    words = ("测试词", "另一词", "只有词")
    try:
        assert tokenizer.FREQ["测试词"] == 30
        assert tokenizer.FREQ["另一词"] >= 1
        assert tokenizer.FREQ["只有词"] >= 1
        assert tokenizer.user_word_tag_tab["测试词"] == "n"
        assert tokenizer.user_word_tag_tab["另一词"] == "nz"
        tags = [(item.word, item.flag) for item in postokenizer.cut("测试词和另一词", HMM=False)]
        assert ("测试词", "n") in tags
        assert ("另一词", "nz") in tags
    finally:
        for word in words:
            tokenizer.del_word(word)
            finalseg.Force_Split_Words.discard(word)

    text_tokenizer = jieba.Tokenizer()
    text_tokenizer.load_userdict(io.StringIO("文本词条 20 n\n"))
    try:
        assert text_tokenizer.FREQ["文本词条"] == 20
        assert text_tokenizer.user_word_tag_tab["文本词条"] == "n"
    finally:
        text_tokenizer.del_word("文本词条")
        finalseg.Force_Split_Words.discard("文本词条")

    invalid = jieba.Tokenizer()
    with pytest.raises(ValueError, match="must be utf-8"):
        invalid.load_userdict(io.BytesIO(b"\xff\xfe\xfa\n"))


def test_tokenize_offsets_and_errors():
    sentence = "我来到北京清华大学abc 123"
    default_tokens = list(jieba.tokenize(sentence))
    search_tokens = list(jieba.tokenize(sentence, mode="search"))
    hmm_off_tokens = list(jieba.tokenize(sentence, HMM=False))
    assert "".join(w for w, _, _ in default_tokens) == sentence
    assert all(sentence[start:end] == word for word, start, end in default_tokens)
    assert all(sentence[start:end] == word for word, start, end in search_tokens)
    assert all(sentence[start:end] == word for word, start, end in hmm_off_tokens)
    assert any(word == "清华" for word, _, _ in search_tokens)
    assert any(word == "清华大学" for word, _, _ in search_tokens)
    with pytest.raises(ValueError):
        list(jieba.tokenize(b"abc"))


def expected_search_tokens(sentence, HMM=True):
    out = []
    for word in jieba.lcut(sentence, HMM=HMM):
        if len(word) > 2:
            for i in range(len(word) - 1):
                gram = word[i:i + 2]
                if jieba.dt.FREQ.get(gram):
                    out.append(gram)
        if len(word) > 3:
            for i in range(len(word) - 2):
                gram = word[i:i + 3]
                if jieba.dt.FREQ.get(gram):
                    out.append(gram)
        out.append(word)
    return out


def test_search_mode_short_word_pruning_equivalence():
    samples = [
        "我来到北京清华大学",
        "小明硕士毕业于中国科学院计算所，后在日本京都大学深造",
        "永和服装饰品有限公司",
        "abc 123 中文混合 English-test 3.14% e-mail@test.com",
        "关键词抽取和摘要抽取是文本分析的重要任务。",
    ]
    for sentence in samples:
        for HMM in (True, False):
            assert jieba.lcut_for_search(sentence, HMM=HMM) == expected_search_tokens(sentence, HMM)
    assert jieba.lcut_for_search("我", HMM=False) == ["我"]
    assert jieba.lcut_for_search("北京", HMM=False) == ["北京"]
    assert jieba.lcut_for_search("来到", HMM=False) == ["来到"]
    assert "清华" in jieba.lcut_for_search("清华大学", HMM=False)


def test_posseg_custom_dictionary_and_bytes(tmp_path):
    dict_path = tmp_path / "mini_dict.txt"
    dict_path.write_text("编程 100 n\n语言 50 n\n", encoding="utf-8")
    tokenizer = jieba.Tokenizer(str(dict_path))
    postokenizer = pseg.POSTokenizer(tokenizer)
    assert [(p.word, p.flag) for p in postokenizer.cut("编程语言", HMM=False)] == [
        ("编程", "n"), ("语言", "n")
    ]
    gbk = "编程语言".encode("gbk")
    assert [(p.word, p.flag) for p in postokenizer.cut(gbk)] == [
        ("编程", "n"), ("语言", "n")
    ]
    assert [(p.word, p.flag) for p in pseg.lcut("我爱北京天安门")] == tagged_cut("我爱北京天安门")
    assert pseg.dt.tokenizer is jieba.dt
    assert pseg.lcut("我爱北京天安门")[0].word == "我"
    with pytest.raises(NotImplementedError):
        postokenizer.cut_for_search("北京")


def test_model_attributes_and_finalseg_helpers():
    assert isinstance(pseg.char_state_tab_P, dict)
    assert isinstance(pseg.start_P, dict)
    assert isinstance(pseg.trans_P, dict)
    assert isinstance(pseg.emit_P, dict)
    assert isinstance(finalseg.start_P, dict)
    assert isinstance(finalseg.trans_P, dict)
    assert isinstance(finalseg.emit_P, dict)
    start_p, trans_p, emit_p = finalseg.load_model()
    assert set(start_p) == {"B", "M", "E", "S"}
    assert set(trans_p) == {"B", "M", "E", "S"}
    assert set(emit_p) == {"B", "M", "E", "S"}
    assert list(finalseg.cut("他来到了网易杭研大厦")) == ["他来", "到", "了", "网易", "杭", "研大厦"]
    assert list(finalseg.cut(b"abc 3.14%")) == ["abc", " ", "3.14%"]


def test_local_lac_switch_and_logging_and_parallel_cleanup():
    has_onnx = (
        importlib.util.find_spec("onnxruntime") is not None
        and importlib.util.find_spec("numpy") is not None
    )
    assert jieba.enable_paddle() is None
    assert jieba.check_paddle_install["is_paddle_installed"] is has_onnx
    old_level = jieba.default_logger.level
    try:
        jieba.setLogLevel(60)
        assert jieba.default_logger.level == 60
    finally:
        jieba.setLogLevel(old_level)
    jieba.disable_parallel()
    assert jieba.cut == jieba.dt.cut
    assert jieba.cut_for_search == jieba.dt.cut_for_search


def test_cli_stdin_pos_default_delimiter_and_quiet(tmp_path):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "jieba_rapid", "-q", "-p"],
        input="我来到北京清华大学\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(tmp_path),
        env=env,
    )
    assert result.returncode == 0
    assert result.stdout == "我_r / 来到_v / 北京_ns / 清华大学_nt\n"
    assert result.stderr == ""
