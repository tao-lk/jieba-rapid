# -*- coding: utf-8 -*-
import pytest

import jiaba_rapid as jieba


def test_lcut_accurate_and_hmm():
    assert jieba.lcut("我来到北京清华大学") == ["我", "来到", "北京", "清华大学"]
    assert jieba.lcut("他来到了网易杭研大厦") == ["他", "来到", "了", "网易", "杭研", "大厦"]
    assert jieba.lcut("他来到了网易杭研大厦", HMM=False) == ["他", "来到", "了", "网易", "杭", "研", "大厦"]
    assert jieba.lcut("小明硕士毕业于中国科学院计算所，后在日本京都大学深造") == [
        "小明", "硕士", "毕业", "于", "中国科学院", "计算所", "，", "后", "在", "日本京都大学", "深造"
    ]


def test_cut_is_generator():
    gen = jieba.cut("我来到北京清华大学")
    assert iter(gen) is gen
    assert next(gen) == "我"
    assert list(gen) == ["来到", "北京", "清华大学"]


def test_cut_all():
    assert jieba.lcut("我来到北京清华大学", cut_all=True) == [
        "我", "来到", "北京", "清华", "清华大学", "华大", "大学"
    ]
    assert jieba.lcut("永和服装饰品有限公司", cut_all=True) == [
        "永和", "和服", "服装", "装饰", "装饰品", "饰品", "有限", "有限公司", "公司"
    ]
    assert jieba.lcut("!!!", cut_all=True) == ["!!!"]


def test_search_cut():
    assert jieba.lcut_for_search("我来到北京清华大学") == [
        "我", "来到", "北京", "清华", "华大", "大学", "清华大学"
    ]
    assert jieba.lcut_for_search("小明硕士毕业于中国科学院计算所，后在日本京都大学深造") == [
        "小明", "硕士", "毕业", "于", "中国", "科学", "学院", "科学院", "中国科学院",
        "计算", "计算所", "，", "后", "在", "日本", "京都", "大学", "日本京都大学", "深造"
    ]
    assert jieba.lcut_for_search("abc 123", HMM=False) == ["abc", " ", "123"]


def test_mixed_text_and_unicode_codepoints():
    sentence = "abc 123 中文混合 English-test 3.14% e-mail@test.com"
    assert jieba.lcut(sentence) == [
        "abc", " ", "123", " ", "中文", "混合", " ", "English", "-", "test", " ",
        "3.14%", " ", "e", "-", "mail", "@", "test", ".", "com"
    ]
    assert jieba.lcut(sentence, HMM=False) == [
        "abc", " ", "123", " ", "中文", "混合", " ", "English", "-", "test", " ",
        "3", ".", "14", "%", " ", "e", "-", "mail", "@", "test", ".", "com"
    ]
    assert jieba.lcut("𠮷野家 emoji😀测试") == ["𠮷", "野家", " ", "emoji", "😀", "测试"]
    assert list(jieba.tokenize("𠮷野家 emoji😀测试")) == [
        ("𠮷", 0, 1), ("野家", 1, 3), (" ", 3, 4), ("emoji", 4, 9), ("😀", 9, 10), ("测试", 10, 12)
    ]


@pytest.mark.parametrize(
    "sentence, expected",
    [
        ("", []),
        ("!!!", ["!", "!", "!"]),
        ("   ", [" ", " ", " "]),
        ("\r\n\t", ["\r\n", "\t"]),
    ],
)
def test_empty_and_punctuation(sentence, expected):
    assert jieba.lcut(sentence) == expected
    assert jieba.lcut(sentence, HMM=False) == expected


def test_bytes_input():
    assert jieba.lcut("我爱北京天安门".encode("utf-8")) == ["我", "爱", "北京", "天安门"]
    gbk = "我爱北京天安门".encode("gbk")
    assert jieba.lcut(gbk) == ["我", "爱", "北京", "天安门"]
    assert jieba.lcut(b"\xff\xfe\xfa") == []
    assert jieba.lcut(b"abc") == ["abc"]


def test_tokenize_default_and_search():
    sentence = "我来到北京清华大学"
    assert list(jieba.tokenize(sentence)) == [
        ("我", 0, 1), ("来到", 1, 3), ("北京", 3, 5), ("清华大学", 5, 9)
    ]
    assert list(jieba.tokenize(sentence, mode="search")) == [
        ("我", 0, 1), ("来到", 1, 3), ("北京", 3, 5),
        ("清华", 5, 7), ("华大", 6, 8), ("大学", 7, 9), ("清华大学", 5, 9)
    ]
    assert list(jieba.tokenize(sentence, HMM=False)) == [
        ("我", 0, 1), ("来到", 1, 3), ("北京", 3, 5), ("清华大学", 5, 9)
    ]


def test_tokenize_requires_text():
    with pytest.raises(ValueError):
        list(jieba.tokenize(b"abc"))


def test_finalseg_cut_and_force_split():
    from jiaba_rapid import finalseg
    assert list(finalseg.cut("他来到了网易杭研大厦")) == ["他来", "到", "了", "网易", "杭", "研大厦"]
    assert list(finalseg.cut("abc 3.14% xyz")) == ["abc", " ", "3.14%", " ", "xyz"]
    start_p, trans_p, emit_p = finalseg.load_model()
    assert set(start_p) == {"B", "M", "E", "S"}
    assert set(trans_p) == {"B", "M", "E", "S"}
    assert set(emit_p) == {"B", "M", "E", "S"}
    assert finalseg.viterbi("ABC", "BMES", start_p, trans_p, emit_p)[0] < 0


def test_force_split_words():
    from jiaba_rapid import finalseg
    tokenizer = jieba.Tokenizer()
    try:
        finalseg.add_force_split("杭研")
        assert tokenizer.lcut("杭研大厦") == ["杭", "研", "大厦"]
    finally:
        finalseg.Force_Split_Words.discard("杭研")
