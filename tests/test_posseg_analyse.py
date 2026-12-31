# -*- coding: utf-8 -*-
import pytest

import jiaba_rapid as jieba
import jiaba_rapid.analyse as analyse
import jiaba_rapid.posseg as pseg


def tagged(sentence, HMM=True):
    return [(item.word, item.flag) for item in pseg.cut(sentence, HMM=HMM)]


def test_posseg_cut_and_lcut():
    sentence = "我来到北京清华大学"
    assert tagged(sentence) == [("我", "r"), ("来到", "v"), ("北京", "ns"), ("清华大学", "nt")]
    assert [(p.word, p.flag) for p in pseg.lcut(sentence)] == tagged(sentence)
    assert tagged("他来到了网易杭研大厦", HMM=False) == [
        ("他", "r"), ("来到", "v"), ("了", "ul"), ("网易", "n"), ("杭", "nr"), ("研", "vn"), ("大厦", "n")
    ]
    assert tagged("小明硕士毕业于中国科学院计算所，后在日本京都大学深造") == [
        ("小明", "nr"), ("硕士", "n"), ("毕业", "n"), ("于", "p"), ("中国科学院", "nt"),
        ("计算所", "n"), ("，", "x"), ("后在", "t"), ("日本京都大学", "nt"), ("深造", "v")
    ]


def test_posseg_mixed_and_whitespace():
    assert tagged("这是我爱Python和C++ 24口")[:4] == [
        ("这", "r"), ("是", "v"), ("我", "r"), ("爱", "v")
    ]
    assert tagged("abc 123") == [("abc", "eng"), (" ", "x"), ("123", "m")]
    assert tagged("!!!") == [("!", "x"), ("!", "x"), ("!", "x")]
    assert tagged("") == []


def test_pair_object():
    item = pseg.pair("北京", "ns")
    assert item.word == "北京"
    assert item.flag == "ns"
    assert str(item) == "北京/ns"
    assert repr(item) == "pair('北京', 'ns')"
    assert tuple(item) == ("北京", "ns")
    assert item == pseg.pair("北京", "ns")
    assert item != pseg.pair("北京", "n")
    assert item != "北京/ns"
    assert hash(item) == hash("北京")
    assert item.encode("utf-8") == "北京/ns".encode("utf-8")
    assert pseg.pair("上海", "ns") < pseg.pair("北京", "ns")


def test_postokenizer_delegates_tokenizer_and_restricts_methods():
    tokenizer = jieba.Tokenizer()
    postokenizer = pseg.POSTokenizer(tokenizer)
    assert repr(postokenizer) == "<POSTokenizer tokenizer=%r>" % tokenizer
    assert postokenizer.tokenizer is tokenizer
    assert postokenizer.total == 0
    postokenizer.check_initialized()
    assert postokenizer.total > 0
    for name in ("cut_for_search", "lcut_for_search", "tokenize"):
        with pytest.raises(NotImplementedError):
            getattr(postokenizer, name)
    with pytest.raises(AttributeError):
        postokenizer.no_such_attribute


def test_word_tag_tab_mutation_syncs_core():
    tokenizer = jieba.Tokenizer()
    postokenizer = pseg.POSTokenizer(tokenizer)
    assert postokenizer.lcut("北京")[0].flag == "ns"
    postokenizer.word_tag_tab["北京"] = "CITY"
    assert postokenizer.lcut("北京")[0].flag == "CITY"
    postokenizer.word_tag_tab.update({"北京": "CAPITAL"})
    assert postokenizer.lcut("北京")[0].flag == "CAPITAL"
    assert postokenizer.word_tag_tab.setdefault("北京", "X") == "CAPITAL"
    assert postokenizer.word_tag_tab.pop("北京") == "CAPITAL"
    assert postokenizer.word_tag_tab.get("北京") is None
    postokenizer.word_tag_tab["北京"] = "ns"
    assert postokenizer.lcut("北京")[0].flag == "ns"


def test_postokenizer_user_dictionary_tags():
    tokenizer = jieba.Tokenizer()
    postokenizer = pseg.POSTokenizer(tokenizer)
    word = "测试标签词"
    tokenizer.add_word(word, 100, "nz")
    try:
        assert tagged_with(postokenizer, word) == [(word, "nz")]
    finally:
        tokenizer.del_word(word)
        from jiaba_rapid import finalseg
        finalseg.Force_Split_Words.discard(word)


def tagged_with(postokenizer, sentence):
    return [(p.word, p.flag) for p in postokenizer.cut(sentence)]


def test_analyse_exports():
    assert analyse.extract_tags == analyse.default_tfidf.extract_tags
    assert analyse.set_idf_path == analyse.default_tfidf.set_idf_path
    assert analyse.textrank == analyse.default_textrank.extract_tags
    assert callable(analyse.set_stop_words)
    assert analyse.default_tfidf.tokenizer is jieba.dt
    assert analyse.default_tfidf.postokenizer is pseg.dt


def test_tfidf_extract_tags():
    text = "我爱北京天安门，北京欢迎你。中国科学院计算所和清华大学位于北京。"
    assert analyse.extract_tags(text, topK=10) == [
        "北京", "计算所", "天安门", "清华大学", "中国科学院", "欢迎", "位于"
    ]
    weighted = analyse.extract_tags(text, topK=10, withWeight=True)
    expected = [
        ("北京", 1.5558007695733331),
        ("计算所", 1.3003836749555555),
        ("天安门", 0.9994892081711111),
        ("清华大学", 0.8978438579577779),
        ("中国科学院", 0.8542301729133333),
        ("欢迎", 0.7671106848666667),
        ("位于", 0.5517878646211112),
    ]
    assert [(w, round(v, 12)) for w, v in weighted] == [(w, round(v, 12)) for w, v in expected]
    assert analyse.extract_tags(text, topK=2) == ["北京", "计算所"]
    assert len(analyse.extract_tags(text, topK=None)) == 7


def test_tfidf_allow_pos_and_flag():
    text = "我爱北京天安门，北京欢迎你。中国科学院计算所和清华大学位于北京。"
    weighted = analyse.extract_tags(text, topK=10, withWeight=True, allowPOS=("ns", "n", "nt"))
    expected = [
        ("北京", 2.0003152751657143),
        ("计算所", 1.6719218678),
        ("天安门", 1.2850575533628572),
        ("清华大学", 1.154370674517143),
        ("中国科学院", 1.098295936602857),
    ]
    assert [(w, round(v, 10)) for w, v in weighted] == [(w, round(v, 10)) for w, v in expected]
    flagged = analyse.extract_tags(text, topK=10, allowPOS=("ns", "n", "nt"), withFlag=True)
    assert [(p.word, p.flag) for p in flagged] == [
        ("北京", "ns"), ("计算所", "n"), ("天安门", "ns"), ("清华大学", "nt"), ("中国科学院", "nt")
    ]
    flagged_weighted = analyse.extract_tags(
        text, topK=2, withWeight=True, allowPOS=("ns", "n"), withFlag=True
    )
    assert flagged_weighted[0][0].word == "北京"
    assert flagged_weighted[0][0].flag == "ns"
    assert flagged_weighted[0][1] > 0


def test_textrank_extract_tags():
    text = "我爱北京天安门，北京欢迎你。中国科学院计算所和清华大学位于北京。"
    result = analyse.textrank(text, topK=5, withWeight=True)
    expected = [
        ("北京", 1.0),
        ("欢迎", 0.5203864673779873),
        ("计算所", 0.41883428370662085),
        ("天安门", 0.39028435295611486),
        ("位于", 0.2889719623596911),
    ]
    assert [(w, round(v, 12)) for w, v in result] == [(w, round(v, 12)) for w, v in expected]
    assert analyse.textrank(text, topK=2) == ["北京", "欢迎"]
    configured = analyse.textrank(text, topK=5, withWeight=True, allowPOS=("ns", "n"))
    assert [(w, round(v, 12)) for w, v in configured] == [
        ("北京", 1.0),
        ("天安门", 0.413425447934),
        ("计算所", 0.23891265337),
    ]


def test_custom_idf_and_stop_words(tmp_path):
    idf_path = tmp_path / "idf.txt"
    idf_path.write_text("北京 10\n天安门 5\n", encoding="utf-8")
    stop_path = tmp_path / "stop.txt"
    stop_path.write_text("北京\n", encoding="utf-8")
    extractor = analyse.TFIDF()
    extractor.set_idf_path(str(idf_path))
    assert extractor.idf_freq["北京"] == 10.0
    assert extractor.idf_freq["天安门"] == 5.0
    assert extractor.median_idf == 10.0
    extractor.set_stop_words(str(stop_path))
    tags = extractor.extract_tags("北京天安门北京", withWeight=True)
    assert tags == [("天安门", 5.0)]
    with pytest.raises(Exception, match="file does not exist"):
        extractor.set_idf_path(str(tmp_path / "missing.txt"))
    with pytest.raises(Exception, match="file does not exist"):
        extractor.set_stop_words(str(tmp_path / "missing.txt"))


def test_global_set_stop_words(tmp_path):
    stop_path = tmp_path / "global_stop.txt"
    stop_path.write_text("特殊停用词\n", encoding="utf-8")
    analyse.set_stop_words(str(stop_path))
    try:
        assert "特殊停用词" in analyse.default_tfidf.stop_words
        assert "特殊停用词" in analyse.default_textrank.stop_words
    finally:
        analyse.default_tfidf.stop_words.discard("特殊停用词")
        analyse.default_textrank.stop_words.discard("特殊停用词")
