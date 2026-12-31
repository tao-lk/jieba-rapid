# -*- coding: utf-8 -*-
import importlib.util

import pytest

import jieba_rapid as jieba
import jieba_rapid.analyse as analyse
from jieba_rapid.analyse.textrank import TextRank, UndirectWeightedGraph
from jieba_rapid.analyse.tfidf import IDFLoader, KeywordExtractor, TFIDF


TEXT = (
    "人工智能推动产业升级，人工智能技术应用于医疗影像。机器学习是人工智能的重要分支。"
    "自然语言处理帮助计算机理解人类语言，关键词抽取和摘要抽取是文本分析的重要任务。"
)


def pair_view(items):
    return [(item.word, item.flag) for item in items]


def weighted_pair_view(items):
    return [(item.word, item.flag, round(weight, 12)) for item, weight in items]


def test_analyse_module_exports_and_defaults():
    assert analyse.extract_tags == analyse.tfidf
    assert analyse.extract_tags == analyse.default_tfidf.extract_tags
    assert analyse.textrank == analyse.default_textrank.extract_tags
    assert analyse.set_idf_path == analyse.default_tfidf.set_idf_path
    assert analyse.default_tfidf.tokenizer is jieba.dt
    assert analyse.default_tfidf.postokenizer is jieba.posseg.dt
    assert analyse.default_textrank.tokenizer is jieba.posseg.dt
    assert analyse.default_textrank.postokenizer is jieba.posseg.dt
    assert analyse.default_textrank.extract_tags == analyse.default_textrank.textrank
    assert issubclass(TFIDF, KeywordExtractor)
    assert issubclass(TextRank, KeywordExtractor)
    with pytest.raises(NotImplementedError):
        KeywordExtractor().extract_tags("文本")


def test_tfidf_long_document_keywords_and_weights():
    expected = [
        ("人工智能", 0.9784165236713793),
        ("抽取", 0.6314307257662068),
        ("自然语言", 0.3598255775586207),
        ("文本", 0.3084431239437931),
        ("关键词", 0.3070160475244828),
        ("影像", 0.30476146961896555),
        ("摘要", 0.30026623452034484),
        ("重要", 0.2767561278317241),
    ]
    result = analyse.extract_tags(TEXT, topK=8, withWeight=True)
    assert [(w, round(v, 12)) for w, v in result] == [(w, round(v, 12)) for w, v in expected]
    assert analyse.extract_tags(TEXT, topK=8) == [w for w, _ in expected]
    assert analyse.extract_tags(TEXT, topK=3) == [w for w, _ in expected[:3]]


def test_tfidf_allow_pos_flag_weight():
    weighted = analyse.extract_tags(
        TEXT, topK=6, withWeight=True, allowPOS=("n", "vn", "v", "ns"), withFlag=True
    )
    assert weighted_pair_view(weighted) == [
        ("人工智能", "n", 1.091310737941),
        ("抽取", "v", 0.704288117201),
        ("文本", "n", 0.344032715168),
        ("关键词", "n", 0.342440976085),
        ("影像", "vn", 0.339926254575),
        ("摘要", "v", 0.334912338503),
    ]
    flagged = analyse.extract_tags(
        TEXT, topK=6, allowPOS=("n", "vn", "v", "ns"), withFlag=True
    )
    assert pair_view(flagged) == [
        ("人工智能", "n"),
        ("抽取", "v"),
        ("文本", "n"),
        ("关键词", "n"),
        ("影像", "vn"),
        ("摘要", "v"),
    ]
    assert all(isinstance(item, jieba.posseg.pair) for item in flagged)


def test_tfidf_bytes_bytearray_empty_and_topk_boundaries():
    utf8 = "我爱北京天安门，北京欢迎你。".encode("utf-8")
    gbk = "我爱北京天安门，北京欢迎你。".encode("gbk")
    text = "我爱北京天安门，北京欢迎你。"
    expected = analyse.extract_tags(text, topK=None)
    assert analyse.extract_tags("") == []
    assert analyse.extract_tags("!!!") == []
    assert analyse.extract_tags(utf8, topK=None) == expected
    assert analyse.extract_tags(bytearray(gbk), topK=None) == expected
    assert analyse.extract_tags(text, topK=0) == expected
    assert analyse.extract_tags(text, topK=None) == expected
    assert analyse.extract_tags(text, topK=1) == expected[:1]
    assert all(len(word.strip()) >= 2 for word in expected)


def test_textrank_long_document_keywords_and_weights():
    expected = [
        ("人工智能", 1.0),
        ("抽取", 0.8606161969116136),
        ("人类", 0.5888460118104606),
        ("医疗", 0.5278233289393375),
        ("帮助", 0.5269379633128373),
        ("技术", 0.5194172307317326),
        ("理解", 0.5179721415006134),
        ("语言", 0.5154958419105735),
    ]
    result = analyse.textrank(TEXT, topK=8, withWeight=True)
    assert [(w, round(v, 12)) for w, v in result] == [(w, round(v, 12)) for w, v in expected]
    assert analyse.textrank(TEXT, topK=3) == [w for w, _ in expected[:3]]
    all_tags = analyse.textrank(TEXT, topK=None)
    assert len(all_tags) >= 8
    assert all_tags[:8] == [w for w, _ in expected]


def test_textrank_allow_pos_flag_span_and_bytes():
    weighted = analyse.textrank(
        TEXT, topK=6, withWeight=True, allowPOS=("n", "vn", "v", "ns"), withFlag=True
    )
    assert weighted_pair_view(weighted) == [
        ("人工智能", "n", 1.0),
        ("抽取", "v", 0.860616196912),
        ("人类", "n", 0.58884601181),
        ("医疗", "n", 0.527823328939),
        ("帮助", "v", 0.526937963313),
        ("技术", "n", 0.519417230732),
    ]
    flagged = analyse.textrank(
        TEXT, topK=2, allowPOS=("n", "vn", "v", "ns"), withFlag=True
    )
    assert pair_view(flagged) == [("人工智能", "n"), ("抽取", "v")]
    assert analyse.textrank("") == []
    assert analyse.textrank("!!!") == []
    assert analyse.textrank(TEXT.encode("utf-8"), topK=3) == analysistextrank_expected(TEXT)
    ranker = TextRank()
    ranker.span = 3
    span_weighted = ranker.textrank(TEXT, topK=8, withWeight=True)
    expected_span = [
        ("人工智能", 1.0),
        ("抽取", 0.8315798267645237),
        ("计算机", 0.6565466520259099),
        ("理解", 0.6510294912612038),
        ("应用", 0.5538338634328921),
        ("语言", 0.5255394708780109),
        ("帮助", 0.49874774590622895),
        ("文本", 0.4967295809456914),
    ]
    assert [(w, round(v, 12)) for w, v in span_weighted] == [
        (w, round(v, 12)) for w, v in expected_span
    ]
    assert ranker.pairfilter(jieba.posseg.pair("北京", "ns"))
    assert not ranker.pairfilter(jieba.posseg.pair("的", "uj"))
    assert not ranker.pairfilter(jieba.posseg.pair("the", "eng"))


def analysistextrank_expected(text):
    return [w for w, _ in analyse.textrank(text, topK=3, withWeight=True)]


def test_tfidf_custom_stop_words_fast_path(tmp_path):
    extractor = TFIDF()
    stop_path = tmp_path / "stop.txt"
    stop_path.write_text("人工智能\n抽取\n", encoding="utf-8")
    extractor.set_stop_words(str(stop_path))
    words = extractor.extract_tags(TEXT, topK=20)
    assert "人工智能" not in words
    assert "抽取" not in words
    assert "自然语言" in words


def test_textrank_custom_stop_words_and_user_dictionary(tmp_path):
    ranker = TextRank()
    stop_path = tmp_path / "stop.txt"
    stop_path.write_text("人工智能\n", encoding="utf-8")
    ranker.set_stop_words(str(stop_path))
    assert "人工智能" not in ranker.textrank(TEXT, topK=None)
    tokenizer = jieba.Tokenizer()
    postokenizer = jieba.posseg.POSTokenizer(tokenizer)
    word = "摘要抽取算法"
    postokenizer.tokenizer.load_userdict(
        __import__("io").BytesIO((word + " 100 nz\n").encode("utf-8"))
    )
    try:
        ranker.tokenizer = postokenizer
        ranker.postokenizer = postokenizer
        assert word in ranker.textrank(word + "是重要的任务", topK=None, allowPOS=("nz", "n", "v"))
    finally:
        tokenizer.del_word(word)
        from jieba_rapid import finalseg
        finalseg.Force_Split_Words.discard(word)


def test_idf_loader_and_custom_idf_constructor(tmp_path):
    idf_path = tmp_path / "idf.txt"
    idf_path.write_text("北京 10\n天安门 5\n", encoding="utf-8")
    loader = IDFLoader(str(idf_path))
    assert loader.idf_freq == {"北京": 10.0, "天安门": 5.0}
    assert loader.median_idf == 10.0
    assert loader.get_idf() == (loader.idf_freq, 10.0)
    extractor = TFIDF(str(idf_path))
    assert extractor.idf_freq["北京"] == 10.0
    assert extractor.extract_tags("北京天安门北京", withWeight=True) == [
        ("北京", 20 / 3),
        ("天安门", 5 / 3),
    ]


def test_analysis_missing_files_and_error_contract(tmp_path):
    missing = str(tmp_path / "missing.txt")
    with pytest.raises(Exception, match="file does not exist"):
        analyse.default_tfidf.set_idf_path(missing)
    with pytest.raises(Exception, match="file does not exist"):
        analyse.default_tfidf.set_stop_words(missing)
    with pytest.raises(Exception, match="file does not exist"):
        analyse.default_textrank.set_stop_words(missing)


def test_undirected_weighted_graph_basic():
    graph = UndirectWeightedGraph()
    graph.addEdge("北京", "上海", 2.0)
    graph.addEdge("上海", "广州", 1.0)
    ranks = graph.rank()
    assert set(ranks) == {"北京", "上海", "广州"}
    assert all(isinstance(value, float) for value in ranks.values())
    assert ranks["上海"] >= ranks["北京"]
    assert ranks["北京"] > ranks["广州"]


def test_chinese_analyzer_optional_dependency():
    if importlib.util.find_spec("whoosh") is None:
        assert not hasattr(analyse, "ChineseAnalyzer")


def test_global_stop_words_affect_tfidf_and_textrank(tmp_path):
    stop_path = tmp_path / "global_stop.txt"
    stop_path.write_text("人工智能\n", encoding="utf-8")
    analyse.set_stop_words(str(stop_path))
    try:
        assert "人工智能" not in analyse.extract_tags(TEXT, topK=None)
        assert "人工智能" not in analyse.textrank(TEXT, topK=None)
        assert "人工智能" in analyse.default_tfidf.stop_words
        assert "人工智能" in analyse.default_textrank.stop_words
    finally:
        analyse.default_tfidf.stop_words.discard("人工智能")
        analyse.default_textrank.stop_words.discard("人工智能")
