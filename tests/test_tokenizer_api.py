# -*- coding: utf-8 -*-
import io
import os

import pytest

import jiaba_rapid as jieba


@pytest.fixture
def mini_dict(tmp_path):
    path = tmp_path / "mini_dict.txt"
    path.write_bytes("编程 100 n\n语言 50 n\n中文 80 n\n".encode("utf-8"))
    return str(path)


def test_default_tokenizer_state():
    tokenizer = jieba.Tokenizer()
    assert tokenizer.initialized is False
    assert tokenizer.dictionary is None
    assert repr(tokenizer) == "<Tokenizer dictionary=None>"
    assert tokenizer.lcut("!!!") == ["!", "!", "!"]
    assert tokenizer.initialized is False
    assert tokenizer.lcut("我来到北京清华大学") == ["我", "来到", "北京", "清华大学"]
    assert tokenizer.initialized is True
    assert tokenizer.total > 0


def test_custom_dictionary(mini_dict):
    tokenizer = jieba.Tokenizer(mini_dict)
    assert tokenizer.initialized is False
    assert tokenizer.lcut("编程语言", HMM=False) == ["编程", "语言"]
    assert tokenizer.lcut("编程语言") == ["编程", "语言"]
    assert tokenizer.initialized is True
    assert tokenizer.total == 230
    assert tokenizer.FREQ["编程"] == 100
    assert tokenizer.FREQ.get("编") == 0
    assert tokenizer.get_DAG("编程语言") == {0: [1], 1: [1], 2: [3], 3: [3]}
    assert tokenizer.suggest_freq("编程语言", False) == 22
    assert tokenizer.suggest_freq(("编程", "语言"), False) == 0
    assert list(tokenizer.tokenize("编程语言")) == [("编程", 0, 2), ("语言", 2, 4)]
    assert list(tokenizer.get_dict_file()) == [
        b"\xe7\xbc\x96\xe7\xa8\x8b 100 n\n",
        b"\xe8\xaf\xad\xe8\xa8\x80 50 n\n",
        b"\xe4\xb8\xad\xe6\x96\x87 80 n\n",
    ]


def test_default_dict_file_and_missing_path(tmp_path):
    tokenizer = jieba.Tokenizer()
    stream = tokenizer.get_dict_file()
    assert hasattr(stream, "readline")
    assert stream.readline() == b"AT&T 3 nz\n"
    stream.close()

    with pytest.raises(Exception, match="file does not exist"):
        tokenizer.set_dictionary(str(tmp_path / "missing.txt"))

    fresh = jieba.Tokenizer(str(tmp_path / "missing.txt"))
    with pytest.raises(FileNotFoundError):
        fresh.check_initialized()


def test_add_word_del_word_and_prefix_freq():
    tokenizer = jieba.Tokenizer()
    tokenizer.check_initialized()
    word = "云原生产业链"
    before = tokenizer.total
    assert tokenizer.lcut(word, HMM=False) != [word]
    tokenizer.add_word(word, freq=100, tag="nz")
    try:
        assert tokenizer.FREQ[word] == 100
        assert tokenizer.FREQ.get(word[:2]) == 0
        assert tokenizer.total == before + 100
        assert tokenizer.lcut(word, HMM=False) == [word]
        assert tokenizer.user_word_tag_tab.get(word) == "nz"
    finally:
        tokenizer.del_word(word)
        from jiaba_rapid import finalseg
        finalseg.Force_Split_Words.discard(word)
    assert tokenizer.FREQ[word] == 0
    assert tokenizer.lcut(word, HMM=False) != [word]


def test_add_word_auto_frequency():
    tokenizer = jieba.Tokenizer()
    tokenizer.check_initialized()
    word = "量子计算平台"
    tokenizer.add_word(word)
    try:
        assert tokenizer.FREQ[word] >= 1
        assert tokenizer.lcut(word, HMM=False) == [word]
    finally:
        tokenizer.del_word(word)
        from jiaba_rapid import finalseg
        finalseg.Force_Split_Words.discard(word)


def test_suggest_freq_tune():
    tokenizer = jieba.Tokenizer()
    tokenizer.check_initialized()
    word = "测试分词组合"
    tokenizer.add_word(word, freq=10)
    try:
        merged = tokenizer.suggest_freq(word, tune=False)
        split = tokenizer.suggest_freq(("测试", "分词", "组合"), tune=False)
        assert merged >= 1
        assert split >= 0
        tokenizer.suggest_freq(word, tune=True)
        assert tokenizer.FREQ[word] == merged
    finally:
        tokenizer.del_word(word)
        from jiaba_rapid import finalseg
        finalseg.Force_Split_Words.discard(word)


def test_load_userdict_from_bytesio():
    tokenizer = jieba.Tokenizer()
    data = "云计算平台 100 n\n量子计算 50 nz\n自然语言处理\n".encode("utf-8")
    tokenizer.load_userdict(io.BytesIO(data))
    try:
        assert tokenizer.FREQ["云计算平台"] == 100
        assert tokenizer.FREQ["量子计算"] == 50
        assert tokenizer.FREQ["自然语言处理"] >= 1
        assert tokenizer.lcut("云计算平台", HMM=False) == ["云计算平台"]
        assert tokenizer.lcut("量子计算", HMM=False) == ["量子计算"]
        assert tokenizer.user_word_tag_tab["云计算平台"] == "n"
        assert tokenizer.user_word_tag_tab["量子计算"] == "nz"
    finally:
        from jiaba_rapid import finalseg
        for w in ("云计算平台", "量子计算", "自然语言处理"):
            tokenizer.del_word(w)
            finalseg.Force_Split_Words.discard(w)


def test_load_userdict_from_path(tmp_path):
    path = tmp_path / "user.txt"
    path.write_text("\ufeff分词测试词 30 n\n", encoding="utf-8")
    tokenizer = jieba.Tokenizer()
    tokenizer.load_userdict(str(path))
    try:
        assert tokenizer.FREQ["分词测试词"] == 30
        assert tokenizer.user_word_tag_tab["分词测试词"] == "n"
    finally:
        tokenizer.del_word("分词测试词")
        from jiaba_rapid import finalseg
        finalseg.Force_Split_Words.discard("分词测试词")


def test_freq_mapping_operations():
    tokenizer = jieba.Tokenizer()
    tokenizer.check_initialized()
    key = "临时词条"
    assert key not in tokenizer.FREQ
    tokenizer.FREQ[key] = 7
    assert tokenizer.FREQ[key] == 7
    assert tokenizer.FREQ.get(key) == 7
    assert key in tokenizer.FREQ
    del tokenizer.FREQ[key]
    assert key not in tokenizer.FREQ
    assert tokenizer.FREQ.get(key, -1) == -1
    with pytest.raises(KeyError):
        tokenizer.FREQ[key]
    with pytest.raises(KeyError):
        del tokenizer.FREQ[key]
    assert tokenizer.FREQ.get(123, "x") == "x"
    assert 123 not in tokenizer.FREQ
    assert tokenizer.FREQ.copy()["清华大学"] > 0


def test_initialize_and_set_dictionary(mini_dict):
    tokenizer = jieba.Tokenizer()
    tokenizer.initialize(mini_dict)
    assert tokenizer.initialized is True
    assert tokenizer.lcut("编程语言", HMM=False) == ["编程", "语言"]
    tokenizer.initialize(mini_dict)
    assert tokenizer.initialized is True
    tokenizer.set_dictionary(str(os.path.join(os.path.dirname(mini_dict), "mini_dict.txt")))
    assert tokenizer.initialized is False


def test_repr_and_module_aliases():
    assert jieba.__version__ == "0.0.3"
    assert jieba.__license__ == "MIT"
    assert callable(jieba.cut)
    assert callable(jieba.lcut)
    assert callable(jieba.add_word)
    assert callable(jieba.del_word)
    assert callable(jieba.suggest_freq)
    assert callable(jieba.load_userdict)
    assert callable(jieba.tokenize)
    assert callable(jieba.enable_parallel)
    assert callable(jieba.disable_parallel)
    assert callable(jieba.enable_paddle)


def test_enable_parallel_windows():
    if os.name == "nt":
        with pytest.raises(NotImplementedError):
            jieba.enable_parallel(2)
    else:
        jieba.enable_parallel(1)
        try:
            assert jieba.lcut("我来到北京清华大学") == ["我", "来到", "北京", "清华大学"]
        finally:
            jieba.disable_parallel()


def test_concurrent_lcut_matches_sequential():
    from concurrent.futures import ThreadPoolExecutor

    text = "我来到北京清华大学，他来到了网易杭研大厦。" * 80
    expected = jieba.lcut(text)
    search_expected = jieba.lcut_for_search(text)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: jieba.lcut(text), range(8)))
        search_results = list(pool.map(lambda _: jieba.lcut_for_search(text), range(8)))
    assert all(item == expected for item in results)
    assert all(item == search_expected for item in search_results)
