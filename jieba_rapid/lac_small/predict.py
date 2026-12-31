# -*- coding: utf-8 -*-
"""ONNX词法分析的兼容预测入口。"""

import threading

from .lac import LAC

_lock = threading.Lock()
_instance = None


def _get_lac():
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = LAC()
    return _instance


def get_sent(text):
    """返回分词结果列表。"""
    if text is None or text == "":
        return []
    return [word for word, _tag in _get_lac().run(text)]


def get_result(text):
    """返回分词列表与词性列表。"""
    if text is None or text == "":
        return [], []
    result = _get_lac().run(text)
    sents = [word for word, _tag in result]
    tags = [tag for _word, tag in result]
    return sents, tags
