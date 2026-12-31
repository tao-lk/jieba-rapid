# -*- coding: utf-8 -*-
"""本地ONNX词法分析的预测入口。"""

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
    sents, _tags = _get_lac()._predict_lists(text)
    return sents


def get_result(text):
    """返回分词列表与词性列表。"""
    if text is None or text == "":
        return [[], []]
    sents, tags = _get_lac()._predict_lists(text)
    return [sents, tags]
