# -*- coding: utf-8 -*-
import logging
import os
import sys

log_console = logging.StreamHandler(sys.stderr)
default_logger = logging.getLogger(__name__)
default_logger.setLevel(logging.DEBUG)


def setLogLevel(log_level):
    default_logger.setLevel(log_level)


check_paddle_install = {'is_paddle_installed': False}


def get_module_res(*res):
    return open(os.path.normpath(os.path.join(os.path.dirname(__file__), *res)), 'rb')


def enable_paddle():
    """启用内置ONNX词法分析模式。

    为保持接口兼容，函数名与状态表沿用原有命名，但不依赖PaddlePaddle。
    """
    try:
        import onnxruntime  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        default_logger.debug(
            "ONNX Runtime is unavailable, now back to the built-in segmentation engine."
        )
        return
    try:
        import jieba_rapid.lac_small.predict as predict  # noqa: F401
    except Exception:
        default_logger.debug(
            "Local lexical model is unavailable, now back to the built-in segmentation engine."
        )
        return
    default_logger.debug("Local lexical analyzer enabled successfully......")
    check_paddle_install['is_paddle_installed'] = True


PY2 = sys.version_info[0] == 2

default_encoding = sys.getfilesystemencoding()

if PY2:
    text_type = unicode  # noqa: F821
    string_types = (str, unicode)  # noqa: F821
    xrange = xrange  # noqa: F821

    iterkeys = lambda d: d.iterkeys()
    itervalues = lambda d: d.itervalues()
    iteritems = lambda d: d.iteritems()

else:
    text_type = str
    string_types = (str,)
    xrange = range

    iterkeys = lambda d: iter(d.keys())
    itervalues = lambda d: iter(d.values())
    iteritems = lambda d: iter(d.items())


def strdecode(sentence):
    if not isinstance(sentence, text_type):
        try:
            sentence = sentence.decode('utf-8')
        except UnicodeDecodeError:
            sentence = sentence.decode('gbk', 'ignore')
    return sentence


def resolve_filename(f):
    try:
        return f.name
    except AttributeError:
        return repr(f)
