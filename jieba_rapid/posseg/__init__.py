# -*- coding: utf-8 -*-
from __future__ import absolute_import, unicode_literals

import re

import jieba_rapid as jieba
from .. import _core
from .. import _models
from .viterbi import viterbi
from .._compat import *

PROB_START_P = "prob_start.p"
PROB_TRANS_P = "prob_trans.p"
PROB_EMIT_P = "prob_emit.p"
CHAR_STATE_TAB_P = "char_state_tab.p"

re_han_detail = re.compile(r"([\u4E00-\u9FD5]+)")
re_skip_detail = re.compile(r"([\.0-9]+|[a-zA-Z0-9]+)")
re_han_internal = re.compile(r"([\u4E00-\u9FD5a-zA-Z0-9+#&\._]+)")
re_skip_internal = re.compile(r"(\r\n|\s)")

re_eng = re.compile(r"[a-zA-Z0-9]+")
re_num = re.compile(r"[\.0-9]+")

re_eng1 = re.compile('^[a-zA-Z0-9]$', re.U)


def load_model():
    return _models.load_posseg_model()


def __getattr__(name):
    if name in ('char_state_tab_P', 'start_P', 'trans_P', 'emit_P'):
        state, start_p, trans_p, emit_p = load_model()
        g = globals()
        g['char_state_tab_P'] = state
        g['start_P'] = start_p
        g['trans_P'] = trans_p
        g['emit_P'] = emit_p
        return g[name]
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


class pair(object):

    def __init__(self, word, flag):
        self.word = word
        self.flag = flag

    def __unicode__(self):
        return '%s/%s' % (self.word, self.flag)

    def __repr__(self):
        return 'pair(%r, %r)' % (self.word, self.flag)

    def __str__(self):
        if PY2:
            return self.__unicode__().encode(default_encoding)
        else:
            return self.__unicode__()

    def __iter__(self):
        return iter((self.word, self.flag))

    def __lt__(self, other):
        return self.word < other.word

    def __eq__(self, other):
        return isinstance(other, pair) and self.word == other.word and self.flag == other.flag

    def __hash__(self):
        return hash(self.word)

    def encode(self, arg):
        return self.__unicode__().encode(arg)


class _TagMapping(dict):
    def __init__(self, core, items=()):
        dict.__init__(self)
        self._core = core
        for k, v in items:
            dict.__setitem__(self, k, v)

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        self._core.add_tags([(key, value)])

    def __delitem__(self, key):
        dict.__delitem__(self, key)
        self._core.del_tag(key)

    def update(self, *args, **kwargs):
        changes = dict(*args, **kwargs)
        dict.update(self, changes)
        if changes:
            self._core.add_tags(list(changes.items()))

    def __ior__(self, other):
        self.update(other)
        return self

    def pop(self, key, *default):
        if key in self:
            value = dict.pop(self, key)
            self._core.del_tag(key)
            return value
        if default:
            return default[0]
        raise KeyError(key)

    def popitem(self):
        key, value = dict.popitem(self)
        self._core.del_tag(key)
        return key, value

    def clear(self):
        dict.clear(self)
        self._core.clear_tags()

    def setdefault(self, key, default=None):
        if key in self:
            return dict.__getitem__(self, key)
        self[key] = default
        return default


class POSTokenizer(object):

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer or jieba.Tokenizer()
        self._core = _core.PosCore(self.tokenizer._core)
        self._tags_cache = None
        if self.tokenizer.dictionary == jieba.DEFAULT_DICT:
            self._core.load_default_tags()
        else:
            self.load_word_tag(self.tokenizer.get_dict_file())

    def __repr__(self):
        return '<POSTokenizer tokenizer=%r>' % self.tokenizer

    def __getattr__(self, name):
        if name in ('cut_for_search', 'lcut_for_search', 'tokenize'):
            raise NotImplementedError
        return getattr(self.tokenizer, name)

    @property
    def word_tag_tab(self):
        if self._tags_cache is None:
            self._tags_cache = _TagMapping(self._core, self._core.tag_items())
        return self._tags_cache

    @word_tag_tab.setter
    def word_tag_tab(self, value):
        items = list(value.items())
        self._core.set_tags(items)
        self._tags_cache = _TagMapping(self._core, items)

    def initialize(self, dictionary=None):
        self.tokenizer.initialize(dictionary)
        if self.tokenizer.dictionary == jieba.DEFAULT_DICT:
            self._core.load_default_tags()
            self._tags_cache = None
        else:
            self.load_word_tag(self.tokenizer.get_dict_file())

    def load_word_tag(self, f):
        tags = {}
        f_name = resolve_filename(f)
        for lineno, line in enumerate(f, 1):
            try:
                line = line.strip().decode("utf-8")
                if not line:
                    continue
                word, _, tag = line.split(" ")
                tags[word] = tag
            except Exception:
                raise ValueError(
                    'invalid POS dictionary entry in %s at Line %s: %s' % (f_name, lineno, line))
        f.close()
        self._tags_cache = None
        self._core.set_tags(list(tags.items()))

    def makesure_userdict_loaded(self):
        if self.tokenizer.user_word_tag_tab:
            updates = list(self.tokenizer.user_word_tag_tab.items())
            self._core.add_tags(updates)
            if self._tags_cache is not None:
                self._tags_cache.update(updates)
            self.tokenizer.user_word_tag_tab = {}

    def _iter_internal(self, sentence, HMM=True):
        self.makesure_userdict_loaded()
        sentence = strdecode(sentence)
        if re_han_internal.search(sentence):
            self.tokenizer.check_initialized()
        raw = self._core.cut(sentence, HMM)
        for word, flag in raw:
            yield pair(word, flag)

    def _lcut_internal(self, sentence):
        return list(self._iter_internal(sentence))

    def _lcut_internal_no_hmm(self, sentence):
        return list(self._iter_internal(sentence, False))

    def cut(self, sentence, HMM=True):
        for w in self._iter_internal(sentence, HMM=HMM):
            yield w

    def lcut(self, *args, **kwargs):
        return list(self.cut(*args, **kwargs))


# default Tokenizer instance

dt = POSTokenizer(jieba.dt)

# global functions

initialize = dt.initialize


def _lcut_internal(s):
    return dt._lcut_internal(s)


def _lcut_internal_no_hmm(s):
    return dt._lcut_internal_no_hmm(s)


def cut(sentence, HMM=True, use_paddle=False):
    """
    Global `cut` function that supports parallel processing.

    Note that this only works using dt, custom POSTokenizer
    instances are not supported.
    """
    is_paddle_installed = check_paddle_install['is_paddle_installed']
    if use_paddle and is_paddle_installed:
        if sentence is None or sentence == "" or sentence == u"":
            return
        import jieba_rapid.lac_small.predict as predict
        sents, tags = predict.get_result(strdecode(sentence))
        for i, sent in enumerate(sents):
            if sent is None or tags[i] is None:
                continue
            yield pair(sent, tags[i])
        return
    global dt
    if jieba.pool is None:
        for w in dt.cut(sentence, HMM=HMM):
            yield w
    else:
        parts = strdecode(sentence).splitlines(True)
        if HMM:
            result = jieba.pool.map(_lcut_internal, parts)
        else:
            result = jieba.pool.map(_lcut_internal_no_hmm, parts)
        for r in result:
            for w in r:
                yield w


def lcut(sentence, HMM=True, use_paddle=False):
    if use_paddle:
        return list(cut(sentence, use_paddle=True))
    return list(cut(sentence, HMM))
