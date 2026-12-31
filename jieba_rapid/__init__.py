# -*- coding: utf-8 -*-
from __future__ import absolute_import, unicode_literals

__version__ = '0.0.6'
__license__ = 'MIT'

import io
import logging
import os
import re
import sys
import tempfile
import threading
import time
from math import log

from . import finalseg
from . import _core
from ._compat import *
from ._mapping import FreqMapping

_get_abs_path = lambda path: os.path.normpath(os.path.join(os.getcwd(), path))

DEFAULT_DICT = None
DEFAULT_DICT_NAME = "dict.txt"

log_console = logging.StreamHandler(sys.stderr)
default_logger = logging.getLogger(__name__)
default_logger.setLevel(logging.DEBUG)
default_logger.addHandler(log_console)

DICT_WRITING = {}

PARALLEL_ENABLED = True
PARALLEL_THREADS = "auto"


def _resolve_thread_count(threads):
    if threads is None:
        return 0
    if isinstance(threads, string_types):
        if threads.strip().lower() == "auto":
            return 0
        raise ValueError("threads must be 'auto' or a positive integer")
    if isinstance(threads, bool) or not isinstance(threads, int):
        raise TypeError("threads must be 'auto' or a positive integer")
    if threads < 1:
        raise ValueError("threads must be a positive integer")
    return threads


def set_parallel(enabled=True, threads="auto"):
    """
    Configure concurrent segmentation for the default cut and search methods.

    Parameter:
        - enabled: True enables internal concurrent segmentation, False disables it.
        - threads: "auto" or a positive integer.
    """
    global PARALLEL_ENABLED, PARALLEL_THREADS
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a bool")
    if threads is None:
        threads = "auto"
    _resolve_thread_count(threads)
    PARALLEL_ENABLED = enabled
    PARALLEL_THREADS = threads


def get_parallel_config():
    return {
        "enabled": PARALLEL_ENABLED,
        "threads": PARALLEL_THREADS,
        "progress": False,
    }


def _configured_worker_count(parallel=None, threads=None):
    if parallel is None:
        enabled = PARALLEL_ENABLED
    else:
        if not isinstance(parallel, bool):
            raise TypeError("parallel must be a bool or None")
        enabled = parallel
    if not enabled:
        return 1
    value = PARALLEL_THREADS if threads is None else threads
    return _resolve_thread_count(value)

pool = None

re_userdict = re.compile('^(.+?)( [0-9]+)?( [a-z]+)?$', re.U)

re_eng = re.compile('[a-zA-Z0-9]', re.U)

re_han_default = re.compile(r"([\u4E00-\u9FD5a-zA-Z0-9+#&\._%\-]+)", re.U)

re_skip_default = re.compile(r"(\r\n|\s)", re.U)


def setLogLevel(log_level):
    default_logger.setLevel(log_level)


class Tokenizer(object):

    def __init__(self, dictionary=DEFAULT_DICT):
        self.lock = threading.RLock()
        if dictionary == DEFAULT_DICT:
            self.dictionary = dictionary
        else:
            self.dictionary = _get_abs_path(dictionary)
        self._core = _core.TokenizerCore()
        self.FREQ = FreqMapping(self._core)
        self.total = 0
        self.user_word_tag_tab = {}
        self.initialized = False
        self.tmp_dir = None
        self.cache_file = None

    def __repr__(self):
        return '<Tokenizer dictionary=%r>' % self.dictionary

    @property
    def total(self):
        return self._core.get_total()

    @total.setter
    def total(self, value):
        self._core.set_total(int(value))

    @staticmethod
    def gen_pfdict(f):
        lfreq = {}
        ltotal = 0
        f_name = resolve_filename(f)
        for lineno, line in enumerate(f, 1):
            try:
                line = line.strip().decode('utf-8')
                word, freq = line.split(' ')[:2]
                freq = int(freq)
                lfreq[word] = freq
                ltotal += freq
                for ch in xrange(len(word)):
                    wfrag = word[:ch + 1]
                    if wfrag not in lfreq:
                        lfreq[wfrag] = 0
            except ValueError:
                raise ValueError(
                    'invalid dictionary entry in %s at Line %s: %s' % (f_name, lineno, line))
        f.close()
        return lfreq, ltotal

    def initialize(self, dictionary=None):
        if dictionary:
            abs_path = _get_abs_path(dictionary)
            if self.dictionary == abs_path and self.initialized:
                return
            else:
                self.dictionary = abs_path
                self.initialized = False
        else:
            abs_path = self.dictionary

        with self.lock:
            try:
                with DICT_WRITING[abs_path]:
                    pass
            except KeyError:
                pass
            if self.initialized:
                return

            default_logger.debug("Building prefix dict from %s ..." % (abs_path or 'the default dictionary'))
            t1 = time.time()
            if abs_path == DEFAULT_DICT:
                self._core.load_default()
            else:
                self._core.load_path(abs_path)
            self.initialized = True
            default_logger.debug(
                "Loading model cost %.3f seconds." % (time.time() - t1))
            default_logger.debug("Prefix dict has been built successfully.")

    def check_initialized(self):
        if not self.initialized:
            self.initialize()

    def calc(self, sentence, DAG, route):
        N = len(sentence)
        route[N] = (0, 0)
        logtotal = log(self.total)
        for idx in xrange(N - 1, -1, -1):
            route[idx] = max((log(self.FREQ.get(sentence[idx:x + 1]) or 1) -
                              logtotal + route[x + 1][0], x) for x in DAG[idx])

    def get_DAG(self, sentence):
        self.check_initialized()
        ends = self._core.dag(sentence)
        return {i: ends[i] for i in xrange(len(ends))}

    def __cut_all(self, sentence):
        dag = self.get_DAG(sentence)
        old_j = -1
        eng_scan = 0
        eng_buf = u''
        for k, L in iteritems(dag):
            if eng_scan == 1 and not re_eng.match(sentence[k]):
                eng_scan = 0
                yield eng_buf
            if len(L) == 1 and k > old_j:
                word = sentence[k:L[0] + 1]
                if re_eng.match(word):
                    if eng_scan == 0:
                        eng_scan = 1
                        eng_buf = word
                    else:
                        eng_buf += word
                if eng_scan == 0:
                    yield word
                old_j = L[0]
            else:
                for j in L:
                    if j > k:
                        yield sentence[k:j + 1]
                        old_j = j
        if eng_scan == 1:
            yield eng_buf

    def __cut_DAG_NO_HMM(self, sentence):
        DAG = self.get_DAG(sentence)
        route = {}
        self.calc(sentence, DAG, route)
        x = 0
        N = len(sentence)
        buf = ''
        while x < N:
            y = route[x][1] + 1
            l_word = sentence[x:y]
            if re_eng.match(l_word) and len(l_word) == 1:
                buf += l_word
                x = y
            else:
                if buf:
                    yield buf
                    buf = ''
                yield l_word
                x = y
        if buf:
            yield buf
            buf = ''

    def __cut_DAG(self, sentence):
        DAG = self.get_DAG(sentence)
        route = {}
        self.calc(sentence, DAG, route)
        x = 0
        buf = ''
        N = len(sentence)
        while x < N:
            y = route[x][1] + 1
            l_word = sentence[x:y]
            if y - x == 1:
                buf += l_word
            else:
                if buf:
                    if len(buf) == 1:
                        yield buf
                        buf = ''
                    else:
                        if not self.FREQ.get(buf):
                            recognized = finalseg.cut(buf)
                            for t in recognized:
                                yield t
                        else:
                            for elem in buf:
                                yield elem
                        buf = ''
                yield l_word
            x = y

        if buf:
            if len(buf) == 1:
                yield buf
            elif not self.FREQ.get(buf):
                recognized = finalseg.cut(buf)
                for t in recognized:
                    yield t
            else:
                for elem in buf:
                    yield elem

    def cut(
        self,
        sentence,
        cut_all=False,
        HMM=True,
        use_paddle=False,
        parallel=None,
        threads=None,
    ):
        """
        The main function that segments an entire sentence that contains
        Chinese characters into separated words.

        Parameter:
            - sentence: The str(unicode) to be segmented.
            - cut_all: Model type. True for full pattern, False for accurate pattern.
            - HMM: Whether to use the Hidden Markov Model.
            - parallel: None uses the global setting, False disables concurrent work, True enables it.
            - threads: "auto" or a positive integer.
        """
        is_paddle_installed = check_paddle_install['is_paddle_installed']
        sentence = strdecode(sentence)
        if use_paddle and is_paddle_installed:
            if sentence is None or len(sentence) == 0:
                return
            import jieba_rapid.lac_small.predict as predict
            results = predict.get_sent(sentence)
            for sent in results:
                if sent is None:
                    continue
                yield sent
            return
        if re_han_default.search(sentence):
            self.check_initialized()
        worker_count = _configured_worker_count(parallel, threads)
        force = list(finalseg.Force_Split_Words) if finalseg.Force_Split_Words else None
        for word in self._core.cut(sentence, cut_all, HMM, force, worker_count, False):
            yield word

    def cut_for_search(self, sentence, HMM=True, parallel=None, threads=None):
        """
        Finer segmentation for search engines.
        """
        sentence = strdecode(sentence)
        if re_han_default.search(sentence):
            self.check_initialized()
        worker_count = _configured_worker_count(parallel, threads)
        force = list(finalseg.Force_Split_Words) if finalseg.Force_Split_Words else None
        for word in self._core.cut_for_search(sentence, HMM, force, worker_count, False):
            yield word

    def _lcut_fast(
        self,
        sentence,
        cut_all=False,
        HMM=True,
        use_paddle=False,
        parallel=None,
        threads=None,
    ):
        is_paddle_installed = check_paddle_install['is_paddle_installed']
        sentence = strdecode(sentence)
        if use_paddle and is_paddle_installed:
            if sentence is None or len(sentence) == 0:
                return []
            import jieba_rapid.lac_small.predict as predict
            results = predict.get_sent(sentence)
            return [sent for sent in results if sent is not None]
        if re_han_default.search(sentence):
            self.check_initialized()
        worker_count = _configured_worker_count(parallel, threads)
        force = list(finalseg.Force_Split_Words) if finalseg.Force_Split_Words else None
        return self._core.cut(sentence, cut_all, HMM, force, worker_count, False)

    def _lcut_for_search_fast(self, sentence, HMM=True, parallel=None, threads=None):
        sentence = strdecode(sentence)
        if re_han_default.search(sentence):
            self.check_initialized()
        worker_count = _configured_worker_count(parallel, threads)
        force = list(finalseg.Force_Split_Words) if finalseg.Force_Split_Words else None
        return self._core.cut_for_search(sentence, HMM, force, worker_count, False)

    def lcut(self, *args, **kwargs):
        if (
            type(self).cut is Tokenizer.cut
            and 'cut' not in self.__dict__
            and len(args) <= 6
            and not (
                kwargs.keys()
                - {'sentence', 'cut_all', 'HMM', 'use_paddle', 'parallel', 'threads'}
            )
        ):
            try:
                return self._lcut_fast(*args, **kwargs)
            except TypeError:
                pass
        return list(self.cut(*args, **kwargs))

    def lcut_for_search(self, *args, **kwargs):
        if (
            type(self).cut_for_search is Tokenizer.cut_for_search
            and 'cut_for_search' not in self.__dict__
            and len(args) <= 3
            and not (kwargs.keys() - {'sentence', 'HMM', 'parallel', 'threads'})
        ):
            try:
                return self._lcut_for_search_fast(*args, **kwargs)
            except TypeError:
                pass
        return list(self.cut_for_search(*args, **kwargs))

    _lcut = lcut
    _lcut_for_search = lcut_for_search

    def _lcut_no_hmm(self, sentence):
        return self.lcut(sentence, False, False)

    def _lcut_all(self, sentence):
        return self.lcut(sentence, True)

    def _lcut_for_search_no_hmm(self, sentence):
        return self.lcut_for_search(sentence, False)

    def get_dict_file(self):
        if self.dictionary == DEFAULT_DICT:
            return io.BytesIO(_core.lexicon_text().encode('utf-8'))
        else:
            return open(self.dictionary, 'rb')

    def load_userdict(self, f):
        '''
        Load personalized dict to improve detect rate.

        Parameter:
            - f : A plain text file contains words and their ocurrences.
                  Can be a file-like object, or the path of the dictionary file,
                  whose encoding must be utf-8.

        Structure of dict file:
        word1 freq1 word_type1
        word2 freq2 word_type2
        ...
        Word type may be ignored
        '''
        self.check_initialized()
        if isinstance(f, string_types):
            f_name = f
            f = open(f, 'rb')
        else:
            f_name = resolve_filename(f)
        for lineno, ln in enumerate(f, 1):
            line = ln.strip()
            if not isinstance(line, text_type):
                try:
                    line = line.decode('utf-8').lstrip('\ufeff')
                except UnicodeDecodeError:
                    raise ValueError('dictionary file %s must be utf-8' % f_name)
            if not line:
                continue
            word, freq, tag = re_userdict.match(line).groups()
            if freq is not None:
                freq = freq.strip()
            if tag is not None:
                tag = tag.strip()
            self.add_word(word, freq, tag)

    def add_word(self, word, freq=None, tag=None):
        """
        Add a word to dictionary.

        freq and tag can be omitted, freq defaults to be a calculated value
        that ensures the word can be cut out.
        """
        self.check_initialized()
        word = strdecode(word)
        freq = int(freq) if freq is not None else self.suggest_freq(word, False)
        self.FREQ[word] = freq
        self.total += freq
        if tag:
            self.user_word_tag_tab[word] = tag
        for ch in xrange(len(word)):
            wfrag = word[:ch + 1]
            if wfrag not in self.FREQ:
                self.FREQ[wfrag] = 0
        if freq == 0:
            finalseg.add_force_split(word)

    def del_word(self, word):
        """
        Convenient function for deleting a word.
        """
        self.add_word(word, 0)

    def suggest_freq(self, segment, tune=False):
        """
        Suggest word frequency to force the characters in a word to be
        joined or splitted.

        Parameter:
            - segment : The segments that the word is expected to be cut into,
                        If the word should be treated as a whole, use a str.
            - tune : If True, tune the word frequency.

        Note that HMM may affect the final result. If the result doesn't change,
        set HMM=False.
        """
        self.check_initialized()
        ftotal = float(self.total)
        freq = 1
        if isinstance(segment, string_types):
            word = segment
            for seg in self.cut(word, HMM=False):
                freq *= self.FREQ.get(seg, 1) / ftotal
            freq = max(int(freq * self.total) + 1, self.FREQ.get(word, 1))
        else:
            segment = tuple(map(strdecode, segment))
            word = ''.join(segment)
            for seg in segment:
                freq *= self.FREQ.get(seg, 1) / ftotal
            freq = min(int(freq * self.total), self.FREQ.get(word, 0))
        if tune:
            self.add_word(word, freq)
        return freq

    def tokenize(self, unicode_sentence, mode="default", HMM=True):
        """
        Tokenize a sentence and yields tuples of (word, start, end)

        Parameter:
            - sentence: the str(unicode) to be segmented.
            - mode: "default" or "search", "search" is for finer segmentation.
            - HMM: whether to use the Hidden Markov Model.
        """
        if not isinstance(unicode_sentence, text_type):
            raise ValueError("jieba: the input parameter should be unicode.")
        if re_han_default.search(unicode_sentence):
            self.check_initialized()
        force = list(finalseg.Force_Split_Words) if finalseg.Force_Split_Words else None
        for item in self._core.tokenize(unicode_sentence, mode, HMM, force):
            yield item

    def set_dictionary(self, dictionary_path):
        with self.lock:
            abs_path = _get_abs_path(dictionary_path)
            if not os.path.isfile(abs_path):
                raise Exception("jieba: file does not exist: " + abs_path)
            self.dictionary = abs_path
            self.initialized = False


# default Tokenizer instance

dt = Tokenizer()

# global functions

get_FREQ = lambda k, d=None: dt.FREQ.get(k, d)
add_word = dt.add_word
calc = dt.calc
cut = dt.cut
lcut = dt.lcut
cut_for_search = dt.cut_for_search
lcut_for_search = dt.lcut_for_search
del_word = dt.del_word
get_DAG = dt.get_DAG
get_dict_file = dt.get_dict_file
initialize = dt.initialize
load_userdict = dt.load_userdict
set_dictionary = dt.set_dictionary
suggest_freq = dt.suggest_freq
tokenize = dt.tokenize
user_word_tag_tab = dt.user_word_tag_tab


def _lcut_all(s):
    return dt._lcut_all(s)


def _lcut(s):
    return dt._lcut(s)


def _lcut_no_hmm(s):
    return dt._lcut_no_hmm(s)


def _lcut_for_search(s):
    return dt._lcut_for_search(s)


def _lcut_for_search_no_hmm(s):
    return dt._lcut_for_search_no_hmm(s)


def _pcut(sentence, cut_all=False, HMM=True):
    parts = strdecode(sentence).splitlines(True)
    if cut_all:
        result = pool.map(_lcut_all, parts)
    elif HMM:
        result = pool.map(_lcut, parts)
    else:
        result = pool.map(_lcut_no_hmm, parts)
    for r in result:
        for w in r:
            yield w


def _pcut_for_search(sentence, HMM=True):
    parts = strdecode(sentence).splitlines(True)
    if HMM:
        result = pool.map(_lcut_for_search, parts)
    else:
        result = pool.map(_lcut_for_search_no_hmm, parts)
    for r in result:
        for w in r:
            yield w


def enable_parallel(processnum=None):
    """
    Change the module's `cut` and `cut_for_search` functions to the
    parallel version.

    Note that this only works using dt, custom Tokenizer
    instances are not supported.
    """
    global pool, dt, cut, cut_for_search
    from multiprocessing import cpu_count
    if os.name == 'nt':
        raise NotImplementedError(
            "jieba: parallel mode only supports posix system")
    else:
        from multiprocessing import Pool
    dt.check_initialized()
    if processnum is None:
        processnum = cpu_count()
    pool = Pool(processnum)
    cut = _pcut
    cut_for_search = _pcut_for_search


def disable_parallel():
    global pool, dt, cut, cut_for_search
    if pool:
        pool.close()
        pool = None
    cut = dt.cut
    cut_for_search = dt.cut_for_search


def cut_parallel(
    sentences,
    model=None,
    threads="auto",
    cut_all=False,
    HMM=True,
    use_paddle=False,
    progress=True,
):
    """
    Segment an iterable of sentences concurrently.

    Parameter:
        - sentences: an iterable of str or bytes, or one str or bytes sentence.
        - model: a Tokenizer instance, a dictionary path, or None for the default tokenizer.
        - threads: "auto" or a positive integer.
        - progress: show the native Rust progress bar on stderr.
    """
    worker_count = _resolve_thread_count(threads)

    if model is None:
        tokenizer = dt
    elif isinstance(model, Tokenizer):
        tokenizer = model
    elif isinstance(model, (string_types, bytes, os.PathLike)):
        tokenizer = Tokenizer(os.fspath(model))
    elif hasattr(model, "lcut"):
        tokenizer = model
    else:
        raise TypeError(
            "model must be a Tokenizer instance, a dictionary path, or an object with lcut"
        )

    if isinstance(sentences, (text_type, bytes)):
        raw_items = [sentences]
    else:
        raw_items = sentences
    items = [strdecode(sentence) for sentence in raw_items]
    if not items:
        return []

    paddle_enabled = use_paddle and check_paddle_install['is_paddle_installed']
    if (
        isinstance(tokenizer, Tokenizer)
        and type(tokenizer).cut is Tokenizer.cut
        and type(tokenizer).lcut is Tokenizer.lcut
        and 'cut' not in tokenizer.__dict__
        and 'lcut' not in tokenizer.__dict__
        and not paddle_enabled
    ):
        if any(re_han_default.search(sentence) for sentence in items):
            tokenizer.check_initialized()
        force = list(finalseg.Force_Split_Words) if finalseg.Force_Split_Words else None
        return tokenizer._core.cut_batch(
            items,
            cut_all,
            HMM,
            force,
            worker_count,
            bool(progress),
        )

    if worker_count == 0:
        worker_count = os.cpu_count() or 1
    from concurrent.futures import ThreadPoolExecutor

    def _cut_one(sentence):
        return tokenizer.lcut(
            sentence,
            cut_all=cut_all,
            HMM=HMM,
            use_paddle=use_paddle,
        )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(_cut_one, items))


lcut_parallel = cut_parallel

