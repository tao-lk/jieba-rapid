"""ONNX词法分析推理与标签序列解码。"""

import io
from pathlib import Path

import numpy as np
import onnxruntime as ort

_DATA_DIR = Path(__file__).parent

TAG_NAMES = {
    'PER': '人名', 'LOC': '地名', 'ORG': '机构名', 'TIME': '时间',
    'n': '名词', 'nr': '人名', 'ns': '地名', 'nt': '机构名', 'nz': '专有名词',
    'nw': '作品名', 'v': '动词', 'vd': '副动词', 'vn': '名动词',
    'a': '形容词', 'ad': '副形词', 'an': '名形词',
    'd': '副词', 'f': '方位词', 'r': '代词', 's': '处所词', 't': '时间词',
    'm': '数词', 'q': '量词', 'p': '介词', 'c': '连词', 'u': '助词',
    'xc': '其他虚词', 'w': '标点',
}


def _load_char_to_id(path):
    table = {}
    with io.open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip('\n')
            fields = line.split('\t')
            if len(fields) != 2:
                continue
            table[fields[1]] = int(fields[0])
    return table


def _load_id_to_tag(path):
    table = {}
    with io.open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip('\n')
            fields = line.split('\t')
            if len(fields) != 2:
                continue
            table[fields[0]] = fields[1]
    return table


def _viterbi_decode(emissions, start, end, transitions):
    """按线性链条件随机场得分求最优标签序列。"""
    length, n_tags = emissions.shape
    if length == 0:
        return []
    index = np.arange(n_tags)
    dp = np.float32(emissions[0]) + start
    backpointers = np.empty((length - 1, n_tags), dtype=np.int32)
    for step in range(1, length):
        scores = dp[:, None] + transitions
        best_prev = np.argmax(scores, axis=0)
        dp = np.float32(scores[best_prev, index]) + emissions[step]
        backpointers[step - 1] = best_prev
    best = int(np.argmax(dp + end))
    path = [best]
    for step in range(length - 2, -1, -1):
        best = int(backpointers[step, best])
        path.append(best)
    path.reverse()
    return path


class LAC:
    """本地ONNX中文词法分析器，提供分词、词性标注与命名实体识别。

    模型目录默认使用包内资源，目录下需要包含lac_encoder.onnx、
    lac_crf_transitions.npy、word.dic与tag.dic。
    """

    def __init__(self, model_dir=None):
        data_dir = Path(model_dir) if model_dir else _DATA_DIR
        self._char_to_id = _load_char_to_id(data_dir / 'word.dic')
        self._id_to_char = {str(v): k for k, v in self._char_to_id.items()}
        self._oov_id = self._char_to_id.get('OOV', len(self._char_to_id) - 1)
        self._id_to_tag = _load_id_to_tag(data_dir / 'tag.dic')

        crf_weights = np.load(data_dir / 'lac_crf_transitions.npy').astype(
            np.float32, copy=False,
        )
        self._start = np.ascontiguousarray(crf_weights[0])
        self._end = np.ascontiguousarray(crf_weights[1])
        self._transitions = np.ascontiguousarray(crf_weights[2:])

        self._session = ort.InferenceSession(
            str(data_dir / 'lac_encoder.onnx'),
            providers=['CPUExecutionProvider'],
        )
        self._output_name = self._session.get_outputs()[0].name

    def run(self, texts):
        """对单个字符串或字符串列表进行词法分析。"""
        if isinstance(texts, str):
            return self._predict_one(texts)
        return [self._predict_one(text) for text in texts]

    def _predict_one(self, text):
        sents, tags = self._predict_lists(text)
        return list(zip(sents, tags))

    def _predict_lists(self, text):
        text = text.strip()
        if not text:
            return [], []
        token_ids = np.fromiter(
            (self._char_to_id.get(char, self._oov_id) for char in text),
            dtype=np.int64,
            count=len(text),
        ).reshape(1, -1)
        logits = self._session.run(None, {'token_ids': token_ids})[0]
        tag_ids = _viterbi_decode(
            logits[0], self._start, self._end, self._transitions,
        )
        return self._parse_result(text, tag_ids)

    def _parse_result(self, text, tag_ids):
        pieces = []
        for char in text:
            word_id = self._char_to_id.get(char, self._oov_id)
            word = self._id_to_char[str(word_id)]
            pieces.append(' ' if word == 'OOV' else word)
        tags = [self._id_to_tag[str(tag_id)] for tag_id in tag_ids]

        sent_out = []
        tags_out = []
        partial = ''
        for ind, tag in enumerate(tags):
            if partial == '':
                partial = pieces[ind]
                tags_out.append(tag.split('-')[0])
                continue
            if tag.endswith('-B') or (tag == 'O' and tags[ind - 1] != 'O'):
                sent_out.append(partial)
                tags_out.append(tag.split('-')[0])
                partial = pieces[ind]
                continue
            partial += pieces[ind]
        if len(sent_out) < len(tags_out):
            sent_out.append(partial)
        return sent_out, tags_out
