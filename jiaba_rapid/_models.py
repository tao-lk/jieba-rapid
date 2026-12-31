# -*- coding: utf-8 -*-
"""Loaders that expose the built-in model tables as plain Python containers."""
import math
import os
import struct

_ASSET_DIR = os.path.join(os.path.dirname(__file__), "assets")


def _read_bytes(name):
    with open(os.path.join(_ASSET_DIR, name), "rb") as f:
        return f.read()


def load_finalseg_model():
    data = _read_bytes("finalseg.bin")
    pos = 8
    start_vals = struct.unpack_from("<4d", data, pos)
    pos += 32
    trans_vals = struct.unpack_from("<16d", data, pos)
    pos += 128
    letters = ("B", "M", "E", "S")
    start_p = {letters[i]: start_vals[i] for i in range(4)}
    trans_p = {}
    for i, a in enumerate(letters):
        row = {}
        for j, b in enumerate(letters):
            value = trans_vals[i * 4 + j]
            if not math.isnan(value):
                row[b] = value
        trans_p[a] = row
    emit_p = {}
    for a in letters:
        count = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        table = {}
        for _ in range(count):
            code, prob = struct.unpack_from("<Id", data, pos)
            pos += 12
            table[chr(code)] = prob
        emit_p[a] = table
    return start_p, trans_p, emit_p


def load_posseg_model():
    data = _read_bytes("posseg.bin")
    pos = 8
    state_count = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    states = []
    for _ in range(state_count):
        blen = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        b = data[pos:pos + blen].decode("utf-8")
        pos += blen
        plen = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        p = data[pos:pos + plen].decode("utf-8")
        pos += plen
        states.append((b, p))

    start_vals = struct.unpack_from("<%dd" % state_count, data, pos)
    pos += 8 * state_count
    start_p = {states[i]: start_vals[i] for i in range(state_count)}

    trans_p = {}
    for i in range(state_count):
        count = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        row = {}
        for _ in range(count):
            target, prob = struct.unpack_from("<Id", data, pos)
            pos += 12
            row[states[target]] = prob
        trans_p[states[i]] = row

    emit_p = {}
    for i in range(state_count):
        count = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        table = {}
        for _ in range(count):
            code, prob = struct.unpack_from("<Id", data, pos)
            pos += 12
            table[chr(code)] = prob
        emit_p[states[i]] = table

    char_count = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    char_state_tab = {}
    for _ in range(char_count):
        code, n = struct.unpack_from("<IH", data, pos)
        pos += 6
        indices = struct.unpack_from("<%dH" % n, data, pos)
        pos += 2 * n
        char_state_tab[chr(code)] = tuple(states[j] for j in indices)
    return char_state_tab, start_p, trans_p, emit_p
