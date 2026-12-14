"""JavaScript-compatible regular expressions and helpers.

The rules in this project were written and measured as JavaScript regular
expressions. Python's syntax is close but not equal: in JavaScript (with the
``u`` flag) ``\\b``, ``\\w`` and ``\\d`` are ASCII-only, ``\\s`` includes
Unicode spaces, ``$`` matches only at the very end, and ``.`` excludes four
line terminators. ``js_re`` translates a JavaScript pattern so that it matches
exactly the same strings, using the ``regex`` module (which also supports
JavaScript's variable-length lookbehind and ``\\p{...}`` classes).
"""

from __future__ import annotations

import math
import unicodedata
from functools import cache

import regex

_WORD = 'A-Za-z0-9_'
_SPACE = '\\t\\n\\x0b\\x0c\\r \\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000\\ufeff'
_BOUNDARY = f'(?:(?<=[{_WORD}])(?![{_WORD}])|(?<![{_WORD}])(?=[{_WORD}]))'
_NOT_BOUNDARY = f'(?:(?<=[{_WORD}])(?=[{_WORD}])|(?<![{_WORD}])(?![{_WORD}]))'
_IN_CLASS = {'d': '0-9', 'w': _WORD, 's': _SPACE}
_OUTSIDE = {
    'd': '[0-9]',
    'D': '[^0-9]',
    'w': f'[{_WORD}]',
    'W': f'[^{_WORD}]',
    's': f'[{_SPACE}]',
    'S': f'[^{_SPACE}]',
    'b': _BOUNDARY,
    'B': _NOT_BOUNDARY,
}


_TERMINATOR = '\n\r\u2028\u2029'


def _translate(source: str, dot_all: bool, multiline: bool = False) -> str:
    out: list[str] = []
    in_class = False
    # Where the open class starts in `out`, and its negated escapes (D, W, S).
    class_start = 0
    negated: list[str] = []
    i = 0
    while i < len(source):
        char = source[i]
        if char == '\\' and i + 1 < len(source):
            nxt = source[i + 1]
            if in_class and nxt in _IN_CLASS:
                out.append(_IN_CLASS[nxt])
            elif in_class and nxt in 'DWS':
                if out[class_start + 1 : class_start + 2] == ['^']:
                    raise ValueError(f'Negated class escape \\{nxt} inside [^] is not supported')
                negated.append(f'[^{_IN_CLASS[nxt.lower()]}]')
            elif not in_class and nxt in _OUTSIDE:
                out.append(_OUTSIDE[nxt])
            elif nxt == 'u' and source[i + 2 : i + 3] == '{':
                end = source.index('}', i)
                out.append(f'\\x{{{source[i + 3 : end]}}}')
                i = end + 1
                continue
            else:
                out.append(char + nxt)
            i += 2
            continue
        if in_class:
            if char == ']':
                in_class = False
                if negated:
                    # A class such as [a\S] matches what (?:[a]|[^<spaces>]) matches.
                    positive = ''.join(out[class_start:]) + ']'
                    del out[class_start:]
                    parts = ([positive] if positive != '[]' else []) + negated
                    out.append(f'(?:{"|".join(parts)})')
                    negated = []
                    i += 1
                    continue
            elif char == '[':
                # A literal "[" inside a class; Python's regex module would
                # read it as a nested set.
                out.append('\\[')
                i += 1
                continue
            out.append(char)
        elif char == '[':
            in_class = True
            class_start = len(out)
            out.append(char)
            if source[i + 1 : i + 2] == '^':
                out.append('^')
                i += 1
            if source[i + 1 : i + 2] == ']':
                # "[]" or "[^]" in JavaScript; "]" first is literal in Python.
                raise ValueError('Empty character classes are not supported')
        elif char == '$':
            out.append(f'(?=[{_TERMINATOR}]|\\Z)' if multiline else '\\Z')
        elif char == '^' and multiline:
            out.append(f'(?:(?<=[{_TERMINATOR}])|\\A)')
        elif char == '.' and not dot_all:
            out.append('[^\\n\\r\\u2028\\u2029]')
        else:
            out.append(char)
        i += 1
    return ''.join(out)


@cache
def js_re(source: str, flags: str = '') -> regex.Pattern[str]:
    """Compile a JavaScript pattern (``u`` semantics) with flags such as ``iu``.

    ``g`` is accepted and ignored: callers choose between search, finditer and
    sub themselves.
    """
    options = regex.VERSION0
    if 'i' in flags:
        options |= regex.IGNORECASE
    if 's' in flags:
        options |= regex.DOTALL
    return regex.compile(_translate(source, 's' in flags, 'm' in flags), options)


def matches(pattern: regex.Pattern[str], text: str) -> list[str]:
    """``text.match(/.../g) ?? []``: every whole match."""
    if pattern.groups == 0:
        # Without capture groups findall returns the same whole matches, in C.
        return pattern.findall(text)
    return [found.group(0) for found in pattern.finditer(text)]


def nfkc(text: str) -> str:
    return unicodedata.normalize('NFKC', text)


def lower(text: str) -> str:
    """``toLocaleLowerCase('en-US')``."""
    return text.lower()


def js_round(value: float) -> int:
    """``Math.round``: halves round up, towards positive infinity."""
    return math.floor(value + 0.5)


def round3(value: float) -> float:
    """``Math.round(value * 1000) / 1000``."""
    return js_round(value * 1000) / 1000


def js_number(value: float) -> str:
    """``String(value)`` for a JavaScript number."""
    if math.isnan(value):
        return 'NaN'
    if math.isinf(value):
        return 'Infinity' if value > 0 else '-Infinity'
    if value == int(value) and abs(value) < 1e21:
        return str(int(value))
    text = repr(float(value))
    if 'e' in text:
        mantissa, exponent = text.split('e')
        sign = '-' if exponent.startswith('-') else '+'
        return f'{mantissa}e{sign}{exponent.lstrip("+-").lstrip("0") or "0"}'
    return text


def utf16_length(text: str) -> int:
    """``text.length`` in JavaScript: UTF-16 code units."""
    return len(text) + sum(1 for character in text if ord(character) > 0xFFFF)


def js_slice(text: str, length: int) -> str:
    """``text.slice(0, length)``, counted in UTF-16 code units as JavaScript does."""
    if text.isascii():
        return text[:length]
    units = 0
    for index, character in enumerate(text):
        units += 2 if ord(character) > 0xFFFF else 1
        if units > length:
            return text[:index]
    return text
