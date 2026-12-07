import pytest

from legal_bot.jsregex import js_number, js_re, js_round, matches


def test_word_boundary_is_ascii_like_javascript() -> None:
    # "é" is a word character in Python but not in JavaScript.
    assert js_re(r'\bcaf\b', 'u').search('café') is not None
    assert js_re(r'\d', 'u').search('٣') is None


def test_space_includes_unicode_spaces() -> None:
    assert js_re(r'a\sb', 'u').search('a b') is not None
    assert js_re(r'[^\s]+', 'u').fullmatch('ab') is not None


def test_dollar_matches_only_at_the_very_end() -> None:
    assert js_re(r'a$', 'u').search('a\n') is None
    assert js_re(r'a$', 'u').search('a') is not None


def test_dot_excludes_javascript_line_terminators_unless_s_flag() -> None:
    assert js_re(r'a.b', 'u').search('a\rb') is None
    assert js_re(r'a.b', 'su').search('a\nb') is not None


def test_variable_length_lookbehind_and_case_insensitivity() -> None:
    pattern = js_re(r'(?<!\b(?:section|rule))\s(?=\(\d\))', 'iu')
    assert pattern.search('see SECTION (2)') is None
    assert pattern.search('and (2)') is not None


def test_literal_bracket_inside_a_class() -> None:
    assert matches(js_re(r'[“"―‖\'‘[]', 'gu'), '[x"') == ['[', '"']


def test_negated_escapes_inside_a_class() -> None:
    # [\s\S] matches any character, line breaks included, as in JavaScript.
    assert js_re(r'\nCHAPTER\s+[IVXLCDM]+\b[\s\S]*$', 'u').sub('', 'a\nCHAPTER XI\nrest\n', count=1) == 'a'
    assert js_re(r'[x\d\W]+', 'u').fullmatch('x9-') is not None
    assert js_re(r'[x\d\W]+', 'u').fullmatch('y') is None
    with pytest.raises(ValueError, match='not supported'):
        js_re(r'[^\S]', 'u')


def test_rounding_and_number_strings_follow_javascript() -> None:
    assert js_round(2.5) == 3
    assert js_round(-2.5) == -2
    assert js_number(1000.0) == '1000'
    assert js_number(1.5) == '1.5'
    assert js_number(1.5e-7) == '1.5e-7'
