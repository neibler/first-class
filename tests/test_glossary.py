"""Underlined terms: the meaning box is tied to its term for screen readers."""

import re

from frontend.glossary import TERMS, term


def test_term_points_at_its_own_meaning_box():
    html = term("VaR", "나쁜 날 하루 손실 · VaR 95%")
    described = re.search(r'aria-describedby="([^"]+)"', html).group(1)
    box = re.search(r'class="fc-tip" id="([^"]+)" role="tooltip"', html).group(1)
    assert described == box
    assert html.count('tabindex="0"') == 1
    assert "나쁜 날 하루 손실 · VaR 95%" in html


def test_same_word_twice_on_a_page_gets_two_ids():
    first, second = term("MDD"), term("MDD")
    ids = [re.search(r'id="([^"]+)"', h).group(1) for h in (first, second)]
    assert ids[0] != ids[1]


def test_every_meaning_is_escaped_text():
    for word in TERMS:
        html = term(word)
        assert "<script" not in html and html.endswith("</span></span>")
