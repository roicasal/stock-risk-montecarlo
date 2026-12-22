"""Translations, notices and number formats."""

import copy
import pickle
import re
from pathlib import Path
from string import Formatter

import pandas as pd
import pytest

from src.formatting import money, num, pct
from src.i18n import LANGUAGES, TEXTS, Notice, Translator


def fields(template):
    return {name for _, name, _, _ in Formatter().parse(template) if name}


def test_every_text_is_complete_in_all_languages():
    for key, versions in TEXTS.items():
        assert len(versions) == len(LANGUAGES), key
        assert len({frozenset(fields(v)) for v in versions}) == 1, key
        assert all(versions) or key == "unit.none", key


def test_every_key_used_in_the_code_exists():
    root = Path(__file__).resolve().parents[1]
    code = "".join(p.read_text("utf-8") for d in ("src", "app") for p in (root / d).glob("*.py"))
    used = set(re.findall(r"""\b(?:t|Notice|UploadError)\(\s*["']([\w.]+)["']""", code))
    assert len(used) > 50
    assert used <= set(TEXTS)


def test_notice_is_english_text_that_can_be_translated():
    notice = Notice("few_sale_days", n=5)
    assert notice == "Only 5 days with sales: estimates are very uncertain"
    assert Translator("gl").notice(notice).startswith("Só 5 días")
    assert Translator("es").notice("plain text") == "plain text"


@pytest.mark.parametrize("clone", [copy.deepcopy, lambda n: pickle.loads(pickle.dumps(n))])
def test_notice_survives_the_streamlit_cache(clone):
    notice = clone(Notice("csv.columns", columns=("date", "units_sold")))
    assert notice == "Missing columns: date, sales."
    assert Translator("es").notice(notice) == "Faltan columnas: fecha, ventas."


def test_number_formats():
    assert num(1234.56, 1) == "1,234.6"
    assert num(1234.56, 1, lang="gl") == "1.234,6"
    assert pct(0.951) == "95.1%" and pct(0.951, lang="es") == "95,1 %"
    assert money(-1234) == "-€1,234" and money(1234, lang="gl") == "1.234 €"
    assert Translator("en").date(pd.Timestamp("2025-12-30")) == "30 Dec 2025"


def test_unknown_language_rejected():
    with pytest.raises(ValueError):
        Translator("fr")
