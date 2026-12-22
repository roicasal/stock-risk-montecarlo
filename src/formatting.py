"""Number formatting: 1,234.5 in English; 1.234,5 in Galician and Spanish."""

import pandas as pd


def num(value: float, decimals: int = 0, sign: bool = False, lang: str = "en") -> str:
    """Number with the separators of the language."""
    if pd.isna(value):
        return "n/a" if lang == "en" else "n/d"
    value = round(float(value), decimals) + 0.0  # avoids "-0"
    text = f"{value:{'+' if sign else ''},.{decimals}f}"
    if lang == "en":
        return text
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


def pct(value: float, decimals: int = 1, lang: str = "en") -> str:
    """Percentage from a fraction (0.95 gives 95.0%)."""
    text = num(100 * value, decimals, lang=lang)
    if pd.isna(value):
        return text
    return f"{text}%" if lang == "en" else f"{text} %"


def money(value: float, decimals: int = 0, sign: bool = False, lang: str = "en") -> str:
    """Amount in euros."""
    text = num(value, decimals, sign, lang)
    if pd.isna(value):
        return text
    if lang != "en":
        return f"{text} €"
    return f"{text[0]}€{text[1:]}" if text[0] in "+-" else f"€{text}"
