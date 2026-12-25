"""Understand and produce the few phrases that must be exact: digits, yes or no, money, dates."""

import re
from datetime import datetime

from .rules import TIMEZONE

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_DIGIT_WORDS = {word: str(i) for i, word in enumerate(_ONES)} | {"oh": "0", "o": "0"}

# What speech recognition may write when a caller says a digit.
_SOUNDS_LIKE = {"won": "one", "to": "two", "too": "two", "tu": "two", "for": "four", "ate": "eight"}

_YES = {
    *("yes", "yeah", "yep", "yup", "sure", "ok", "okay", "correct", "confirm", "confirmed"),
    *("proceed", "right", "absolutely", "definitely"),
}
_YES_PHRASES = ("go ahead", "do it", "please do", "that's fine", "sounds good")
# Any of these means the answer is not a plain yes, even if it also contains one.
_NOT_YES = {
    *("no", "nope", "not", "don't", "dont", "wait", "stop", "but", "cancel", "never", "if"),
    *("what", "why", "how", "when", "which", "can", "could", "would", "or", "actually", "instead"),
    *("maybe", "hold", "sorry"),
}
_NO_PHRASES = ("no", "nope", "don't", "do not", "not now", "never mind", "leave it", "keep it")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+|\d", text.lower().replace("\u2019", "'"))


def spoken_digits(text: str) -> str:
    """'four two seven one', '42 71' and 'forty-two seventy-one' all become '4271'."""
    digits: list[str] = []
    repeat = 1
    words = _words(text)
    # "to" and "for" are digits only if everything else is one too.
    alike = [_SOUNDS_LIKE.get(word, word) for word in words]
    if all(word in _DIGIT_WORDS or word.isdigit() for word in alike):
        words = alike
    i = 0
    while i < len(words):
        word = words[i]
        found = ""
        if word in ("double", "triple"):
            repeat = 2 if word == "double" else 3
        elif word.isdigit():
            found = word
        elif word in _DIGIT_WORDS:
            found = _DIGIT_WORDS[word]
        elif word in _TEENS:
            found = str(10 + _TEENS.index(word))
        elif word in _TENS:
            tens = 2 + _TENS.index(word)
            following = words[i + 1] if i + 1 < len(words) else ""
            if following in _ONES[1:]:
                found = f"{tens}{_ONES.index(following)}"
                i += 1
            else:
                found = f"{tens}0"
        if found:
            digits.append(found * repeat)
            repeat = 1
        i += 1
    return "".join(digits)


def is_yes(text: str) -> bool:
    """True only for a short, clear yes. Money moves on this answer, so doubt means no."""
    words = _words(text)
    if not words or len(words) > 8 or "?" in text or _NOT_YES & set(words):
        return False
    joined = " ".join(words)
    return words[0] in _YES or any(phrase in joined for phrase in _YES_PHRASES)


def is_no(text: str) -> bool:
    joined = " ".join(_words(text))
    return any(joined == phrase or joined.startswith(phrase + " ") for phrase in _NO_PHRASES)


def rupees(paise: int) -> str:
    whole, rest = divmod(paise, 100)
    return f"{whole:,} rupees" + (f" and {rest} paise" if rest else "")


def spoken_time(moment: datetime) -> str:
    local = moment.astimezone(TIMEZONE)
    clock = f"{local:%I:%M %p}".lstrip("0")
    return f"{local:%A}, {local.day} {local:%B} at {clock}"


def for_speech(text: str) -> str:
    """Remove what a voice should not read out: markdown, symbols, long dashes."""
    text = re.sub(r"\u20b9\s?([\d,]+)", r"\1 rupees", text)
    text = re.sub(r"[*_#`>|]+", "", text)
    text = re.sub(r"^\s*(?:[-\u2022]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    text = text.replace("\u2014", ", ").replace("\u2013", " to ").replace("%", " percent")
    return re.sub(r"\s+", " ", text).strip()
