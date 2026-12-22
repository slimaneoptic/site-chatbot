"""Code checks: the sentence is on the page, and the fact is carried by that sentence."""
import re

from .clean import squash

STOP = set("""a an and are as at be by for from has have in into is it its of on or that the their them they this to
with who which also company brand sells sell selling offers offer offering products product customers including
include includes such other range notably described reports giving featuring based called named their its""".split())


NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def stem(w: str) -> str:
    w = w.lower()
    for suf in ("'s", "ing", "ies", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w[:6]


def tokens(s: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'’]+|\d[\d,.]*\d|\d", s.replace("’", "'"))


def support(fact: str, sentence: str, company: str) -> str | None:
    """None if every number, name and content word of the fact is in its sentence, else the reason to drop it.

    Strict on purpose: it loses some true facts, and what it keeps adds nothing the page does not say.
    """
    raw = [t.lower() for t in tokens(sentence)]
    have = {stem(t) for t in raw} | {stem(t) for t in tokens(company)}
    nums = {n.replace(",", "") for n in NUMBER.findall(sentence)}
    for n in NUMBER.findall(fact):
        if n.replace(",", "") not in nums:
            return f"number {n} not in the sentence"
    content = 0
    for t in tokens(fact):
        word = t.lower()
        if word in STOP or len(t) <= 2 or t[0].isdigit():
            continue
        content += 1
        if stem(t) in have or (len(t) > 4 and any(w.startswith(word[:5]) for w in raw)):
            continue
        return f"word '{t}' not in the sentence"
    return None if content else "no key word to check"


def on_page(sentence: str, raw: str) -> bool:
    return squash(sentence) in raw
