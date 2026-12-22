"""HTML -> text blocks without menus, cookie banners, popups and footers, then numbered sentences."""
import re

from bs4 import BeautifulSoup

JUNK = re.compile(r"cookie|consent|gdpr|popup|modal|newsletter|drawer|mega-?menu|navbar|breadcrumb|footer|"
                  r"cart|announcement|skip-to", re.I)
BLOCK = ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "div", "section", "article", "br", "td", "tr",
         "blockquote", "main"]
PII = re.compile(r"[\w.+-]+@[\w-]+\.\w+|\+?\d[\d\s().-]{8,}\d")


def page_blocks(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "template", "svg", "nav", "header", "footer", "aside",
                   "form", "select", "button", "iframe", "dialog"]):
        t.decompose()
    total = len(soup.get_text(strip=True)) or 1
    for t in soup.find_all(True):
        if t.decomposed or t.name in ("html", "body", "main"):
            continue
        mark = " ".join(t.get("class") or []) + " " + str(t.get("id") or "") + " " + str(t.get("role") or "")
        # never remove a wrapper that holds most of the page
        if (JUNK.search(mark) or re.search(r"\b(dialog|navigation|banner|contentinfo)\b", mark)) \
                and len(t.get_text(strip=True)) < 0.4 * total:
            t.decompose()
    for t in soup.find_all(BLOCK):
        t.insert_before("\n")
        t.append("\n")
    lines = (re.sub(r"\s+", " ", x).strip() for x in soup.get_text(" ").split("\n"))
    return [x for x in lines if x]


def sentences(html: str, limit: int = 140) -> list[str]:
    seen, out = set(), []
    for block in page_blocks(html):
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])", block):
            key = s.lower()
            if len(s.split()) < 3 or len(s) > 500 or key in seen or PII.search(s):
                continue
            seen.add(key)
            out.append(s)
            if len(out) == limit:
                return out
    return out


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def raw_text(html: str) -> str:
    """The whole visible page, not cleaned: what a supporting sentence is checked against."""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "template"]):
        t.decompose()
    return squash(soup.get_text(" "))
