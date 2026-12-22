import logging
from concurrent.futures import ThreadPoolExecutor

from . import llm
from .check import on_page, support
from .clean import raw_text, sentences
from .fetch import Site, Skip, about_url
from .models import Brief, Dropped, Fact

log = logging.getLogger("sitebriefs")


def collect(company: str, website: str, cfg):
    """Homepage + about page -> Brief shell and [(url, sentences, raw page text)]."""
    brief = Brief(company=company, website=website, status="ok")
    site = Site(website, cfg)
    home, html, browser = site.page(site.home)
    got = [(home, html, browser)]
    about = about_url(home, html)
    if about and about != home:
        try:
            got.append(site.page(about))
        except Skip as e:
            brief.skip_reason = f"about page not read: {e}"
    else:
        brief.skip_reason = "no about page link found"
    pages = []
    for url, html, browser in got:
        brief.pages.append(url)
        if browser:
            brief.used_browser.append(url)
        pages.append((url, sentences(html), raw_text(html)))
    if sum(len(s) for _, s, _ in pages) < 5:
        raise Skip("almost no readable text")
    return brief, pages


def numbered(company, pages):
    index, lines = [], [f"Company: {company}"]
    for url, sents, raw in pages:
        lines.append(f"\nPAGE {url}")
        for s in sents:
            index.append((s, url, raw))
            lines.append(f"[{len(index)}] {s}")
    return "\n".join(lines), index


def add_cost(brief, tin, tout, cost):
    brief.input_tokens += tin
    brief.output_tokens += tout
    brief.cost_usd = round(brief.cost_usd + cost, 6)


def ask_json(prompt, brief, cfg):
    """One call, asked again once if the reply is not JSON. Tokens and cost are added to the brief."""
    for attempt in range(2):
        out, *cost = llm.complete(prompt, llm.RULES, cfg)
        add_cost(brief, *cost)
        try:
            return llm.parse(out)
        except (ValueError, AttributeError):
            if attempt:
                raise Skip("model did not return JSON twice")


def extract(brief, pages, cfg):
    text, index = numbered(brief.company, pages)
    ask = ('\n\nReturn {"facts":[{"category":"sells|sells_to|notable","fact":"...","sentence":N}]} '
           "where N is the number of the ONE sentence that supports the fact. Do not copy the sentence.")
    again = []
    for f in ask_json(text + ask, brief, cfg):
        cat, fact, n = str(f.get("category")), str(f["fact"]), f.get("sentence")
        sentence = url = None
        if isinstance(n, int) and 1 <= n <= len(index):
            sentence, url, raw = index[n - 1]
        if sentence is None:
            reason = f"bad sentence number {n}"
        elif cat not in ("sells", "sells_to", "notable"):
            reason = "unknown category"
        elif not on_page(sentence, raw):
            reason = "sentence not found on the page"
        else:
            reason = support(fact, sentence, brief.company)
            if reason and cfg.retry_dropped:
                again.append((cat, fact, sentence, url, reason))
                continue
        if reason:
            brief.dropped.append(Dropped(category=cat, fact=fact, reason=reason, sentence=sentence))
        else:
            brief.facts.append(Fact(category=cat, fact=fact, sentence=sentence, url=url))
    if again:
        reword(brief, again, cfg)
    return brief


def reword(brief, again, cfg):
    """One more try for facts whose wording went past their sentence. What still fails is dropped."""
    lines = [f"[{i}] fact: {fact}\n    sentence: {sentence}" for i, (_, fact, sentence, _, _) in enumerate(again, 1)]
    prompt = (f"Company: {brief.company}\nEach fact below says something its sentence does not.\n\n" + "\n".join(lines) +
              '\n\nReturn {"facts":[{"n":N,"fact":"..."}]}: each fact rewritten with words from its own sentence only. '
              "Leave a fact out if its sentence does not support it, or if what remains is only a slogan, a sale line or a menu label.")
    try:
        new = {f.get("n"): str(f["fact"]) for f in ask_json(prompt, brief, cfg)}
    except (Skip, RuntimeError):
        new = {}   # keep the first-pass facts even when the second call fails
    for i, (cat, fact, sentence, url, reason) in enumerate(again, 1):
        if i in new and support(new[i], sentence, brief.company) is None:
            brief.facts.append(Fact(category=cat, fact=new[i], sentence=sentence, url=url, reworded=True))
        else:
            brief.dropped.append(Dropped(category=cat, fact=fact, reason=reason, sentence=sentence))


def guarded(company, website, step):
    """One company can never stop the run."""
    try:
        return step()
    except Exception as e:
        return Brief(company=company, website=website, status="skipped", skip_reason=str(e)[:200] or type(e).__name__)


def run(companies, cfg):
    def one(c):
        def step():
            brief, pages = collect(*c, cfg)
            return extract(brief, pages, cfg)
        b = guarded(*c, step)
        log.info("%s: %s, %d facts kept (%d reworded), %d dropped, %d in / %d out tokens, $%.4f %s", b.company, b.status,
                 len(b.facts), sum(f.reworded for f in b.facts), len(b.dropped), b.input_tokens, b.output_tokens, b.cost_usd, b.skip_reason or "")
        return b
    with ThreadPoolExecutor(cfg.workers) as pool:
        return list(pool.map(one, companies))
