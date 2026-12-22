"""sitebriefs: every kept fact is carried by a sentence that is on the page. No network, no real model."""
import json
import sys
import types

import pytest

pytest.importorskip("bs4")
pytest.importorskip("httpx")
pytest.importorskip("pydantic")
from sitebriefs import llm, pipeline  # noqa: E402
from sitebriefs.check import on_page, support  # noqa: E402
from sitebriefs.clean import raw_text, sentences  # noqa: E402
from sitebriefs.config import Config  # noqa: E402
from sitebriefs.fetch import Skip, about_url, words  # noqa: E402

HOME = """<html><body><nav><a href="/shop">Shop all products now</a></nav>
<div class="cookie-banner"><p>We use cookies to improve your visit.</p></div>
<main><h1>Oak &amp; Ember makes wood-fired ovens for small gardens.</h1>
<p>Our ovens reach 450 degrees in 15 minutes. Founded in Leeds in 2014, we now ship to 12 countries.</p>
<p>Every oven is built by hand in our own workshop.</p><p>Restaurants and home cooks use them every day.</p>
<p>Our new pellet burner is out this spring.</p></main>
<footer><p>Copyright Oak and Ember 2026 all rights reserved.</p><a href="/pages/about-us">About us</a></footer></body></html>"""
PAGES = [("https://oak.example/", sentences(HOME), raw_text(HOME))]


@pytest.mark.parametrize("fact, ok", [
    ("Founded in Leeds in 2014", True),
    ("Ships to 12 countries", True),
    ("Oak & Ember: founded in Leeds", True),
    ("Ships to 20 countries", False),             # number changed
    ("Founded in London in 2014", False),         # name changed
    ("Award-winning, founded in Leeds", False),   # praise the page does not give
    ("The company", False),                       # nothing to check
])
def test_a_fact_may_only_use_what_its_sentence_says(fact, ok):
    s = "Founded in Leeds in 2014, we now ship to 12 countries."
    assert (support(fact, s, "Oak & Ember") is None) == ok


def test_menus_cookie_banners_and_footers_never_reach_the_model():
    text = " ".join(sentences(HOME)).lower()
    assert "wood-fired ovens" in text
    assert not any(w in text for w in ("cookies", "shop all", "all rights reserved"))
    assert about_url("https://oak.example/", HOME) == "https://oak.example/pages/about-us"
    assert words("<html><body><div id='root'></div></body></html>") == 0   # a JavaScript shell: use the browser
    assert on_page("Every oven is built by hand in our own workshop.", raw_text(HOME))
    assert not on_page("Every oven is built by robots.", raw_text(HOME))


def number_of(start):
    return next(i for i, s in enumerate(PAGES[0][1], 1) if s.startswith(start))


def fake_model(monkeypatch, *replies):
    prompts, left = [], list(replies)

    def complete(prompt, system, cfg):
        prompts.append(prompt)
        r = left.pop(0)
        return (r if isinstance(r, str) else json.dumps({"facts": r})), 100, 20, 0.001
    monkeypatch.setattr(llm, "complete", complete)
    return prompts


def test_a_dropped_fact_gets_one_retry_in_its_sentences_words(monkeypatch):
    n = number_of("Founded")
    prompts = fake_model(
        monkeypatch,
        [{"category": "sells", "fact": "Makes wood-fired ovens for small gardens", "sentence": number_of("Oak")},
         {"category": "notable", "fact": "Established 2014 in Leeds", "sentence": n},
         {"category": "notable", "fact": "Sells across Europe", "sentence": n},
         {"category": "notable", "fact": "Made up", "sentence": 99}],
        [{"n": 1, "fact": "Founded in Leeds in 2014"}, {"n": 2, "fact": "Ships to 12 European countries"}])
    b = pipeline.extract(pipeline.Brief(company="Oak & Ember", website="oak.example", status="ok"), PAGES, Config())
    assert [(f.fact, f.reworded) for f in b.facts] == [("Makes wood-fired ovens for small gardens", False), ("Founded in Leeds in 2014", True)]
    assert {d.fact: d.reason for d in b.dropped} == {"Sells across Europe": "word 'across' not in the sentence", "Made up": "bad sentence number 99"}
    assert all(f.sentence in PAGES[0][1] for f in b.facts)   # the sentence is copied by code, never by the model
    assert len(prompts) == 2 and (b.input_tokens, b.output_tokens, b.cost_usd) == (200, 40, 0.002)


def test_a_failed_retry_keeps_the_facts_that_already_passed(monkeypatch):
    fake_model(monkeypatch, [{"category": "sells", "fact": "Makes wood-fired ovens", "sentence": number_of("Oak")},
                             {"category": "notable", "fact": "Famous ovens", "sentence": number_of("Oak")}], "sorry", "sorry")
    b = pipeline.extract(pipeline.Brief(company="Oak & Ember", website="oak.example", status="ok"), PAGES, Config())
    assert [f.fact for f in b.facts] == ["Makes wood-fired ovens"] and [d.fact for d in b.dropped] == ["Famous ovens"]


def test_one_bad_company_is_skipped_and_the_run_goes_on(monkeypatch):
    def collect(company, website, cfg):
        if company == "Blocked":
            raise Skip("site refused (HTTP 403 or bot check)")
        return pipeline.Brief(company=company, website=website, status="ok"), PAGES
    monkeypatch.setattr(pipeline, "collect", collect)
    fake_model(monkeypatch, [{"category": "sells", "fact": "Makes wood-fired ovens", "sentence": number_of("Oak")}])
    a, b = pipeline.run([("Blocked", "x.example"), ("Oak & Ember", "oak.example")], Config(workers=1))
    assert (a.status, a.skip_reason) == ("skipped", "site refused (HTTP 403 or bot check)")
    assert b.status == "ok" and len(b.facts) == 1


def test_model_errors_are_retried(monkeypatch):
    calls = []

    def flaky(prompt, system, cfg):
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "{}", 1, 1, 0.0
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setitem(llm.PROVIDERS, "claude_cli", flaky)
    assert llm.complete("p", "s", Config())[0] == "{}" and len(calls) == 3


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_provider_is_one_config_setting_and_cost_is_counted(monkeypatch, provider):
    sent, ns = {}, types.SimpleNamespace

    def create(**kw):
        sent.update(kw)
        if provider == "anthropic":
            return ns(content=[ns(type="text", text="hi")], usage=ns(input_tokens=1000, output_tokens=100))
        return ns(choices=[ns(message=ns(content="hi"))], usage=ns(prompt_tokens=1000, completion_tokens=100))
    client = ns(messages=ns(create=create), chat=ns(completions=ns(create=create)))
    fake = types.ModuleType(provider)
    setattr(fake, "Anthropic" if provider == "anthropic" else "OpenAI", lambda **kw: client)
    monkeypatch.setitem(sys.modules, provider, fake)
    out = llm.complete("p", "s", Config(provider=provider, model="m", usd_per_m_input=1, usd_per_m_output=5))
    assert out == ("hi", 1000, 100, pytest.approx(0.0015)) and sent["model"] == "m"
