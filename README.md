# Website reader: sourced answers, tables and fact-checked company briefs

[![tests](https://github.com/slimaneoptic/site-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/slimaneoptic/site-chatbot/actions/workflows/tests.yml)

An AI model reads websites here, and code checks what it says. Three tools share that idea:

| Tool | What you get | What the code checks |
|---|---|---|
| **Chat** (`app.py`) | Short answers from a website or PDFs, with sources | Only passages that match the question reach the model. If none match, it says so without asking the model |
| **Table** (`app.py`) | One row per item with the fields you name, as CSV or JSON | A value that isn't written on the page is left empty |
| **Company briefs** (`sitebriefs/`) | What a company sells, to whom, and what's new | Every fact comes with its sentence and URL, or it is dropped |

**Try it:** https://slimanechanchoul.com/ask/ or the [Streamlit app](https://slimaneoptic-chatbot.streamlit.app) (it may take a minute to wake).

![A sourced answer in the chat](docs/screenshot.png)

## Results

| Test | Result |
|---|---|
| Chat: 26 questions on saved pages (follow-ups, Arabic and French, and questions the site can't answer) | **26 of 26** correct, up from 21 in the first version, at 39% lower model cost |
| Chat: 8 questions on a list page ("who said...?") | **8 of 8** correct, up from 5 before items were kept together |
| Briefs: 22 public store sites, homepage and about page | **18 briefs**, 4 sites skipped (2 refused, 1 browser error, 1 almost empty) |
| Briefs: 104 facts kept, each read next to its sentence | **103 fully backed**, 1 reads more into its sentence than it says |
| Briefs: speed and cost with Claude Haiku | 49 seconds and $0.04 for all 22 sites |

The 26 questions ran on October 13, 2026 ([before](eval/results/baseline.json), [after](eval/results/current.json)), the list page (with Claude Haiku) and the briefs on December 22, 2026.

## Company briefs

```json
{
 "category": "notable",
 "fact": "Ooni launched the world's first portable pizza oven in 2012, creating the category.",
 "sentence": "Ooni revolutionized the outdoor cooking landscape in 2012 by launching the world’s first portable pizza oven, creating the category and turning a generation of pizza eaters into pizza makers across the globe.",
 "url": "https://ooni.com/pages/about-us",
 "reworded": false
}
```

1. **Read.** Homepage and about page, robots.txt first. If the page has under 150 words once menus, banners and footers are gone, a headless browser opens it. A site that refuses is skipped, never forced.
2. **Extract.** The page goes to the model as numbered sentences. The model writes a fact and gives a sentence *number*, so it can't misquote.
3. **Check.** Code copies the sentence, confirms it is on the page, and rejects a fact that uses a number, name or word its sentence doesn't have.
4. **Retry once.** A rejected fact gets one more try in its sentence's own words. In the run above that saved 45 facts and dropped 22.

Companies run in parallel, errors are retried, and one bad site never stops the run. Each company's tokens and cost are logged. Output is validated with Pydantic.

Set `provider` (`openai`, `anthropic` or `claude_cli`) and `model` in [the config](examples/config.json), put the key in `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, then:

```bash
pip install -r requirements-briefs.txt && playwright install chromium
python -m sitebriefs examples/companies.csv examples/config.json   # writes briefs.json
```

The run above used `claude_cli`; the two API clients are covered by tests with a fake client. See a [full example output](examples/briefs.json).

## Chat and tables

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your-key   # without a key it shows the best passages instead of written answers
streamlit run app.py
```

- **Search:** BM25+ with a relevance cutoff, follow-up questions, and questions in another language than the site.
- **PDFs:** text-based files, cited as "file.pdf, page N".
- **Crawler:** stays inside the address you give, follows robots.txt, waits between requests, and refuses private network addresses on every redirect.
- **JavaScript sites:** pages with almost no text are read again through [Jina Reader](https://jina.ai/reader/), an outside service that receives the page address.
- **Cost control:** answer cache, plus daily, per-visitor and per-network limits.
- **Models:** Gemini 3.8 Flash through OpenRouter, with automatic fallback. `OPENROUTER_MODELS="model-a,model-b"` changes the order.

## Tests

```bash
pip install -r requirements.txt -r requirements-briefs.txt pytest
pytest -q tests                       # 239 tests, no key needed
python eval/run.py --mode full --tag mine   # the 26 questions, needs OPENROUTER_API_KEY
```

---
Built by S'limane Chanchoul. Need something like this on your own sites or documents? [Find me on Upwork](https://www.upwork.com/freelancers/~01d6ae0f1a06a43ac0).
