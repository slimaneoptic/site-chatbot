"""Polite fetching: robots.txt first, one request at a time, no retry and no browser after a refusal."""
import re
import time
import urllib.robotparser
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from .clean import page_blocks


class Skip(Exception):
    pass


CHALLENGE = re.compile(r"(just a moment\.\.\.|verify you are (a )?human|cf-challenge|px-captcha|captcha-delivery|"
                       r"<title>\s*access denied)", re.I)


def host(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


class Site:
    def __init__(self, website: str, cfg):
        self.cfg = cfg
        self.home = website if website.startswith("http") else f"https://{website}/"
        self.http = httpx.Client(headers={"User-Agent": cfg.user_agent}, follow_redirects=True, timeout=cfg.timeout)
        self.robots = None

    def _get(self, url: str) -> httpx.Response:
        for attempt in range(self.cfg.retries):
            try:
                r = self.http.get(url)
                if r.status_code < 500:
                    return r
                err = f"HTTP {r.status_code}"
            except httpx.HTTPError as e:
                err = type(e).__name__
            if attempt < self.cfg.retries - 1:
                time.sleep(2 ** attempt)
        raise Skip(f"failed {self.cfg.retries} times: {err}")

    def allowed(self, url: str) -> bool:
        if self.robots is None:
            r = self._get(urljoin(self.home, "/robots.txt"))
            self.robots = urllib.robotparser.RobotFileParser()
            self.robots.parse(r.text.splitlines() if r.status_code == 200 else [])
        return self.robots.can_fetch(self.cfg.user_agent, url)

    def page(self, url: str) -> tuple[str, str, bool]:
        """Returns (final_url, html, used_browser)."""
        if not self.allowed(url):
            raise Skip("robots.txt disallows the page")
        r = self._get(url)
        if r.status_code in (401, 403, 429) or CHALLENGE.search(r.text[:20000]):
            raise Skip(f"site refused (HTTP {r.status_code} or bot check)")
        if r.status_code >= 400:
            raise Skip(f"HTTP {r.status_code}")
        final, html = str(r.url), r.text
        if words(html) >= self.cfg.min_static_words:
            return final, html, False
        return *self.render(final), True

    def render(self, url: str) -> tuple[str, str]:
        from playwright.sync_api import Error, sync_playwright
        err = ""
        for attempt in range(2):
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(executable_path=self.cfg.browser_path)
                    try:
                        pg = browser.new_page()
                        resp = pg.goto(url, wait_until="domcontentloaded", timeout=30000)
                        try:
                            pg.wait_for_load_state("networkidle", timeout=10000)
                        except Error:
                            pass
                        for _ in range(6):   # sections that load only when scrolled to
                            pg.mouse.wheel(0, 2500)
                            pg.wait_for_timeout(500)
                        html, final = pg.content(), pg.url
                        if (resp and resp.status in (401, 403, 429)) or CHALLENGE.search(html[:20000]):
                            raise Skip("site refused the browser (bot check)")
                        return final, html
                    finally:
                        browser.close()
            except Error as e:
                err = str(e).splitlines()[0][:120]
        raise Skip(f"browser failed: {err}")


def words(html: str) -> int:
    return sum(len(b.split()) for b in page_blocks(html))


def about_url(base: str, html: str) -> str | None:
    best = []
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        url = urljoin(base, a["href"]).split("#")[0]
        if host(url) != host(base):
            continue
        path, label = urlparse(url).path.lower(), a.get_text(" ", strip=True).lower()
        if re.search(r"/(about|about-us|aboutus|our-story|our_story)/?$", path):
            best.append((0, len(path), url))
        elif re.search(r"about[-_]?us|our[-_]story|/about", path) or re.fullmatch(r"(about( us)?|our story)", label):
            best.append((1, len(path), url))
    return min(best)[2] if best else None
