"""
STAGE 1 - BUILD THE CORPUS
A polite, resumable scraper for open Indian tax law.

DESIGN RULES (these are not optional, they are why this script is safe to run):
  1. robots.txt is checked and obeyed. Disallowed paths are skipped, not fetched.
  2. Every response is cached to raw/. A URL is fetched AT MOST ONCE, ever.
     Re-running this script costs the government server zero requests.
  3. One request every DELAY seconds. No threads. No concurrency.
  4. A real User-Agent with your email. Put your actual email in it.
  5. Fully resumable. Ctrl-C any time, run again, it picks up where it stopped.

LEGAL: Section 52(1)(q) of the Indian Copyright Act permits reproduction of
Acts, rules, orders and judgments. Stick to government sources only.
Do NOT point this at Indian Kanoon / Taxmann / ClearTax - private terms apply
and their headnotes are copyrighted. I am not a lawyer; check before you publish.

USAGE
  pip install requests beautifulsoup4 lxml pypdf

  python scrape_tax.py probe                 <- START HERE. Fetches ONE page,
                                                shows robots.txt, shows what the
                                                HTML looks like. Costs 1 request.
  python scrape_tax.py crawl                 <- the real harvest
  python scrape_tax.py build                 <- turn raw/ into corpus.jsonl + stats

Selectors break. Sites change. `probe` is how you fix it yourself.
"""

import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.parse as up
import urllib.robotparser as rp

import requests
from bs4 import BeautifulSoup

# =====================================================================
# CONFIG - EDIT THIS
# =====================================================================
CONTACT = "your.email@example.com"          # <<< PUT YOUR REAL EMAIL HERE
UA = f"IndianTaxCorpusBot/0.1 (research; contact: {CONTACT})"

DELAY       = 2.0        # seconds between requests. Do not lower this.
TIMEOUT     = 30
MAX_PAGES   = 3000       # safety brake
RAW_DIR     = "raw"
OUT_JSONL   = "corpus.jsonl"
OUT_TXT     = "corpus.txt"

# Only these hosts, and only these path prefixes, will ever be fetched.
ALLOWED = {
    "www.indiacode.nic.in":       ["/handle/", "/show-data", "/bitstream/"],
    "incometaxindia.gov.in":      ["/pages/acts", "/pages/rules", "/communications", "/Pages"],
    "www.incometaxindia.gov.in":  ["/pages/acts", "/pages/rules", "/communications", "/Pages"],
    "cbic.gov.in":                ["/entities/gst", "/htdocs-cbec"],
    "www.cbic.gov.in":            ["/entities/gst", "/htdocs-cbec"],
}

# Where the crawl starts. Add more as you find them via `probe`.
SEEDS = [
    # India Code: the Income-tax Act, 1961 (handle may change - verify with probe)
    "https://www.indiacode.nic.in/handle/123456789/2435",
    # India Code: browse all central acts by year (find GST/Finance Acts here)
    "https://www.indiacode.nic.in/browse?type=actyear",
    # Income Tax Department: acts landing page
    "https://incometaxindia.gov.in/pages/acts/income-tax-act.aspx",
]

os.makedirs(RAW_DIR, exist_ok=True)
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})
_robots: dict[str, rp.RobotFileParser | None] = {}
_last_hit = 0.0


# =====================================================================
# POLITENESS
# =====================================================================
def robots_ok(url: str) -> bool:
    host = up.urlparse(url).netloc
    if host not in _robots:
        r = rp.RobotFileParser()
        r.set_url(f"https://{host}/robots.txt")
        try:
            r.read()
            _robots[host] = r
            print(f"  [robots] loaded for {host}")
        except Exception as e:
            _robots[host] = None
            print(f"  [robots] could not read for {host} ({e}) - treating as DISALLOWED")
    r = _robots[host]
    if r is None:
        return False                      # fail CLOSED, never open
    return r.can_fetch(UA, url)


def in_scope(url: str) -> bool:
    p = up.urlparse(url)
    if p.scheme not in ("http", "https"):
        return False
    prefixes = ALLOWED.get(p.netloc)
    if prefixes is None:
        return False
    return any(p.path.startswith(x) for x in prefixes)


def cache_path(url: str) -> str:
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    return os.path.join(RAW_DIR, f"{h}.json")


def fetch(url: str) -> dict | None:
    """Fetch once, cache forever. Returns {'url','status','ctype','body'} or None."""
    global _last_hit
    path = cache_path(url)
    if os.path.exists(path):                      # <-- the whole point
        with open(path) as f:
            return json.load(f)

    if not in_scope(url):
        return None
    if not robots_ok(url):
        print(f"  [robots] DISALLOWED, skipping: {url}")
        return None

    wait = DELAY - (time.time() - _last_hit)
    if wait > 0:
        time.sleep(wait)

    for attempt in range(3):
        try:
            r = SESSION.get(url, timeout=TIMEOUT)
            _last_hit = time.time()
            ctype = r.headers.get("content-type", "")
            body = r.text if "pdf" not in ctype else ""
            rec = {"url": url, "status": r.status_code, "ctype": ctype, "body": body}
            if "pdf" in ctype:                     # store PDFs as real files
                pdf_path = path.replace(".json", ".pdf")
                with open(pdf_path, "wb") as f:
                    f.write(r.content)
                rec["pdf"] = pdf_path
            with open(path, "w") as f:
                json.dump(rec, f)
            return rec
        except Exception as e:
            wait = 4 * (attempt + 1)
            print(f"  [retry {attempt+1}/3 in {wait}s] {e}")
            time.sleep(wait)
    return None


# =====================================================================
# EXTRACTION
# =====================================================================
BOILER = re.compile(
    r"(site (is )?designed|national informatics centre|last updated|skip to main"
    r"|screen reader|accessibility|hyperlink policy|copyright policy|visitor"
    r"|terms and conditions|privacy policy|help|feedback|sitemap)", re.I)


def extract_text(soup: BeautifulSoup) -> str:
    for t in soup(["script", "style", "nav", "header", "footer", "noscript", "form"]):
        t.decompose()
    # take the densest block of text on the page
    best, best_len = soup.body or soup, 0
    for tag in (soup.body or soup).find_all(["div", "article", "main", "section", "td"]):
        txt = tag.get_text(" ", strip=True)
        if len(txt) > best_len:
            best, best_len = tag, len(txt)
    lines = []
    for line in best.get_text("\n", strip=True).splitlines():
        line = html.unescape(line).strip()
        if len(line) < 3 or BOILER.search(line):
            continue
        lines.append(line)
    return "\n".join(lines)


SECTION_RE = re.compile(r"^\s*(?:Section\s+)?(\d+[A-Z]{0,3})\.\s*(.+)", re.I)


def parse_section(text: str) -> tuple[str | None, str | None]:
    """Try to pull out 'Section 80C. Deduction in respect of ...'."""
    for line in text.splitlines()[:6]:
        m = SECTION_RE.match(line)
        if m:
            return m.group(1), m.group(2)[:150]
    return None, None


def links_from(url: str, soup: BeautifulSoup) -> list[str]:
    out = []
    for a in soup.find_all("a", href=True):
        u = up.urljoin(url, a["href"]).split("#")[0]
        if in_scope(u):
            out.append(u)
    return out


# =====================================================================
# COMMANDS
# =====================================================================
def cmd_probe():
    """Fetch ONE page. Show robots. Show what we got. Costs 1 request."""
    url = SEEDS[0] if len(sys.argv) < 3 else sys.argv[2]
    print(f"PROBING: {url}\n")
    print(f"in_scope   : {in_scope(url)}")
    print(f"robots_ok  : {robots_ok(url)}")
    if not (in_scope(url) and robots_ok(url)):
        print("\nBlocked. Either add the host to ALLOWED, or robots.txt says no.")
        return
    rec = fetch(url)
    if not rec:
        print("fetch failed")
        return
    print(f"status     : {rec['status']}")
    print(f"content    : {rec['ctype']}")
    print(f"bytes      : {len(rec['body']):,}")

    soup = BeautifulSoup(rec["body"], "lxml")
    text = extract_text(soup)
    sec, title = parse_section(text)

    print(f"\n--- extracted text ({len(text):,} chars) - first 1200 ---")
    print(text[:1200])
    print("--- end ---")
    print(f"\nparsed section : {sec}")
    print(f"parsed title   : {title}")

    links = links_from(url, soup)
    print(f"\nin-scope links found: {len(links)}")
    for link in links[:15]:
        print("   ", link)

    print("\nWHAT TO DO NOW:")
    print(" - if the text above is navigation junk, tune extract_text() / BOILER")
    print(" - if 0 links, the page is JS-rendered: find the underlying data URL in")
    print("   your browser's Network tab, and use that as a seed instead")
    print(" - when the text looks like real law, run:  python scrape_tax.py crawl")


def cmd_crawl():
    seen, queue, pages = set(), list(SEEDS), 0
    print(f"crawling. delay={DELAY}s, max={MAX_PAGES}. Ctrl-C is safe - cache persists.\n")
    while queue and pages < MAX_PAGES:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)

        cached = os.path.exists(cache_path(url))
        rec = fetch(url)
        if not rec or rec["status"] != 200:
            continue
        pages += 1

        if "html" in rec["ctype"]:
            soup = BeautifulSoup(rec["body"], "lxml")
            for link in links_from(url, soup):
                if link not in seen:
                    queue.append(link)
            n = len(extract_text(soup))
        else:
            n = 0

        tag = "cache" if cached else " GET "
        print(f"[{pages:4d}] [{tag}] {n:6,} chars | queue {len(queue):4d} | {url[:80]}")

    print(f"\ndone. {pages} pages. raw responses in {RAW_DIR}/")
    print("next:  python scrape_tax.py build")


def cmd_build():
    """Turn raw/ into a clean corpus + honest statistics."""
    docs, seen_hashes = [], set()
    for f in os.listdir(RAW_DIR):
        if not f.endswith(".json"):
            continue
        with open(os.path.join(RAW_DIR, f)) as fh:
            rec = json.load(fh)
        if rec["status"] != 200:
            continue

        if "pdf" in rec:
            try:
                from pypdf import PdfReader
                text = "\n".join((p.extract_text() or "") for p in PdfReader(rec["pdf"]).pages)
            except Exception:
                continue
        elif "html" in rec["ctype"]:
            text = extract_text(BeautifulSoup(rec["body"], "lxml"))
        else:
            continue

        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) < 400:                       # too short to be law
            continue
        h = hashlib.md5(text.encode()).hexdigest()
        if h in seen_hashes:                      # exact duplicate page
            continue
        seen_hashes.add(h)

        sec, title = parse_section(text)
        docs.append({"url": rec["url"], "section": sec, "title": title, "text": text})

    with open(OUT_JSONL, "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(OUT_TXT, "w") as f:
        for d in docs:
            f.write(d["text"] + "\n\n<|endofdoc|>\n\n")

    chars = sum(len(d["text"]) for d in docs)
    tokens = chars / 4                            # rough English estimate
    print(f"documents        : {len(docs):,}")
    print(f"with section no. : {sum(1 for d in docs if d['section']):,}")
    print(f"characters       : {chars:,}")
    print(f"~tokens          : {tokens/1e6:.1f}M")
    print(f"\nwrote {OUT_JSONL} and {OUT_TXT}")
    print("\nREALITY CHECK")
    print("  a 20M-param model needs roughly 300-500M tokens to learn fluent English.")
    if tokens < 50e6:
        need = 400e6 / max(tokens, 1)
        print(f"  you have ~{tokens/1e6:.1f}M. that is ~{need:.0f}x short.")
        print("  this corpus is your DOMAIN half. it cannot teach English on its own.")
        print("  next stage: mix it with a general English corpus, upweighted 3-5x.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if CONTACT == "your.email@example.com":
        print("STOP: put your real email in CONTACT at the top of this file first.")
        print("Anonymous bots hammering a .gov.in server is how IPs get banned.")
        sys.exit(1)
    {"probe": cmd_probe, "crawl": cmd_crawl, "build": cmd_build}[cmd]()
