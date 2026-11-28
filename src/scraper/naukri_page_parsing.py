"""
Read a Naukri search results page from its HTML.

Used as a backup when the Selenium card-by-card reader finds nothing (e.g. the
page is rendered differently). Listings are found by their /job-listings- links,
which also excludes ads and resume-upload prompts.
"""

import re
from typing import Dict, List, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

try:
    from src.scraper.card_detection import find_cards
    from src.scraper.naukri_parsing import NOT_DISCLOSED, extract_experience, extract_salary, match_salary, match_experience
except ImportError:  # running this file directly
    from card_detection import find_cards
    from naukri_parsing import NOT_DISCLOSED, extract_experience, extract_salary, match_salary, match_experience

BASE_URL = "https://www.naukri.com"
JOB_LINK = re.compile(r"/job-listings-", re.I)

_CLASS_SELECTORS = [
    "div.srp-jobtuple-wrapper", "div[class*='srp-jobtuple']",
    "div.cust-job-tuple",       "div[class*='cust-job-tuple']",
    "div[class*='jobTuple']",   "article[class*='jobTuple']",
]
_TITLE_SEL    = ["a.title", ".title", "h2 a", "h2", "[class*='title']"]
_COMPANY_SEL  = ["a.comp-name", ".comp-name", ".companyInfo a", "[class*='comp-name']"]
_LOCATION_SEL = [".locWdth", ".loc-wrap", "[class*='locWdth']", "[class*='location']"]
_AD_WORDS     = re.compile(r"sponsored|promoted|upload your resume|create (a )?free profile|register now", re.I)


def _clean(text) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _first(card, selectors, max_len=140) -> str:
    for sel in selectors:
        try:
            el = card.select_one(sel)
        except Exception:
            continue
        if el is None:
            continue
        t = _clean(el.get_text(" "))
        if 2 <= len(t) <= max_len:
            return t
    return ""


def parse_card(card) -> Optional[Dict]:
    lines = [l for l in (_clean(x) for x in card.get_text("\n").split("\n")) if l]
    if not lines:
        return None

    anchor = card.find("a", href=JOB_LINK)
    text = "\n".join(lines)
    if anchor is None and _AD_WORDS.search(text):
        return None

    title = _first(card, _TITLE_SEL)
    if not title and anchor is not None:
        c = _clean(anchor.get_text(" "))
        title = c if 3 <= len(c) <= 140 else ""
    if not title:
        title = lines[0][:140]
    if len(title) < 3:
        return None

    company = _first(card, _COMPANY_SEL, 90)
    if not company:
        try:
            after = lines[lines.index(title) + 1]
        except (ValueError, IndexError):
            after = lines[1] if len(lines) > 1 else ""
        company = after if len(after) <= 90 and not match_salary(after) and not match_experience(after) else ""

    location = _first(card, _LOCATION_SEL, 120)
    if not location and ("work from home" in text.lower() or "remote" in text.lower()):
        location = "Remote"

    card_html = str(card)
    return {
        "title": title, "company": company, "location": location,
        "salary_range": extract_salary(card_html, text) or NOT_DISCLOSED,
        "experience": extract_experience(card_html, text),
        "description": text,
        "url": urljoin(BASE_URL, anchor["href"]) if anchor else "",
    }


def parse_listing_page(html: str, max_jobs: int = 10) -> List[Dict]:
    soup = BeautifulSoup(html or "", "html.parser")
    jobs, seen = [], set()
    for card in find_cards(soup, JOB_LINK, _CLASS_SELECTORS):
        item = parse_card(card)
        if item is None:
            continue
        key = (item["title"].lower(), item["company"].lower())
        if key in seen:
            continue
        seen.add(key)
        jobs.append(item)
        if len(jobs) >= max_jobs:
            break
    return jobs
