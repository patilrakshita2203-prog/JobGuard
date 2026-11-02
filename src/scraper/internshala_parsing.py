"""
Read an Internshala listings page (works on the page HTML, so it needs no browser to test).

Listings are found by their detail links (".../job/detail/..." or ".../internship/detail/...")
instead of by CSS class names. Class names change whenever the site is redesigned; the
detail-link pattern is part of the site's URLs and rarely does. Advertisements and course
promotions have no detail link, so they are left out automatically.
"""

import re
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

try:
    from src.scraper.naukri_parsing import NOT_DISCLOSED, match_experience, match_salary
except ImportError:  # running a file in src/scraper directly
    from naukri_parsing import NOT_DISCLOSED, match_experience, match_salary

BASE_URL = "https://internshala.com"
DETAIL_HREF = re.compile(r"/(?:jobs?|internships?)/detail/", re.I)

_MAX_CARD_TEXT = 2500          # a "card" larger than this is really the whole page
_AD_WORDS = re.compile(r"enrol|coupon|certification|career guide|sign up now|register now", re.I)
_UNPAID = re.compile(r"\b(unpaid|performance[- ]based)\b", re.I)

# Only used when a page has no detail links at all.
_CLASS_SELECTORS = [
    "div.individual_internship",
    "div[class*='individual_internship']",
    "div[class*='individual']",
    "div[class*='job-card']",
]

_TITLE_SELECTORS = ["h3.job-internship-name", ".job-internship-name", "a.job-title-href", ".job-title-href",
                    "h3", "h2", "[class*='job-title']"]
_COMPANY_SELECTORS = ["p.company-name", ".company-name", ".company_name", "a.link_display_like_text"]
_LOCATION_SELECTORS = [".locations", ".location_link", "[class*='location']"]
_SALARY_SELECTORS = [".stipend", ".salary", "[class*='stipend']", "[class*='salary']", ".desktop", ".ctc"]


def _clean(text) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _norm_href(href: str) -> str:
    return (urlsplit(href).path or href).rstrip("/").lower()


def _detail_hrefs(node) -> set:
    return {_norm_href(a["href"]) for a in node.find_all("a", href=DETAIL_HREF)}


def _card_for(anchor):
    """Climb from a detail link to the largest element that still holds only that one listing."""
    node = anchor
    while node.parent is not None and getattr(node.parent, "name", None) not in (None, "[document]", "html", "body"):
        parent = node.parent
        if len(_detail_hrefs(parent)) > 1 or len(parent.get_text(" ", strip=True)) > _MAX_CARD_TEXT:
            break
        node = parent
    return node


def find_cards(soup) -> list:
    cards, seen = [], set()
    for anchor in soup.find_all("a", href=DETAIL_HREF):
        key = _norm_href(anchor["href"])
        if key not in seen:
            seen.add(key)
            cards.append(_card_for(anchor))
    if cards:
        return cards

    for selector in _CLASS_SELECTORS:
        found = [c for c in soup.select(selector) if len(c.get_text(strip=True)) > 30]
        if found:  # keep the outermost elements only
            return [c for c in found if not any(p is o for o in found for p in c.parents)]
    return []


def _first_text(card, selectors, max_len=140, avoid: str = "") -> str:
    for selector in selectors:
        try:
            element = card.select_one(selector)
        except Exception:  # an odd selector must never stop a scan
            continue
        if element is None:
            continue
        text = _clean(element.get_text(" "))
        if 2 <= len(text) <= max_len and not (avoid and avoid in text and len(text) > len(avoid) + 3):
            return text
    return ""


def _location(card, text_lower: str) -> str:
    for selector in _LOCATION_SELECTORS:
        element = card.select_one(selector)
        if element is not None:
            value = _clean(element.get_text(", ", strip=True)).replace(" ,", ",")
            if 2 <= len(value) <= 120:
                return value
    if "work from home" in text_lower or "remote" in text_lower:
        return "Remote"
    return ""


def _salary(card, lines) -> str:
    for selector in _SALARY_SELECTORS:
        element = card.select_one(selector)
        if element is not None:
            value = _clean(element.get_text(" "))
            found = match_salary(value)
            if found and found != NOT_DISCLOSED:
                return found
            if _UNPAID.search(value):
                return _UNPAID.search(value).group(1).title()
    for line in lines:
        found = match_salary(line)
        if found and found != NOT_DISCLOSED:
            return found
        if _UNPAID.search(line):
            return _UNPAID.search(line).group(1).title()
    return NOT_DISCLOSED


def parse_card(card) -> Optional[Dict]:
    lines = [l for l in (_clean(x) for x in card.get_text("\n").split("\n")) if l]
    if not lines:
        return None

    anchor = card.find("a", href=DETAIL_HREF)
    text = "\n".join(lines)
    if anchor is None and _AD_WORDS.search(text):
        return None  # a course or coupon promotion, not a listing

    title = _first_text(card, _TITLE_SELECTORS)
    if not title and anchor is not None:
        candidate = _clean(anchor.get_text(" "))
        title = candidate if 3 <= len(candidate) <= 140 else ""
    if not title:
        title = lines[0][:140]
    if len(title) < 3:
        return None

    company = _first_text(card, _COMPANY_SELECTORS, max_len=90)
    if not company:
        company = _first_text(card, ["[class*='company']"], max_len=90, avoid=title)
    if not company:  # layout unknown: the line after the title is usually the company
        try:
            after = lines[lines.index(title) + 1]
        except (ValueError, IndexError):
            after = lines[1] if len(lines) > 1 else ""
        company = after if len(after) <= 90 and not match_salary(after) and not match_experience(after) else ""

    return {
        "title": title,
        "company": company,
        "location": _location(card, text.lower()),
        "salary_range": _salary(card, lines),
        "experience": match_experience(text) or "",
        "description": text,
        "url": urljoin(BASE_URL, anchor["href"]) if anchor is not None else "",
    }


def parse_listing_page(html: str, max_jobs: int = 10) -> List[Dict]:
    """Return up to max_jobs listings found in the page HTML (an empty list if there are none)."""
    soup = BeautifulSoup(html or "", "html.parser")
    jobs, seen = [], set()
    for card in find_cards(soup):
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
