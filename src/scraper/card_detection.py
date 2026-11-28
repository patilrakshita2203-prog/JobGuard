"""
Helpers shared by both portal scrapers.

find_cards() locates listings by their detail links instead of CSS class names.
Class names change whenever a site redesigns; the URL pattern for a job detail
page rarely does. Ads have no such link, so they are left out automatically.

detect_block() recognises captcha, access-denied and login-wall pages so the
dashboard can say what happened instead of showing an empty table.
"""

import re
from urllib.parse import urlsplit
from bs4 import BeautifulSoup

MAX_CARD_TEXT = 2500   # a node larger than this is the whole page, not one card


def norm_href(href: str) -> str:
    return (urlsplit(href).path or href).rstrip("/").lower()


def _detail_hrefs(node, link_pattern) -> set:
    return {norm_href(a["href"]) for a in node.find_all("a", href=link_pattern)}


def card_for(anchor, link_pattern):
    """Walk up from a job link to the largest element that still holds only that one listing."""
    node = anchor
    while node.parent is not None and getattr(node.parent, "name", None) not in (None, "[document]", "html", "body"):
        parent = node.parent
        if len(_detail_hrefs(parent, link_pattern)) > 1 or len(parent.get_text(" ", strip=True)) > MAX_CARD_TEXT:
            break
        node = parent
    return node


def find_cards(soup, link_pattern, class_selectors=()) -> list:
    """Return one element per listing.

    Primary: find the detail links and walk up to the card boundary.
    Fallback: use class selectors only if no detail links are present.
    """
    cards, seen = [], set()
    for anchor in soup.find_all("a", href=link_pattern):
        key = norm_href(anchor["href"])
        if key not in seen:
            seen.add(key)
            cards.append(card_for(anchor, link_pattern))
    if cards:
        return cards

    for selector in class_selectors:
        found = [c for c in soup.select(selector) if len(c.get_text(strip=True)) > 30]
        if found:  # keep outermost elements only (no nested duplicates)
            return [c for c in found if not any(p is o for o in found for p in c.parents)]
    return []


_BLOCK_SIGNS = [
    (re.compile(r"captcha|are you (a )?(robot|human)|verify (that )?you are (a )?human|human verification", re.I),
     "a human-verification (captcha) page"),
    (re.compile(r"access denied|request blocked|unusual traffic|temporarily blocked", re.I),
     "an access-denied page"),
    (re.compile(r"just a moment|checking your browser|attention required", re.I),
     "a browser-check page"),
    (re.compile(r"(log ?in|sign ?in|register) (to|and) (continue|view|apply|unlock)", re.I),
     "a login prompt"),
]


def detect_block(html: str) -> str:
    """Return a description of the block page, or '' if it looks like a normal page.

    Only visible text is searched: script tags often mention 'captcha' on normal pages too.
    """
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)[:6000]
    for pattern, description in _BLOCK_SIGNS:
        if pattern.search(text):
            return description
    return ""
