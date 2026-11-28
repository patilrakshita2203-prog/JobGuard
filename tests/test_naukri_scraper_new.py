"""
Tests for the new Naukri page parser and the restructured NaukriScraper.
Mirrors the structure of test_internshala_scraper.py.
"""

import pytest
from src.scraper.naukri_page_parsing import parse_listing_page

CLASSIC = """
<div id="list">
  <article class="jobTuple">
    <div class="jobContainer">
      <a class="title" href="/job-listings-python-developer-acme-bangalore-5-10-years-1234567">Python Developer</a>
      <a class="comp-name">Acme Pvt Ltd</a>
      <span class="locWdth">Bangalore</span>
      <span class="">3-6 Lacs PA</span>
    </div>
  </article>
  <div class="srp-jobtuple-wrapper">
    <a class="title" href="/job-listings-data-analyst-foo-remote-0-2-years-7654321">Data Analyst</a>
    <span class="comp-name">Foo Corp</span>
    <span class="locWdth">Work from home</span>
    <span>2.5-4 Lacs PA</span>
    <span>0-2 years</span>
  </div>
  <div class="srp-jobtuple-wrapper">
    <div>Upload Your Resume to get hired</div>
  </div>
</div>
"""

RENAMED = """
<main>
  <div class="x1">
    <a href="/job-listings-java-dev-at-bar-bangalore-123">Java Developer</a>
    <div class="c">Bar Technologies</div>
    <div class="l">Hyderabad</div>
    <div class="s">8-14 Lacs PA</div>
  </div>
  <div class="x2">
    <a href="/job-listings-ml-engineer-at-zed-999">ML Engineer</a>
    <div>Zed Labs</div>
    <div>Bengaluru</div>
    <div>Not Disclosed</div>
    <a href="/job-listings-ml-engineer-at-zed-999">View</a>
  </div>
  <div class="ad"><strong>Sponsored</strong> Register now to unlock your profile.</div>
</main>
"""


def test_classic_layout_titles_salaries_locations():
    jobs = parse_listing_page(CLASSIC)
    assert [j["title"] for j in jobs] == ["Python Developer", "Data Analyst"]
    assert jobs[0]["salary_range"] == "3-6 Lacs PA"
    assert jobs[0]["company"] == "Acme Pvt Ltd"
    assert jobs[0]["location"] == "Bangalore"
    assert jobs[1]["salary_range"] == "2.5-4 Lacs PA"
    assert jobs[1]["location"] == "Work from home"
    assert jobs[1]["experience"] == "0-2 years"


def test_renamed_classes_found_by_job_link():
    jobs = parse_listing_page(RENAMED)
    assert [j["title"] for j in jobs] == ["Java Developer", "ML Engineer"]
    assert jobs[0]["company"] == "Bar Technologies"
    assert jobs[0]["salary_range"] == "8-14 Lacs PA"


def test_ads_without_job_link_are_excluded():
    assert all("Sponsored" not in j["title"] for j in parse_listing_page(RENAMED))


def test_same_listing_linked_twice_returned_once():
    assert sum(j["title"] == "ML Engineer" for j in parse_listing_page(RENAMED)) == 1


def test_max_jobs_limit_respected():
    assert len(parse_listing_page(CLASSIC, max_jobs=1)) == 1


@pytest.mark.parametrize("html", ["", "<html><body>Access denied</body></html>", None])
def test_pages_without_listings_give_empty_list(html):
    assert parse_listing_page(html) == []


# ─── NaukriScraper with a fake browser ───────────────────────────────────────

selenium = pytest.importorskip("selenium")


def _make_scraper(monkeypatch, pages, tmp_path):
    import src.scraper.job_scraper as js

    state = {"visited": [], "quit": 0}

    class FakeDriver:
        page_source = ""
        def get(self, url):
            state["visited"].append(url)
            self.page_source = pages.get(url, "<html></html>")
        def find_elements(self, by, xpath):
            return []   # no Selenium cards; forces backup to page-source method
        def execute_script(self, *a, **k): return None
        def save_screenshot(self, path): open(path, "wb").write(b"png")
        def quit(self): state["quit"] += 1
        def find_element(self, *a, **k): raise Exception("no element in fake")

    class FakeService:
        def install(self): return "chromedriver"

    monkeypatch.setattr(js.webdriver, "Chrome", lambda **k: FakeDriver())
    monkeypatch.setattr(js, "ChromeDriverManager", FakeService)
    monkeypatch.setattr(js.time, "sleep", lambda s: None)
    monkeypatch.chdir(tmp_path)
    scraper = js.NaukriScraper()
    scraper.wait_seconds = 0
    return scraper, state


def test_backup_parser_used_when_no_selenium_cards(monkeypatch, tmp_path):
    url = "https://www.naukri.com/python-developer-jobs?k=python developer"
    scraper, state = _make_scraper(monkeypatch, {url: RENAMED}, tmp_path)
    jobs = scraper.search_jobs("python developer", max_jobs=10)
    assert [j.title for j in jobs] == ["Java Developer", "ML Engineer"]
    assert "job links" in scraper.last_info
    assert state["quit"] == 1


def test_fallback_to_next_url_when_first_empty(monkeypatch, tmp_path):
    url2 = "https://www.naukri.com/python-developer-jobs"
    scraper, state = _make_scraper(monkeypatch, {url2: CLASSIC}, tmp_path)
    jobs = scraper.search_jobs("python developer")
    assert [j.title for j in jobs] == ["Python Developer", "Data Analyst"]
    assert len(state["visited"]) == 2


def test_general_list_fallback_says_so(monkeypatch, tmp_path):
    scraper, _ = _make_scraper(monkeypatch, {"https://www.naukri.com/jobs-in-india": CLASSIC}, tmp_path)
    scraper.search_jobs("zzz unknown role")
    assert "general jobs list" in scraper.last_info


def test_no_listings_anywhere_explains_and_saves_debug(monkeypatch, tmp_path):
    scraper, state = _make_scraper(monkeypatch, {}, tmp_path)
    assert scraper.search_jobs("python") == []
    assert "No listings were recognised" in scraper.last_info
    assert (tmp_path / "debug_naukri.html").exists()
    assert (tmp_path / "debug_naukri.png").exists()
    assert state["quit"] == 1 and len(state["visited"]) == 3


def test_captcha_page_is_named_in_message(monkeypatch, tmp_path):
    import src.scraper.job_scraper as js
    state = {"quit": 0}

    class FakeDriver2:
        page_source = "<html><body>Please verify that you are a human. Click to continue.</body></html>"
        def get(self, url): pass
        def find_elements(self, *a, **k): return []
        def execute_script(self, *a, **k): return None
        def save_screenshot(self, path): open(path, "wb").write(b"png")
        def quit(self): state["quit"] += 1
        def find_element(self, *a, **k): raise Exception()

    monkeypatch.setattr(js.webdriver, "Chrome", lambda **k: FakeDriver2())
    monkeypatch.setattr(js, "ChromeDriverManager", type("S", (), {"install": lambda s: "cd"})())
    monkeypatch.setattr(js.time, "sleep", lambda s: None)
    monkeypatch.chdir(tmp_path)
    scraper = js.NaukriScraper(); scraper.wait_seconds = 0
    scraper.search_jobs("python")
    assert "human-verification" in scraper.last_info


def test_chrome_closed_even_on_exception(monkeypatch, tmp_path):
    import src.scraper.job_scraper as js
    state = {"quit": 0}

    class Broken:
        page_source = ""
        def get(self, url): raise RuntimeError("network failure")
        def quit(self): state["quit"] += 1

    monkeypatch.setattr(js.webdriver, "Chrome", lambda **k: Broken())
    monkeypatch.setattr(js, "ChromeDriverManager", type("S", (), {"install": lambda s: "cd"})())
    monkeypatch.setattr(js.time, "sleep", lambda s: None)
    scraper = js.NaukriScraper()
    with pytest.raises(RuntimeError):
        scraper.search_jobs("python")
    assert state["quit"] == 1


def test_candidate_urls_contain_the_keyword():
    from src.scraper.job_scraper import NaukriScraper
    urls = NaukriScraper.candidate_urls("data analyst")
    assert "data" in urls[0] and "data" in urls[1]
    assert urls[2] == "https://www.naukri.com/jobs-in-india"
    assert NaukriScraper.candidate_urls("")[2] == "https://www.naukri.com/jobs-in-india"
