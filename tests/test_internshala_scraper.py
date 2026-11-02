"""Internshala listing detection, tested on page HTML and with a fake browser (no Chrome, no network)."""

import os

import pytest

from src.scraper.internshala_parsing import parse_listing_page

# Layout 1: the classic markup, with the usual class names
CLASSIC = """
<div class="container" id="list">
  <div class="container-fluid individual_internship visibilityTrackerItem" internshipid="1">
    <div class="internship_meta"><div class="company">
      <div class="heading_4_5 profile"><h3 class="job-internship-name">
        <a class="job-title-href" href="/job/detail/python-developer-at-acme1234">Python Developer</a></h3></div>
      <p class="company-name">Acme Pvt Ltd</p></div>
      <div class="detail-row-1">
        <div class="row-1-item locations"><i class="ic-16-map-pin"></i><span><a>Bangalore</a></span><span><a>Pune</a></span></div>
        <div class="row-1-item"><i class="ic-16-money"></i><span class="desktop">&#8377; 4,00,000 - 6,00,000 /year</span></div>
        <div class="row-1-item"><span>0-1 years</span></div>
      </div></div>
  </div>
  <div class="container-fluid individual_internship" internshipid="2">
    <h3 class="job-internship-name"><a href="/job/detail/data-analyst-at-foo9876">Data Analyst</a></h3>
    <p class="company-name">Foo Corp</p>
    <div class="row-1-item locations"><span><a>Work from home</a></span></div>
    <span class="stipend">&#8377; 20,000 - 30,000 /month</span>
  </div>
</div>
"""

# Layout 2: every class name is different. Only the job links give the listings away.
RENAMED = """
<main>
  <div class="ad-card"><b>Get Internship Certification</b><p>By enrolling in this course use coupon SAVE50</p></div>
  <section class="x1">
    <a href="https://internshala.com/job/detail/data-analyst-at-foo456?utm=1"><div class="t">Data Analyst</div></a>
    <div class="c">Foo Corp</div><div class="l">Remote</div><div class="s">&#8377; 20,000 - 30,000 /month</div>
  </section>
  <section class="x2">
    <a href="/job/detail/java-developer-at-bar789">Java Developer</a>
    <div>Bar Technologies</div><div>Hyderabad</div><div>Unpaid</div>
    <a href="/job/detail/java-developer-at-bar789">View details</a>
  </section>
</main>
"""

# A page that holds one single listing inside a big wrapper
SINGLE = '<div class="page"><div class="wrap"><a href="/internship/detail/ml-intern-at-z1">ML Intern</a><p>Zed Labs</p></div></div>'

LOGIN_WALL = "<html><body><div class='modal show'>Sign up now to unlock</div><div class='ad'>Get Internship Guide, use coupon</div></body></html>"


def test_classic_layout_is_read_completely():
    jobs = parse_listing_page(CLASSIC)
    assert [j["title"] for j in jobs] == ["Python Developer", "Data Analyst"]
    first = jobs[0]
    assert first["company"] == "Acme Pvt Ltd"
    assert first["location"] == "Bangalore, Pune"
    assert first["salary_range"] == "₹ 4,00,000 - 6,00,000 /year"
    assert first["experience"] == "0-1 years"
    assert first["url"] == "https://internshala.com/job/detail/python-developer-at-acme1234"
    assert jobs[1]["location"] == "Work from home" and jobs[1]["salary_range"] == "₹ 20,000 - 30,000 /month"


def test_listings_are_found_even_when_every_class_name_changed():
    """The case that made the old scraper return nothing: it only knew one exact class name."""
    jobs = parse_listing_page(RENAMED)
    assert [j["title"] for j in jobs] == ["Data Analyst", "Java Developer"]
    assert jobs[0]["company"] == "Foo Corp" and jobs[0]["location"] == "Remote"
    assert jobs[0]["salary_range"] == "₹ 20,000 - 30,000 /month"
    assert jobs[1]["company"] == "Bar Technologies" and jobs[1]["salary_range"] == "Unpaid"


def test_advertisements_without_a_job_link_are_not_listings():
    assert all("Certification" not in j["title"] for j in parse_listing_page(RENAMED))


def test_the_same_listing_linked_twice_is_returned_once():
    assert sum(j["title"] == "Java Developer" for j in parse_listing_page(RENAMED)) == 1


def test_a_single_listing_is_not_confused_with_the_whole_page():
    jobs = parse_listing_page(SINGLE)
    assert len(jobs) == 1 and jobs[0]["title"] == "ML Intern" and jobs[0]["company"] == "Zed Labs"


def test_limit_is_respected():
    assert len(parse_listing_page(CLASSIC, max_jobs=1)) == 1


@pytest.mark.parametrize("html", ["", LOGIN_WALL, "<html><body>Access denied</body></html>", None])
def test_pages_without_listings_give_an_empty_list(html):
    assert parse_listing_page(html) == []


def test_class_based_fallback_still_works_when_there_are_no_job_links():
    html = '<div class="individual_internship"><h3>Backend Intern</h3><p class="company-name">Qux Ltd</p><p>Mumbai, India, apply now for this role</p></div>'
    jobs = parse_listing_page(html)
    assert jobs and jobs[0]["title"] == "Backend Intern" and jobs[0]["company"] == "Qux Ltd"


# ───────── the scraper itself, with a fake browser
selenium = pytest.importorskip("selenium")


def make_scraper(monkeypatch, pages, tmp_path):
    import src.scraper.internshala_scraper as ish

    state = {"visited": [], "quit": 0}

    class FakeDriver:
        page_source = ""

        def get(self, url):
            state["visited"].append(url)
            self.page_source = pages.get(url, "<html></html>")

        def find_elements(self, *a, **k):
            return [1] if "/detail/" in self.page_source else []

        def find_element(self, *a, **k):
            raise Exception("no body in the fake")

        def execute_script(self, *a, **k): return None
        def save_screenshot(self, path): open(path, "wb").write(b"png")
        def quit(self): state["quit"] += 1

    monkeypatch.setattr(ish.webdriver, "Chrome", lambda **k: FakeDriver())
    monkeypatch.setattr(ish.time, "sleep", lambda s: None)
    monkeypatch.chdir(tmp_path)
    scraper = ish.InternshalaScraper()
    scraper.wait_seconds = 0
    return scraper, state


def test_first_search_page_with_listings_is_used(monkeypatch, tmp_path):
    scraper, state = make_scraper(monkeypatch, {"https://internshala.com/jobs/keywords-python/": CLASSIC}, tmp_path)
    jobs = scraper.search_jobs("python", max_jobs=5)
    assert [j.title for j in jobs] == ["Python Developer", "Data Analyst"]
    assert jobs[0].source_platform == "Internshala" and jobs[0].salary_range.startswith("₹")
    assert state["visited"] == ["https://internshala.com/jobs/keywords-python/"] and state["quit"] == 1
    assert "keywords-python" in scraper.last_info


def test_it_falls_back_to_the_next_page_when_one_has_no_listings(monkeypatch, tmp_path):
    scraper, state = make_scraper(monkeypatch, {"https://internshala.com/jobs/python-jobs/": RENAMED}, tmp_path)
    jobs = scraper.search_jobs("python")
    assert [j.title for j in jobs] == ["Data Analyst", "Java Developer"]
    assert state["visited"] == ["https://internshala.com/jobs/keywords-python/", "https://internshala.com/jobs/python-jobs/"]


def test_general_list_fallback_says_so(monkeypatch, tmp_path):
    scraper, _ = make_scraper(monkeypatch, {"https://internshala.com/jobs/": CLASSIC}, tmp_path)
    scraper.search_jobs("zzz unknown role")
    assert "general jobs list" in scraper.last_info


def test_no_listings_anywhere_explains_itself_and_saves_debug_files(monkeypatch, tmp_path):
    scraper, state = make_scraper(monkeypatch, {}, tmp_path)
    assert scraper.search_jobs("python") == []
    assert "No listings were recognised" in scraper.last_info
    assert (tmp_path / "debug_internshala.html").exists() and (tmp_path / "debug_internshala.png").exists()
    assert state["quit"] == 1 and len(state["visited"]) == 3


def test_keywords_with_spaces_and_symbols_make_valid_urls():
    from src.scraper.internshala_scraper import InternshalaScraper

    urls = InternshalaScraper.candidate_urls("fresher C++ / python")
    assert urls[0] == "https://internshala.com/jobs/keywords-fresher%20C%2B%2B%20/%20python/"
    assert urls[1] == "https://internshala.com/jobs/fresher-c-python-jobs/"
    assert InternshalaScraper.candidate_urls("")[1] == "https://internshala.com/jobs/python-jobs/"


def test_chrome_is_closed_even_if_loading_a_page_fails(monkeypatch, tmp_path):
    scraper, state = make_scraper(monkeypatch, {}, tmp_path)
    import src.scraper.internshala_scraper as ish

    class Broken:
        def get(self, url): raise RuntimeError("net::ERR_CONNECTION_RESET")
        def quit(self): state["quit"] += 1

    monkeypatch.setattr(ish.webdriver, "Chrome", lambda **k: Broken())
    with pytest.raises(RuntimeError):
        scraper.search_jobs("python")
    assert state["quit"] == 1
