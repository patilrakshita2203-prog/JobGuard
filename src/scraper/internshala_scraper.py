import logging
import os
import re
import time
from dataclasses import dataclass, asdict
from urllib.parse import quote

from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait

try:
    from src.scraper.card_detection import detect_block
    from src.scraper.internshala_parsing import parse_listing_page
except ImportError:
    from card_detection import detect_block
    from internshala_parsing import parse_listing_page

logger = logging.getLogger(__name__)

DETAIL_LINK_CSS = "a[href*='/job/detail/'], a[href*='/internship/detail/']"


@dataclass
class JobPosting:
    title: str = ""
    company: str = ""
    location: str = ""
    salary_range: str = ""
    description: str = ""
    requirements: str = ""
    benefits: str = ""
    experience: str = ""
    source_platform: str = ""

    def to_dict(self):
        return asdict(self)

    def combined_text(self):
        return " ".join([
            self.title,
            self.company,
            self.description
        ])


class InternshalaScraper:
    """Reads job listings from Internshala search pages with a real Chrome window."""

    #: short human-readable note about the last scan (shown in the dashboard)
    last_info = ""
    #: seconds to wait for listings to appear on each page
    wait_seconds = 20

    @staticmethod
    def candidate_urls(keyword: str):
        """Search pages to try, best first. The first one that yields listings wins."""
        keyword = (keyword or "").strip() or "python"
        slug = re.sub(r"[^a-z0-9]+", "-", keyword.lower()).strip("-") or "python"
        return [
            f"https://internshala.com/jobs/keywords-{quote(keyword)}/",   # keyword search
            f"https://internshala.com/jobs/{slug}-jobs/",                 # category page
            "https://internshala.com/jobs/",                              # general list
        ]

    def _options(self):
        options = Options()
        options.add_argument("--start-maximized")
        options.add_argument("--lang=en-US")
        options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
        if os.getenv("JOBGUARD_SCRAPER_HEADLESS", "").strip().lower() in {"1", "true", "yes", "on"}:
            options.add_argument("--headless=new")
        return options

    def _wait_for_listings(self, driver):
        try:
            WebDriverWait(driver, self.wait_seconds).until(
                lambda d: d.find_elements(By.CSS_SELECTOR, DETAIL_LINK_CSS)
            )
        except TimeoutException:
            logger.info("No listing links appeared within %s seconds", self.wait_seconds)

    @staticmethod
    def _dismiss_popups(driver):
        """The site shows a sign-up pop-up over the listings; close it so it cannot get in the way."""
        try:
            driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ESCAPE)
        except Exception:
            pass
        try:
            driver.execute_script(
                "document.querySelectorAll('.modal-backdrop').forEach(e => e.remove());"
                "document.querySelectorAll('.modal.show, .modal.in').forEach(e => e.style.display = 'none');"
                "document.body.classList.remove('modal-open'); document.body.style.overflow = 'auto';"
            )
        except Exception:
            pass

    @staticmethod
    def _scroll(driver):
        """Scroll a few times so lazily loaded listings are added to the page."""
        for _ in range(3):
            try:
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            except Exception:
                return
            time.sleep(1.5)

    @staticmethod
    def _save_debug(driver):
        """Keep a copy of the last page so a layout change can be diagnosed."""
        try:
            with open("debug_internshala.html", "w", encoding="utf-8") as f:
                f.write(driver.page_source)
        except Exception:
            pass
        try:
            driver.save_screenshot("debug_internshala.png")
        except Exception:
            pass

    @staticmethod
    def _to_posting(item) -> JobPosting:
        return JobPosting(
            title=item["title"], company=item["company"], location=item["location"],
            salary_range=item["salary_range"], experience=item["experience"],
            description=item["description"], source_platform="Internshala",
        )

    def search_jobs(self, keyword="python", max_jobs=10):
        self.last_info = ""
        urls = self.candidate_urls(keyword)
        driver = webdriver.Chrome(options=self._options())

        try:
            for position, url in enumerate(urls):
                logger.info("Opening %s", url)
                driver.get(url)
                self._wait_for_listings(driver)
                self._dismiss_popups(driver)
                self._scroll(driver)

                found = parse_listing_page(driver.page_source, max_jobs)
                if found:
                    self.last_info = f"Read {len(found)} listings from {url}"
                    if position == len(urls) - 1:
                        self.last_info += (
                            f" (no results were found for '{keyword}', so these come from the general jobs list)"
                        )
                    return [self._to_posting(item) for item in found]

            self._save_debug(driver)
            reason = detect_block(getattr(driver, "page_source", ""))
            self.last_info = (
                "No listings were recognised on any Internshala page that was tried."
                + (f" The page looks like {reason}." if reason else "")
                + " The site may be asking for a login or a human check, or its layout may have changed. "
                "A copy of the last page was saved as debug_internshala.html and debug_internshala.png "
                "in the folder you started the app from."
            )
            return []
        finally:
            driver.quit()


# Test the scraper
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scraper = InternshalaScraper()
    jobs = scraper.search_jobs(keyword="python", max_jobs=10)

    print(f"\n{'=' * 60}")
    print(f"RESULTS: {len(jobs)} jobs scraped. {scraper.last_info}")
    print(f"{'=' * 60}\n")

    for i, job in enumerate(jobs, 1):
        print(f"{i}. {job.title}")
        print(f"   Company: {job.company}")
        print(f"   Location: {job.location}")
        print(f"   Salary: {job.salary_range}")
        print()
