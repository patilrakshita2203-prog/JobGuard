# Job scraper for live job postings

import os
import re
import time
import logging
import random
import requests
from urllib.parse import quote
from dataclasses import dataclass, asdict
from typing import Optional
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

try:
    from src.scraper.card_detection import detect_block
    from src.scraper.naukri_page_parsing import parse_listing_page
    from src.scraper.naukri_parsing import extract_salary, extract_experience, NOT_DISCLOSED
except ImportError:
    from card_detection import detect_block
    from naukri_page_parsing import parse_listing_page
    from naukri_parsing import extract_salary, extract_experience, NOT_DISCLOSED

logger = logging.getLogger(__name__)

# Rotate user agents to avoid blocking
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/119.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/118.0 Safari/537.36"
]

# Set JOBGUARD_SCRAPER_DEBUG=true to print what was extracted and save the first card's HTML
DEBUG_SCRAPER = os.getenv("JOBGUARD_SCRAPER_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}

# Delay between requests
MIN_DELAY = 2
MAX_DELAY = 5


# Store job posting details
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
    employment_type: str = ""
    source_url: str = ""
    source_platform: str = ""
    posted_date: str = ""
    has_company_logo: int = 0
    telecommuting: int = 0

    # Convert object to dictionary
    def to_dict(self):
        return asdict(self)

    # Combine text for ML prediction
    def combined_text(self):
        return " ".join([
            self.title,
            self.company,
            self.description,
            self.requirements,
            self.benefits
        ])


# Base scraper with session handling
class BaseScraper:
    def __init__(self):
        self.session = requests.Session()

    # Create request headers
    def get_headers(self):
        return {
            "User-Agent": random.choice(USER_AGENTS),
            "Accept-Language": "en-US,en;q=0.9"
        }

# Naukri.com scraper
class NaukriScraper(BaseScraper):

    #: short human-readable note about the last scan (shown in the dashboard when nothing was found)
    last_info = ""

    @staticmethod
    def candidate_urls(keyword):
        keyword=(keyword or "").strip() or "software engineer"
        slug=re.sub(r"[^a-z0-9]+"," ",keyword.lower()).strip().replace(" ","-") or "jobs"
        return [
            f"https://www.naukri.com/{slug}-jobs?k={quote(keyword)}",
            f"https://www.naukri.com/{slug}-jobs",
            "https://www.naukri.com/jobs-in-india",
        ]

    def _wait_for_listings(self,driver):
        try:
            WebDriverWait(driver,self.wait_seconds).until(
                lambda d:d.find_elements(By.XPATH,"//div[contains(@class,'cust-job-tuple')]")
                or d.find_elements(By.CSS_SELECTOR,"a[href*='/job-listings-']")
            )
        except TimeoutException:
            pass

    @staticmethod
    def _dismiss_popups(driver):
        try:
            driver.find_element(By.TAG_NAME,"body").send_keys(Keys.ESCAPE)
        except Exception:
            pass
        try:
            driver.execute_script(
                "document.querySelectorAll('.modal-backdrop').forEach(e=>e.remove());"
                "document.querySelectorAll('.modal.show,.modal.in').forEach(e=>e.style.display='none');"
                "document.body.classList.remove('modal-open');document.body.style.overflow='auto';"
            )
        except Exception:
            pass

    @staticmethod
    def _scroll(driver):
        for _ in range(2):
            try:
                driver.execute_script("window.scrollTo(0,document.body.scrollHeight);")
            except Exception:
                return
            time.sleep(1.5)

    @staticmethod
    def _save_debug(driver):
        try:
            with open("debug_naukri.html","w",encoding="utf-8") as f:
                f.write(driver.page_source)
        except Exception:
            pass
        try:
            driver.save_screenshot("debug_naukri.png")
        except Exception:
            pass

    def _jobs_from_page_source(self,driver,max_jobs):
        try:
            found=parse_listing_page(driver.page_source,max_jobs)
        except Exception as exc:
            logger.warning("Page-source backup failed: %s",exc)
            return []
        return [
            JobPosting(
                title=item["title"],company=item["company"],location=item["location"],
                salary_range=item["salary_range"],experience=item["experience"],
                description=item["description"],source_platform="Naukri",
            )
            for item in found
        ]

    wait_seconds = 20


    def search_jobs(self, keyword="software engineer", max_jobs=10):
        self.last_info = ""
        urls = self.candidate_urls(keyword)

        options = Options()
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_argument("--start-maximized")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--no-sandbox")
        if os.getenv("JOBGUARD_SCRAPER_HEADLESS", "").strip().lower() in {"1","true","yes","on"}:
            options.add_argument("--headless=new")

        driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

        try:
            for position, url in enumerate(urls):
                driver.get(url); print("Opened URL:", url)
                time.sleep(5)
                self._wait_for_listings(driver)
                self._dismiss_popups(driver)
                self._scroll(driver)

                # Method 1: original card-by-card reading
                cards = driver.find_elements(By.XPATH, "//div[contains(@class,'cust-job-tuple')]")
                print("Cards found:", len(cards))
                jobs = []
                for card in cards:
                    if len(jobs) >= max_jobs:
                        break
                    try:
                        title = card.text.strip().split("\n")[0].strip()
                        if not title:
                            continue
                        company = location = ""
                        try:
                            company = card.find_element(By.CLASS_NAME, "comp-name").text
                        except Exception:
                            pass
                        try:
                            location = card.find_element(By.CLASS_NAME, "locWdth").text
                        except Exception:
                            pass
                        full_text = card.text.strip()
                        try:
                            card_html = card.get_attribute("outerHTML") or ""
                        except Exception:
                            card_html = ""
                        salary = extract_salary(card_html, full_text) or NOT_DISCLOSED
                        experience = extract_experience(card_html, full_text)
                        if DEBUG_SCRAPER and not jobs:
                            try:
                                with open("debug_naukri_card.html","w",encoding="utf-8") as f:
                                    f.write(card_html)
                            except OSError:
                                pass
                        jobs.append(JobPosting(
                            title=title, company=company, location=location,
                            salary_range=salary, experience=experience,
                            description=full_text, source_platform="Naukri",
                        ))
                    except Exception as e:
                        print("Card error:", e)

                note = ""
                if not jobs:
                    # Method 2: backup — find listings by their job links in the page HTML
                    jobs = self._jobs_from_page_source(driver, max_jobs)
                    note = " using the job links on the page, because the usual card layout was not found"

                if jobs:
                    self.last_info = f"Read {len(jobs)} listings from {url}{note}"
                    if position == len(urls) - 1:
                        self.last_info += (
                            f" (no results were found for '{keyword}', so these come from the general jobs list)"
                        )
                    return jobs

            self._save_debug(driver)
            reason = detect_block(getattr(driver, "page_source", ""))
            self.last_info = (
                "No listings were recognised on any Naukri page that was tried."
                + (f" The page looks like {reason}." if reason else "")
                + " The site may be blocking automated browsers or its layout may have changed. "
                "A copy of the last page was saved as debug_naukri.html and debug_naukri.png "
                "in the folder you started the app from."
            )
            return []
        finally:
            driver.quit()


    # Parse single job card
    
# Scrape jobs from all platforms
def scrape_live_jobs(keyword="fresher", max_jobs=5):
    scraper = NaukriScraper()
    return scraper.search_jobs(
        keyword=keyword,
        max_jobs=max_jobs
    )


# Run scraper directly
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    jobs = scrape_live_jobs(
        keyword="software engineer",
        max_jobs=5
    )

    for job in jobs:
        print(f"Title: {job.title}")
        print(f"Company: {job.company}")
        print(f"Location: {job.location}")
        print(f"Salary: {job.salary_range}")
        print("-" * 40)