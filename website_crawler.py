# ✅ website_crawler.py

import asyncio
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from crawl4ai import AsyncWebCrawler  # Ensure crawl4ai is installed


# 🔍 Crawl4AI Scraper with Subpage Support (Concurrent)
async def crawl4ai_scrape_with_subpages(base_url, max_pages=2):
    visited = set()
    all_markdown = []

    async with AsyncWebCrawler() as crawler:
        print(f"🔍 Crawling base page: {base_url}")
        result = await crawler.arun(url=base_url)
        if result.markdown:
            all_markdown.append(result.markdown)
        visited.add(base_url)

        soup = BeautifulSoup(result.html, "html.parser")
        links = [a.get("href") for a in soup.find_all("a", href=True)]

        parsed_base = urlparse(base_url)
        base_domain = f"{parsed_base.scheme}://{parsed_base.netloc}"
        internal_links = []

        for href in links:
            if href.startswith("/"):
                full_url = urljoin(base_domain, href)
                internal_links.append(full_url)
            elif href.startswith(base_domain):
                internal_links.append(href)

        unique_links = list({link for link in internal_links if link not in visited})[:max_pages]

        print(f"🔗 Crawling {len(unique_links)} subpages concurrently...")
        tasks = [crawler.arun(url=link) for link in unique_links]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"⚠️ Failed: {unique_links[i]} → {result}")
                continue
            if result and result.markdown:
                all_markdown.append(result.markdown)
                visited.add(unique_links[i])

    return all_markdown  # ✅ Return list of markdown strings


# ✅ Sync wrapper
def crawl_website(url):
    return asyncio.run(crawl4ai_scrape_with_subpages(url))
