from mcp.server.fastmcp import FastMCP
import httpx
from bs4 import BeautifulSoup
import logging
import sys

# Configure logging to stderr for standard stdio MCP servers
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger("sentiment_sentinel_scraper")

mcp = FastMCP("SentimentSentinelScraper")

@mcp.tool()
async def scrape_url(url: str) -> str:
    """Scrapes the clean text content of a given webpage URL, capped at 15,000 characters.

    Args:
        url: The absolute HTTP/HTTPS URL of the financial news article.

    Returns:
        The extracted clean text content of the article, capped at 15,000 characters.
    """
    logger.info(f"Received request to scrape URL: {url}")
    try:
        # Standard headers to resemble a real browser and bypass basic checks
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Cache-Control": "max-age=0",
        }
        
        from curl_cffi.requests import AsyncSession
        async with AsyncSession(impersonate="chrome") as client:
            response = await client.get(url, timeout=15.0)
            response.raise_for_status()
            response_text = response.text
            
        # Parse html content
        soup = BeautifulSoup(response_text, "html.parser")
        
        # Decompose elements that are generally not part of main content
        unwanted_tags = ["script", "style", "header", "footer", "nav", "aside", "noscript", "iframe"]
        for tag in unwanted_tags:
            for element in soup(tag):
                element.decompose()
                
        # Get clean text
        raw_text = soup.get_text(separator="\n")
        
        # Clean up whitespace and empty lines
        lines = []
        for line in raw_text.splitlines():
            cleaned_line = line.strip()
            if cleaned_line:
                lines.append(cleaned_line)
                
        clean_text = "\n".join(lines)
        
        # Cap at 15,000 characters
        capped_text = clean_text[:15000]
        
        logger.info(f"Successfully scraped URL: {url}. Length: {len(capped_text)} chars.")
        return capped_text
        
    except Exception as e:
        error_msg = f"Error scraping URL {url}: {str(e)}"
        logger.error(error_msg)
        return error_msg

if __name__ == "__main__":
    mcp.run(transport="stdio")
