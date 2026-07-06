import pytest
from unittest.mock import AsyncMock, patch
from app.mcp_server.server import scrape_url

@pytest.mark.asyncio
async def test_scrape_url_success():
    mock_html = """
    <html>
        <head><style>body { color: red; }</style></head>
        <body>
            <nav>Menu</nav>
            <header>Welcome</header>
            <article>
                <h1>Good News</h1>
                <p>This is genuine financial content.</p>
            </article>
            <footer>Copyright 2026</footer>
        </body>
    </html>
    """
    
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_response = AsyncMock()
        mock_response.text = mock_html
        mock_response.raise_for_status = lambda: None
        mock_get.return_value = mock_response
        
        result = await scrape_url("https://example.com/test-news")
        
        # Verify unwanted tags are stripped
        assert "Menu" not in result
        assert "Welcome" not in result
        assert "Copyright" not in result
        # Verify actual content remains
        assert "Good News" in result
        assert "This is genuine financial content." in result


@pytest.mark.asyncio
async def test_scrape_url_cap():
    # Generate long content to test 15,000 character capping
    long_content = "Word " * 4000  # 20,000 chars
    mock_html = f"<html><body><p>{long_content}</p></body></html>"
    
    with patch("httpx.AsyncClient.get") as mock_get:
        mock_response = AsyncMock()
        mock_response.text = mock_html
        mock_response.raise_for_status = lambda: None
        mock_get.return_value = mock_response
        
        result = await scrape_url("https://example.com/test-news")
        
        assert len(result) == 15000
