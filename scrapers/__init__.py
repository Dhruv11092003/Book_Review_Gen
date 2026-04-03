"""
scrapers/__init__.py
Marks the scrapers directory as a Python package.
Exposes the url_router for convenient importing:
    from scrapers import route_url
"""
from scrapers.url_router import route_url, detect_platform
 
__all__ = ["route_url", "detect_platform"]
