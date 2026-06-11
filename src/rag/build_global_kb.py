import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import re

from dotenv import load_dotenv
load_dotenv() 


# 1. Define the collection of public sitemaps we want to harvest
SITEMAP_REGISTRY = [
    # {
    #     "source_name": "Investopedia",
    #     "category": "Core Market Concepts",
    #     "url": "https://www.investopedia.com/sitemap.xml"
    # },
    # {
    #     "source_name": "Bogleheads Wiki",
    #     "category": "Investment Principles",
    #     # MediaWiki sitemaps are cleanly grouped by topic entries
    #     "url": "https://www.bogleheads.org/w/sitemap.xml" 
    # },
    # {
    #     "source_name": "SEC Investor.gov",
    #     "category": "Regulatory & Account Guidance",
    #     "url": "https://www.investor.gov/sitemap.xml"
    # },
    {
        "source_name": "Zerodha Varsity",
        "category": "Core Market & Financial Literacy",
        "url": "https://www.zerodha.com/varsity/sitemap_index.xml"
    },
    {
        "source_name": "Zerodha Z-Connect",
        "category": "Tax & Investment Updates",
        "url": "https://www.zerodha.com/z-connect/sitemap_index.xml"
    }
]

def fetch_urls_from_generic_sitemap(sitemap_url: str, max_urls: int = 15) -> list:
    """Hardened scraper that automatically unrolls nested sitemap indices."""
    spoofed_headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive"
    }
    
    try:
        response = requests.get(sitemap_url, headers=spoofed_headers, timeout=15)
        if response.status_code != 200:
            print(f"   ⚠️ Connection refused by endpoint. HTTP Status: {response.status_code}")
            return []
        
        clean_xml = re.sub(b'xmlns="[^"]+"', b'', response.content)
        root = ET.fromstring(clean_xml)
        
        urls = []
        
        # If it's a root index pointing to sub-sitemaps (like Investopedia's main map)
        if root.tag == "sitemapindex" or root.find(".//sitemap") is not None:
            sub_maps = [loc.text for loc in root.findall(".//loc") if loc.text]
            # Look for standard terms or dictionary maps inside their index
            target_sub_map = next((sm for sm in sub_maps if "terms" in sm or "dict" in sm or "definitions" in sm), sub_maps[0])
            print(f"   📂 Unrolling Nested Sub-Sitemap Index: {target_sub_map}")
            return fetch_urls_from_generic_sitemap(target_sub_map, max_urls)
        
        for loc in root.findall(".//loc"):
            url_text = loc.text
            if url_text and not any(x in url_text.lower() for x in ["/category/", "privacy", "thank-you", "statement"]):
                urls.append(url_text)
            if len(urls) >= max_urls:
                break
                
        return urls
    except Exception as e:
        print(f"   ⚠️ Parsing breakdown across target address {sitemap_url}: {e}")
        return []

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5"
})

def extract_clean_article_body(url: str) -> str:
    """
    Robust HTML data puller that extracts text using structural fallbacks
    to handle layout variances across completely different domains.
    """
    try:
        import time
        time.sleep(1)  # Polite crawling delay
        
        response = session.get(url, timeout=12)
        if response.status_code != 200:
            return ""
            
        soup = BeautifulSoup(response.content, "html.parser")
        
        # 1. Strip structural junk entirely
        for element in soup(["nav", "footer", "script", "style", "aside", "header", "form", "iframe"]):
            element.decompose()
            
        # 2. Try targeting source-specific high-signal wrappers first
        content_area = None
        
        # Zerodha Varsity / Z-Connect layouts
        if "zerodha.com" in url:
            content_area = soup.find("div", {"class": "inner-content"}) or \
                           soup.find("div", {"class": "post-content"}) or \
                           soup.find("div", {"class": "entry-content"})
        # SEC Investor layouts
        elif "investor.gov" in url:
            content_area = soup.find("div", {"id": "block-system-main"}) or \
                           soup.find("article")
                           
        # 3. UNIVERSAL FALLBACK: If specific wrappers fail, scan the entire remaining page body
        if content_area is None:
            content_area = soup.find("body") or soup

        # 4. Extract text from paragraphs, headers, and list items
        text_blocks = content_area.find_all(["p", "h1", "h2", "h3", "li"])
        
        # Filter out short fragments (like single-word menu items left over)
        cleaned_paragraphs = []
        for block in text_blocks:
            cleaned_text = block.get_text().strip()
            # Only keep structural pieces with meaningful sentence length
            if len(cleaned_text) > 40:
                cleaned_paragraphs.append(cleaned_text)
                
        final_body = "\n\n".join(cleaned_paragraphs)
        return final_body
        
    except Exception as e:
        print(f"      ⚠️ Parser error on execution: {e}")
        return ""


def run_global_knowledge_ingestion():
    print("Starting global multi-agent financial knowledge aggregation pipeline...")
    all_harvested_docs = []

    for target in SITEMAP_REGISTRY:
        print(f"Targeting sub-systems: {target['source_name']}")
        discovered_urls = fetch_urls_from_generic_sitemap(target["url"], max_urls=10)
        print(f" Extracted {len(discovered_urls)} URLs from {target['source_name']} sitemap.")

        for index, url in enumerate(discovered_urls):
            print(f"Processing URL {index + 1}/{len(discovered_urls)}: {url}")
            cleaned_body = extract_clean_article_body(url)
            if not cleaned_body or len(cleaned_body.strip()) == 0:
                print(f"    Skipping URL {url} as no valid content could be extracted.")
                continue
            doc = Document(
                page_content=cleaned_body,
                metadata={
                    "source": target["source_name"],
                    "category": target["category"],
                    "url": url
                }
            )
            all_harvested_docs.append(doc)
    # boogleheads_docs = fetch_bogleheads_via_api()
    # all_harvested_docs.extend(boogleheads_docs)
        
    if not all_harvested_docs:
        print(f"    No valid documents harvested from {target['source_name']} sitemap.")
        return
        
    print(f"\n Splitting {len(all_harvested_docs)} documents into chunks...")
        
    # 3. Apply uniform chunk boundaries
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=100)
    split_docs = text_splitter.split_documents(all_harvested_docs)
    print(f"    Generated {len(split_docs)} chunks from {target['source_name']} documents.")

    # 4. Generate the universal embedding coordintes mapping
    print("Ingesting vectors into OpenAI embeddings engine...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    #5. Compile and serialize the single local FAISS database
    print("Committing comprehensive multi-source index to local disk space...")
    unified_db = FAISS.from_documents(split_docs, embeddings)
    unified_db.save_local("production_faiss_index")
    print("Success! your local production_faiss_index now posses combined, real-world knowledge across all domains.")

        
if __name__ == "__main__":
    run_global_knowledge_ingestion()
