"""Fetch recent papers from arXiv and PubMed into one shape.

Paper = {"id", "source", "title", "abstract", "date" (YYYY-MM-DD), "url", "authors"}

Both APIs are free and public. Be polite: arXiv asks for ~3 s between calls,
NCBI allows 3 requests/s without an API key (set NCBI_API_KEY for 10/s).
Standard library only, so it runs on the server with nothing to install.
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

TIMEOUT = 30
UA = "hope-prior-art-radar/1.0"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_API = "https://export.arxiv.org/api/query"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return resp.read()


def _clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


# ---------------------------------------------------------------- arXiv --
def parse_arxiv(xml_bytes):
    root = ET.fromstring(xml_bytes)
    papers = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = _clean(entry.findtext(f"{ATOM}id"))
        if "/abs/" not in raw_id:  # arXiv returns an error "entry" for bad queries
            continue
        arxiv_id = re.sub(r"v\d+$", "", raw_id.split("/abs/")[-1])
        papers.append({
            "id": f"arxiv:{arxiv_id}",
            "source": "arxiv",
            "title": _clean(entry.findtext(f"{ATOM}title")),
            "abstract": _clean(entry.findtext(f"{ATOM}summary")),
            "date": _clean(entry.findtext(f"{ATOM}published"))[:10],
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "authors": [_clean(a.findtext(f"{ATOM}name")) for a in entry.findall(f"{ATOM}author")],
        })
    return papers


def _arxiv_date(d, end=False):
    return d.replace("-", "") + ("2359" if end else "0000")


def fetch_arxiv(query, start_date, end_date, max_results=100):
    """`query` uses arXiv search syntax, e.g. 'abs:EEG AND abs:contrastive'."""
    q = f"({query}) AND submittedDate:[{_arxiv_date(start_date)} TO {_arxiv_date(end_date, True)}]"
    params = {"search_query": q, "start": 0, "max_results": max_results,
              "sortBy": "submittedDate", "sortOrder": "descending"}
    papers = parse_arxiv(_get(f"{ARXIV_API}?{urllib.parse.urlencode(params)}"))
    time.sleep(3)
    return papers


def fetch_arxiv_ids(ids):
    """Fetch specific arXiv papers, e.g. ['2405.01234']."""
    if not ids:
        return []
    params = {"id_list": ",".join(ids), "max_results": len(ids)}
    papers = parse_arxiv(_get(f"{ARXIV_API}?{urllib.parse.urlencode(params)}"))
    time.sleep(3)
    return papers


# --------------------------------------------------------------- PubMed --
def _eutils_params(extra):
    params = {"tool": "hope-prior-art-radar", **extra}
    if os.environ.get("NCBI_API_KEY"):
        params["api_key"] = os.environ["NCBI_API_KEY"]
    return params


def _pub_date(article):
    """Best available publication date as YYYY-MM-DD (missing parts -> 01)."""
    for path in ("ArticleDate", "Journal/JournalIssue/PubDate"):
        node = article.find(path)
        if node is None:
            continue
        year = node.findtext("Year")
        if not year:
            medline = node.findtext("MedlineDate") or ""
            m = re.match(r"(\d{4})", medline)
            if not m:
                continue
            year = m.group(1)
        month = (node.findtext("Month") or "1").strip()
        month = MONTHS.get(month[:3].lower(), month)
        day = node.findtext("Day") or "1"
        try:
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        except ValueError:
            return f"{int(year):04d}-01-01"
    return ""


def parse_pubmed(xml_bytes):
    root = ET.fromstring(xml_bytes)
    papers = []
    for art in root.findall(".//PubmedArticle"):
        pmid = _clean(art.findtext("MedlineCitation/PMID"))
        article = art.find("MedlineCitation/Article")
        if not pmid or article is None:
            continue
        title_node = article.find("ArticleTitle")
        title = _clean("".join(title_node.itertext())) if title_node is not None else ""
        parts = []
        for node in article.findall("Abstract/AbstractText"):
            text = _clean("".join(node.itertext()))
            label = node.get("Label")
            parts.append(f"{label}: {text}" if label else text)
        authors = []
        for a in article.findall("AuthorList/Author"):
            name = " ".join(x for x in (a.findtext("ForeName"), a.findtext("LastName")) if x)
            if name:
                authors.append(name)
        papers.append({
            "id": f"pmid:{pmid}",
            "source": "pubmed",
            "title": title,
            "abstract": " ".join(parts),
            "date": _pub_date(article),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "authors": authors,
        })
    return papers


def fetch_pubmed_ids(pmids):
    if not pmids:
        return []
    params = _eutils_params({"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
    papers = parse_pubmed(_get(f"{EUTILS}/efetch.fcgi?{urllib.parse.urlencode(params)}"))
    time.sleep(0.4)
    return papers


def fetch_pubmed(term, start_date, end_date, max_results=100):
    """`term` uses PubMed syntax, e.g. 'EEG[tiab] AND self-supervised[tiab]'."""
    params = _eutils_params({
        "db": "pubmed", "term": term, "retmode": "json", "retmax": max_results,
        "datetype": "pdat", "mindate": start_date.replace("-", "/"),
        "maxdate": end_date.replace("-", "/"), "sort": "pub_date",
    })
    ids = json.loads(_get(f"{EUTILS}/esearch.fcgi?{urllib.parse.urlencode(params)}"))
    pmids = ids.get("esearchresult", {}).get("idlist", [])
    time.sleep(0.4)
    papers = []
    for i in range(0, len(pmids), 100):
        papers.extend(fetch_pubmed_ids(pmids[i:i + 100]))
    return papers


# -------------------------------------------------------------- combined --
def title_key(title):
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def dedupe(papers):
    """Drop repeats by id and by normalized title (same paper on arXiv and PubMed)."""
    seen_ids, seen_titles, out = set(), set(), []
    for p in papers:
        tk = title_key(p["title"])
        if p["id"] in seen_ids or (tk and tk in seen_titles):
            continue
        seen_ids.add(p["id"])
        seen_titles.add(tk)
        out.append(p)
    return out


def fetch_all(queries, start_date, end_date, max_per_query=100):
    """queries = {"arxiv": [...], "pubmed": [...]} -> (papers, errors)."""
    papers, errors = [], []
    for source, fetch in (("arxiv", fetch_arxiv), ("pubmed", fetch_pubmed)):
        for q in queries.get(source, []):
            try:
                found = fetch(q, start_date, end_date, max_per_query)
            except Exception as e:  # one bad query must not stop the run
                errors.append(f"{source} '{q[:40]}': {e}")
                continue
            if len(found) >= max_per_query:
                errors.append(f"{source} '{q[:40]}' hit the {max_per_query}-result cap; "
                              "older matches were cut (raise max_per_query or narrow the query)")
            papers.extend(found)
    return dedupe(papers), errors
