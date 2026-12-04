#!/usr/bin/env python3
"""
Collect and download image search results, page by page, from Bing or DuckDuckGo
(via the ddgs package), from a SearXNG instance (via its JSON API) or from
Yandex Images (its result pages, with optional "similar images").

The script searches one query at a time and downloads its images before the next
query, deduplicates by URL and file content, and logs every image (including
failures) to a CSV. A queries file can sort the images of each query group into
its own subfolder. A stopped run resumes when the same command runs again.

Usage:
    pip install ddgs                      # only for --backend bing and duckduckgo
    python ddg_images.py "query one" "query two" -o posters
    python ddg_images.py -f queries.txt -o posters --pages 30
    python ddg_images.py "query" --backend searxng --searxng-url http://localhost:8080
    python ddg_images.py -f queries.txt -o posters --backend yandex --target 80 --similar 5
    python ddg_images.py --image sample.jpg -o posters --backend yandex --pages 10

Bing returns 35 images per page, DuckDuckGo about 100, Yandex 30, SearXNG depends
on its engines.
"""

import argparse
import csv
import hashlib
import html
import http.client
import json
import mimetypes
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/128.0 Safari/537.36")
EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/gif": ".gif",
       "image/webp": ".webp", "image/bmp": ".bmp", "image/tiff": ".tif"}


def sniff_ext(data):
    """The extension the file's first bytes call for, or "" when they are not a known image format.
    Some servers send image/jpg or image/pjpeg, which neither EXT nor mimetypes knows."""
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[4:12] in (b"ftypavif", b"ftypavis"):
        return ".avif"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        return ".heic"
    if data[:2] == b"BM":
        return ".bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    return ""
FIELDS = ["query", "folder", "page", "title", "image", "url", "source", "width", "height",
          "file", "bytes", "sha256", "status", "found_image"]


class SearchError(Exception):
    """A failed page request that is worth a retry."""


class Blocked(Exception):
    """The engine answered with a CAPTCHA. Not retried: the run stops after saving what it found."""


class Group:
    """The queries under one [folder] header of a queries file."""

    def __init__(self, folder=""):
        self.folder = folder
        self.similar_title = None  # compiled pattern or None


class Query:
    """One text query, or with `image` set, one search by image (a file or an image URL)."""

    def __init__(self, text, group, image=None, base=None):
        self.text = text
        self.group = group
        self.image = image  # path or URL of the sample image of a search by image
        self.base = base    # folder of the queries file, where a relative image path is looked up

    @property
    def folder(self):
        return self.group.folder


def safe_folder(name):
    """A [folder] header or a query -> a name that is valid as one folder on Windows."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return name[:80].rstrip(" .") or "_"


class Blacklist:
    """Sites that are never downloaded from, for example AI image generators.

    File format: one rule per line. A domain blocks itself and all its subdomains;
    /regular expression/ blocks every URL that it matches (case ignored). Text after
    whitespace and # is a comment. A result is blocked when its image URL, its page,
    or any listed copy of the image matches.
    """

    def __init__(self):
        self.domains = set()
        self.patterns = []
        self.files = []

    def load(self, path):
        raw = Path(path).read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1251")
        for num, ln in enumerate(text.splitlines(), 1):
            ln = re.split(r"\s+#", ln.strip(), maxsplit=1)[0].strip()
            if not ln or ln.startswith("#"):
                continue
            if len(ln) > 2 and ln.startswith("/") and ln.endswith("/"):
                try:
                    self.patterns.append(re.compile(ln[1:-1], re.I))
                except re.error as ex:
                    sys.exit(f"{path}, line {num}: bad pattern: {ex}")
            else:
                self.domains.add(ln.lower().strip(".").removeprefix("www."))
        self.files.append(str(path))

    def __bool__(self):
        return bool(self.domains or self.patterns)

    def rule(self, urls):
        """-> the first rule that blocks one of `urls`, or ""."""
        for url in urls:
            if not url:
                continue
            host = (urllib.parse.urlsplit(url).hostname or "").lower()
            parts = host.split(".")
            for i in range(len(parts) - 1):
                if ".".join(parts[i:]) in self.domains:
                    return ".".join(parts[i:])
            for pat in self.patterns:
                if pat.search(url):
                    return f"/{pat.pattern}/"
        return ""


def read_queries(path, by_query):
    """Parse a queries file: queries, "# comments", [folder] headers, similar-title: and image: lines."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # file saved by Notepad as "ANSI" on a Russian Windows
        text = raw.decode("cp1251")
    out = []
    group = Group()
    for num, ln in enumerate(text.splitlines(), 1):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = re.fullmatch(r"\[(.*)\]", ln)
        if m:
            name = m.group(1).strip()
            group = Group(safe_folder(name) if name else "")
            continue
        m = re.match(r"similar-title\s*:\s*(.+)", ln, re.I)
        if m:
            try:
                group.similar_title = re.compile(m.group(1), re.I)
            except re.error as ex:
                sys.exit(f"{path}, line {num}: bad similar-title pattern: {ex}")
            continue
        m = re.match(r"image\s*:\s*(.+)", ln, re.I)
        if m:
            spec = m.group(1).strip().strip('"')
            out.append(Query(f"image: {spec}", group, image=spec, base=Path(path).resolve().parent))
            continue
        if by_query and not group.folder:
            g = Group(safe_folder(ln))
            g.similar_title = group.similar_title
            out.append(Query(ln, g))
        else:
            out.append(Query(ln, group))
    return out


def ddgs_pager(backend, region):
    """-> function(query, page) returning the result dicts of one ddgs page."""
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    # Workaround for a ddgs bug: its DuckDuckGo images engine sends "Connection: keep-alive",
    # a header HTTP/2 forbids, so every request to duckduckgo.com fails with
    # "user error: malformed headers". Drop that header before the engine is created.
    try:
        from ddgs.engines.duckduckgo_images import DuckduckgoImages
        DuckduckgoImages.headers_update = {
            k: v for k, v in DuckduckgoImages.headers_update.items() if k.lower() != "connection"
        }
    except (ImportError, AttributeError):
        pass

    ddgs = DDGS(timeout=20)

    def page_of(q, page):
        try:
            return ddgs.images(q, region=region, safesearch="off",
                               backend=backend, page=page, max_results=None)
        except DDGSException as ex:
            if "No results" in str(ex):
                return []
            raise SearchError(str(ex)) from ex
    return page_of


def searxng_language(region):
    """ddgs region (ru-ru, wt-wt) -> SearXNG language (ru-RU, all)."""
    if not region or region.lower() in ("wt-wt", "all"):
        return "all"
    lang, _, country = region.partition("-")
    return f"{lang.lower()}-{country.upper()}" if country else lang.lower()


def searxng_pager(base_url, region, engines):
    """-> function(query, page) returning the result dicts of one SearXNG page."""
    base_url = base_url.rstrip("/")
    language = searxng_language(region)
    reported = set()

    # SearXNG ignores an engine name it does not know, without a word, and then
    # asks its general web engines, which return no images. Check the names first.
    if engines:
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    f"{base_url}/config", headers={"User-Agent": UA, "Accept": "application/json"}),
                    timeout=30) as resp:
                config = json.load(resp).get("engines") or []
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, AttributeError):
            config = []  # no engine list: go on without the check
        known = {e.get("name") for e in config}
        unknown = [n.strip() for n in engines.split(",") if n.strip() and n.strip() not in known]
        if config and unknown:
            images = sorted(e["name"] for e in config if "images" in (e.get("categories") or []))
            sys.exit(f"SearXNG at {base_url} has no engine named: {', '.join(unknown)}.\n"
                     f"Its image engines are: {', '.join(images)}")
        engines = ",".join(n.strip() for n in engines.split(",") if n.strip())

    def page_of(q, page):
        params = {"q": q, "format": "json", "pageno": page, "safesearch": 0, "language": language}
        # SearXNG adds the engines of "categories" to those of "engines", so an
        # explicit engine list must be sent without the category.
        if engines:
            params["engines"] = engines
        else:
            params["categories"] = "images"
        req = urllib.request.Request(f"{base_url}/search?{urllib.parse.urlencode(params)}",
                                     headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as ex:
            if ex.code == 403:
                sys.exit(f"SearXNG at {base_url} refused format=json (HTTP 403). Add json to "
                         "search: formats: in its settings.yml and restart it. See the README.")
            raise SearchError(f"SearXNG HTTP {ex.code}") from ex
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException,
                json.JSONDecodeError) as ex:
            raise SearchError(f"SearXNG: {type(ex).__name__}: {ex}") from ex

        # Engines that failed for this request (CAPTCHA, rate limit, access denied).
        # Reported once per engine, so a blocked engine does not hide behind good ones.
        for name, reason in data.get("unresponsive_engines") or []:
            if name not in reported:
                reported.add(name)
                print(f"  SearXNG engine '{name}' did not answer: {reason}")

        out = []
        for r in data.get("results", []):
            img = r.get("img_src") or ""
            if img.startswith("//"):
                img = "https:" + img
            if not img.startswith(("http://", "https://")):
                continue
            m = re.match(r"\s*(\d+)\s*[x×]\s*(\d+)", str(r.get("resolution") or ""))
            out.append({
                "title": r.get("title") or "",
                "image": img,
                "url": r.get("url") or "",
                "source": ",".join(r.get("engines") or [r.get("engine") or ""]),
                "width": m.group(1) if m else "",
                "height": m.group(2) if m else "",
            })
        return out
    return page_of


YANDEX = "https://ya.ru"
YANDEX_COPIES = "avatars.mds.yandex.net"  # Yandex's own stored copies of the images


def yandex_get(url, accept, data=None, content_type=None):
    """GET (or with data, POST) a Yandex URL. A CAPTCHA answer raises Blocked, other failures SearchError."""
    headers = {"User-Agent": UA, "Accept": accept, "Accept-Language": "ru,en;q=0.8"}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            headers, final, body = resp.headers, resp.geturl(), resp.read()
    except urllib.error.HTTPError as ex:
        if ex.headers.get("x-yandex-captcha") or "/showcaptcha" in (ex.geturl() or ""):
            raise Blocked("Yandex answered with a CAPTCHA") from ex
        raise SearchError(f"Yandex HTTP {ex.code}") from ex
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as ex:
        # HTTPException covers an answer cut off mid-transfer (IncompleteRead).
        raise SearchError(f"Yandex: {type(ex).__name__}: {str(ex)[:200]}") from ex
    if headers.get("x-yandex-captcha") or "/showcaptcha" in final:
        raise Blocked("Yandex answered with a CAPTCHA")
    return body


def absolute(url):
    return "https:" + url if url.startswith("//") else url


def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def ordered_copies(first, copies, limit=4):
    """-> the download candidates [(url, width, height)] of one image, best first.

    Yandex lists other copies of an image, most of them stored on its own servers,
    and they are often larger than the copy on the site that the result names.
    `first` is that named copy. Copies at least 20 % larger come before it, largest
    first; the rest follow it as fallbacks for a dead link. A copy with another
    aspect ratio is a crop, not the same picture, and is left out.
    """
    url0, w0, h0 = first
    bigger, rest = [], []
    for url, w, h in copies:
        if not url.startswith(("http://", "https://")) or url == url0 or not (w and h):
            continue
        if w0 and h0:
            if abs(w / h - w0 / h0) > 0.03 * (w0 / h0):
                continue
            (bigger if w * h >= 1.2 * w0 * h0 else rest).append((w * h, url, w, h))
        else:
            rest.append((w * h, url, w, h))
    out, used = [], set()
    for url, w, h in ([c[1:] for c in sorted(bigger, reverse=True)] + [first]
                      + [c[1:] for c in sorted(rest, reverse=True)]):
        if url not in used:
            used.add(url)
            out.append((url, w, h))
    return out[:limit]


def yandex_entities(body, source):
    """A Yandex Images HTML page -> its result rows. The results are a JSON document
    in a data-state attribute; text search and search by image use the same layout."""
    text = body.decode("utf-8", "replace")
    state = None
    for m in re.finditer(r'data-state="([^"]+)"', text):
        try:
            doc = json.loads(html.unescape(m.group(1)))
        except json.JSONDecodeError:
            continue
        if isinstance(doc, dict) and doc.get("location") == "/images/search/":
            state = doc
            break
    if state is None:
        if "captcha" in text.lower():
            raise Blocked("Yandex answered with a CAPTCHA")
        raise SearchError("Yandex: no result data in the page")
    try:
        entities = state["initialState"]["serpList"]["items"]["entities"].values()
    except (KeyError, TypeError, AttributeError) as ex:
        raise SearchError("Yandex: the result data has an unknown layout") from ex

    out = []
    for e in entities:
        vd = e.get("viewerData") or {}
        snippet = vd.get("snippet") or {}
        img = absolute(e.get("origUrl") or vd.get("img_href") or "")
        if not img.startswith(("http://", "https://")):
            continue
        first = (img, to_int(e.get("origWidth")), to_int(e.get("origHeight")))
        copies = [(absolute(c.get("url") or ""), to_int(c.get("w")), to_int(c.get("h")))
                  for c in (vd.get("dups") or []) + (vd.get("preview") or [])]
        out.append({
            "title": snippet.get("title") or e.get("alt") or "",
            "image": img,
            "url": snippet.get("url") or "",
            "source": source,
            "width": first[1] or "",
            "height": first[2] or "",
            "_copies": ordered_copies(first, copies),
            "_similar": e.get("yarecRimUrl") or "",
        })
    return out


def find_image(spec, base, outdir):
    """The file of an image: query: the path as given, then next to the queries file,
    then a file of that name anywhere in the output folder. None when there is none."""
    path = Path(spec)
    for cand in (path, (base / path) if base else None):
        if cand is not None and cand.is_file():
            return cand
    if not path.is_absolute() and outdir.is_dir():
        for cand in outdir.rglob(path.name):
            if cand.is_file():
                return cand
    return None


def yandex_pager(outdir):
    """-> (page_of, similar_of, image_page_of) for Yandex Images.

    page_of(query, page) reads one page of text results (30).
    similar_of(query, row, context) reads one page (30) of the "similar images" of a
    result, through the address that the result itself carries; it returns the rows
    and the context string that asks for the next page.
    image_page_of(query, page) reads one page (40) of the similar images of the
    sample image of an image: query; the image is uploaded once, as the "search by
    image" button of the web page does.
    """

    def page_of(q, page):
        args = {"text": q}
        if page > 1:
            args["p"] = page - 1
        body = yandex_get(f"{YANDEX}/images/search?{urllib.parse.urlencode(args)}", "text/html")
        return yandex_entities(body, "yandex")

    def similar_of(q, row, context=None):
        args = {"numdoc": 10, "text": q, "doc_text": row.get("title") or ""}
        if context:
            args["context_profile"] = context
        body = yandex_get(f"{YANDEX}/images-apphost{row['_similar']}&{urllib.parse.urlencode(args)}",
                          "application/json")
        try:
            answer = json.loads(body)
            docs = answer.get("rld") or []
        except (json.JSONDecodeError, AttributeError) as ex:
            if b"captcha" in body.lower():
                raise Blocked("Yandex answered with a CAPTCHA") from ex
            raise SearchError("Yandex: the similar images answer is not JSON") from ex

        out = []
        for d in docs:
            copies = [(absolute(s.get("iu") or ""), to_int(s.get("iw")), to_int(s.get("ih")), s)
                      for s in d.get("s") or []]
            copies = [c for c in copies if c[0].startswith(("http://", "https://"))]
            if not copies:
                continue
            best = max(copies, key=lambda c: c[1] * c[2])
            out.append({
                "title": best[3].get("t") or "",
                "image": best[0],
                "url": best[3].get("pu") or "",
                "source": "yandex similar",
                "width": best[1] or "",
                "height": best[2] or "",
                "_copies": ordered_copies(best[:3], [c[:3] for c in copies]),
                # every copy has its own page title; the similar-title pattern sees them all
                "_titles": " ".join(c[3].get("t") or "" for c in copies),
                "_pages": [c[3].get("pu") or "" for c in copies],
            })
        return out, answer.get("context_profile") or None

    cbir_ids = {}  # image: query text -> the id Yandex gave the uploaded image

    def upload(q):
        if q.image.startswith(("http://", "https://")):
            data, _, status = fetch(q.image, "")
            if data is None:
                raise SearchError(f"cannot download the sample image: {status}")
        else:
            path = find_image(q.image, q.base, outdir)
            if path is None:
                raise SearchError(f"no file {q.image}")
            data = path.read_bytes()
        boundary = hashlib.sha1(data[:4096]).hexdigest()
        name = f"image{sniff_ext(data) or '.jpg'}"
        head = (f'--{boundary}\r\nContent-Disposition: form-data; name="upfile"; filename="{name}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n")
        body = head.encode() + data + f"\r\n--{boundary}--\r\n".encode()
        args = {"rpt": "imageview", "format": "json",
                "request": json.dumps({"blocks": [{"block": "b-page_type_search-by-image__link"}]})}
        answer = yandex_get(f"{YANDEX}/images/search?{urllib.parse.urlencode(args)}", "application/json",
                            data=body, content_type=f"multipart/form-data; boundary={boundary}")
        try:
            cbir_id = json.loads(answer)["blocks"][0]["params"]["cbirId"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as ex:
            if b"captcha" in answer.lower():
                raise Blocked("Yandex answered with a CAPTCHA") from ex
            raise SearchError("Yandex: the image upload answer has no cbirId") from ex
        return cbir_id

    def image_page_of(q, page):
        if q.text not in cbir_ids:
            cbir_ids[q.text] = upload(q)
        args = {"cbir_id": cbir_ids[q.text], "rpt": "imageview", "cbir_page": "similar"}
        if page > 1:
            args["p"] = page - 1
        body = yandex_get(f"{YANDEX}/images/search?{urllib.parse.urlencode(args)}", "text/html")
        return yandex_entities(body, "yandex image")

    return page_of, similar_of, image_page_of


class Searcher:
    """Searches one query at a time and remembers every URL it has seen.

    A result that a filter rejects is returned too, with its "status" already set,
    so that it is logged but not downloaded. URLs already in the log of an earlier
    run (Progress.known) count as seen, so a resumed run does not fetch them again.
    """

    def __init__(self, pages, delay, page_of, similar_of=None, similar=0, target=0, exclude=None, known=None,
                 similar_pages=1, image_page_of=None, blacklist=None):
        self.pages, self.delay, self.page_of = pages, delay, page_of
        self.similar_of, self.similar, self.target, self.exclude = similar_of, similar, target, exclude
        self.similar_pages = similar_pages  # pages of about 30 similar images for each result
        self.image_page_of = image_page_of  # search by image (image: queries)
        self.blacklist = blacklist
        self.known = known or {}      # URL -> query that logged it in an earlier run
        self.seen = set(self.known)   # URLs seen in this run or logged before
        self.any_results = False
        self.last_request = None      # time of the last search request

    def call(self, fn, label):
        """Run one search request with the pause before it and up to three tries.
        Time spent downloading since the last request counts towards the pause."""
        if self.last_request is not None:
            pause = self.delay + random.uniform(0, self.delay) - (time.monotonic() - self.last_request)
            if pause > 0:
                time.sleep(pause)
        try:
            for attempt in range(3):
                try:
                    return fn()
                except SearchError as ex:
                    wait = self.delay * 5 * (attempt + 1)
                    print(f"  [{label}] error: {str(ex)[:400]}; retry in {wait:.0f}s")
                    time.sleep(wait)
            return None
        finally:
            self.last_request = time.monotonic()

    def screen(self, r, group, is_similar):
        if self.blacklist and self.blacklist.rule(
                [r.get("image"), r.get("url")] + [c[0] for c in r.get("_copies") or []] + (r.get("_pages") or [])):
            return "filtered (blacklist)"
        if self.exclude and self.exclude.search(
                f"{r.get('title') or ''} {r.get('_titles') or ''} {r.get('url') or ''}"):
            return "filtered (exclude)"
        if is_similar and group.similar_title and not group.similar_title.search(
                r.get("_titles") or r.get("title") or ""):
            return "filtered (similar-title)"
        return ""

    def query(self, q, rows, target=None):
        """Search one query; append its new results to `rows` as they come, so that the
        caller keeps them when a CAPTCHA (Blocked) ends the search half-way.
        `target`, when given, replaces --target for this query."""
        target = self.target if target is None else target
        page_of = self.image_page_of if q.image else self.page_of
        seen_q = set()  # URLs seen for this query; detects the end of its results
        found = 0       # results of this query that will be downloaded, or were in an earlier run
        counted = set() # URLs of earlier runs already counted in `found`
        seeds = []      # its results that can give similar images

        def take(batch, page, is_similar):
            nonlocal found
            for r in batch:  # found by this same query in an earlier run: counts towards --target
                url = r.get("image")
                if url and self.known.get(url) == q.text and url not in counted:
                    counted.add(url)
                    found += 1
            new = [r for r in batch if r.get("image") and r["image"] not in self.seen]
            dropped = 0
            for r in new:
                self.seen.add(r["image"])
                row = {"query": q.text, "folder": q.folder, "page": page, **r, "found_image": r["image"]}
                status = self.screen(r, q.group, is_similar)
                if status:
                    row["status"] = status
                    dropped += 1
                else:
                    found += 1
                    if r.get("_similar"):
                        seeds.append(row)
                rows.append(row)
            note = f", {dropped} filtered" if dropped else ""
            return f"{len(batch)} results, {len(new)} new{note}", len(new)

        for page in range(1, self.pages + 1):
            arg = q if q.image else q.text
            batch = self.call(lambda page=page, arg=arg: page_of(arg, page), f"{q.text} p{page}")
            if batch is None:
                print(f"  [{q.text} p{page}] giving up on this query")
                break
            urls = {r["image"] for r in batch if r.get("image")}
            self.any_results = self.any_results or bool(urls)
            fresh_q = urls - seen_q
            seen_q |= urls
            print(f"[{q.text}] page {page}: {take(batch, page, False)[0]}")
            if not fresh_q:  # the engine keeps returning the same page: end of results
                break
            if target and found >= target:
                break

        # Similar images of the first results; not for a search by image, which already is one.
        if self.similar_of and self.similar > 0 and not q.image:
            for n, seed in enumerate(seeds[:self.similar], 1):
                context = None
                for sp in range(1, self.similar_pages + 1):
                    if target and found >= target:
                        break
                    answer = self.call(lambda seed=seed, context=context: self.similar_of(q.text, seed, context),
                                       f"{q.text} similar {n}")
                    if answer is None:
                        print(f"  [{q.text}] giving up on the similar images of result {n}")
                        break
                    batch, context = answer
                    note, new = take(batch, "similar", True)
                    page_note = f" page {sp}" if self.similar_pages > 1 else ""
                    print(f"[{q.text}] similar images of result {n}{page_note}: {note}")
                    if not batch or not context or not new:
                        break  # no more pages, or a page with nothing new: the list has run dry
                if target and found >= target:
                    break


class Progress:
    """The run's memory in the output folder, so that a stopped run can go on where it ended.

    metadata.csv gets one row per image as soon as it is downloaded (or fails), and
    progress.jsonl one line per query whose images are all downloaded. A new run
    with the same output folder skips finished queries and every URL already in
    metadata.csv, except those that failed with an error, which it tries again.
    """

    def __init__(self, outdir, backend, restart=False):
        self.csv_path = outdir / "metadata.csv"
        self.progress_path = outdir / "progress.jsonl"
        self.backend = backend
        self.lock = threading.Lock()
        self.known = {}   # URL -> query, for every logged row that need not be fetched again
        self.done = set() # (backend, folder, query) of finished queries
        self.last = {}    # found_image URL -> its last logged row, for --rescreen
        if self.csv_path.exists():
            with open(self.csv_path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames and reader.fieldnames != FIELDS:
                    sys.exit(f"{self.csv_path} has other columns than this version writes.\n"
                             "Rename or move it, or use another output folder.")
                for r in reader:
                    if r.get("found_image"):
                        self.last[r["found_image"]] = r
                    if (r.get("status") or "").startswith("error"):
                        continue
                    # found_image is the URL the search returned; image the one downloaded,
                    # which is a larger Yandex copy for many Yandex results.
                    for url in (r.get("found_image"), r.get("image")):
                        if url:
                            self.known[url] = r.get("query") or ""
        if self.progress_path.exists() and not restart:
            for line in self.progress_path.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    self.done.add((d["backend"], d["folder"], d["query"]))
                except (ValueError, KeyError, TypeError):
                    continue
        new_file = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        self.csv_file = open(self.csv_path, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8")
        self.writer = csv.DictWriter(self.csv_file, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            self.writer.writeheader()
            self.csv_file.flush()

    def is_done(self, q):
        return (self.backend, q.folder, q.text) in self.done

    def log(self, row):
        with self.lock:
            self.writer.writerow(row)
            self.csv_file.flush()

    def finish(self, q, rows):
        self.done.add((self.backend, q.folder, q.text))
        line = {"backend": self.backend, "folder": q.folder, "query": q.text, "results": len(rows),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(self.progress_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def close(self):
        self.csv_file.close()


def ascii_url(url):
    """Make a URL sendable by urllib, which accepts only ASCII.

    Search engines return internationalised hosts percent-encoded
    (https://%D0%B2%D0%B4%D0%BF%D0%BE.%D1%80%D1%84/...) or raw, and paths with
    raw Cyrillic. The host goes to IDNA (xn--...), the rest is percent-encoded;
    existing %XX escapes are kept.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        host = urllib.parse.unquote(parts.hostname or "")
        if not host.isascii():
            host = host.encode("idna").decode("ascii")
        netloc = host + (f":{parts.port}" if parts.port else "")
        if parts.username:
            netloc = parts.username + (f":{parts.password}" if parts.password else "") + "@" + netloc
        safe = "/%:@!$&'()*+,;=-._~?"
        return urllib.parse.urlunsplit((parts.scheme, netloc,
                                        urllib.parse.quote(parts.path, safe=safe),
                                        urllib.parse.quote(parts.query, safe=safe), ""))
    except (ValueError, UnicodeError):
        return url


# Wikimedia's User-Agent policy requires automated clients to identify themselves,
# and it throttles generic browser user agents with HTTP 429.
# https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy
TOOL_UA = (f"ddg_images/1.0 (https://github.com/aoleg/dataset_tools) "
           f"python-urllib/{sys.version_info[0]}.{sys.version_info[1]}")
TOOL_UA_HOSTS = ("wikimedia.org", "wikipedia.org")


def fetch(url, referer):
    """Download one image URL -> (data, content type, "") or (None, None, status)."""
    url = ascii_url(url)
    host = urllib.parse.urlsplit(url).hostname or ""
    ua = TOOL_UA if host.endswith(TOOL_UA_HOSTS) else UA
    req = urllib.request.Request(url, headers={
        "User-Agent": ua,
        "Referer": ascii_url(referer or ""),
        "Accept": "image/avif,image/webp,image/*,*/*;q=0.8",
    })
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                ctype = resp.headers.get_content_type()
                data = resp.read()
            break
        except urllib.error.HTTPError as ex:
            if ex.code != 429 or attempt == 2:
                return None, None, f"error: HTTPError: {ex.code} {str(ex.reason)[:60]}"
            # Rate limited: wait as long as the server asks (capped), then try again.
            try:
                wait = min(float(ex.headers.get("Retry-After", "")), 60.0)
            except ValueError:
                wait = 5.0 * (attempt + 1)
            time.sleep(wait + random.uniform(0, 1))
        except Exception as ex:  # noqa: BLE001
            return None, None, f"error: {type(ex).__name__}: {str(ex)[:80]}"
    if not ctype.startswith("image/"):
        return None, None, f"not an image ({ctype})"
    if len(data) < 2048:
        return None, None, f"too small ({len(data)} bytes)"
    return data, ctype, ""


class Store:
    """The output folder. One image content is saved once, in the first folder that gets it."""

    def __init__(self, outdir):
        self.outdir = outdir
        self.lock = threading.Lock()
        self.known = {}  # first 16 hex characters of the SHA-256 -> saved file
        for p in outdir.rglob("*"):
            if re.fullmatch(r"[0-9a-f]{16}", p.stem) and p.is_file():
                self.known.setdefault(p.stem, p)

    def count(self, folder):
        """Number of saved files in one folder of the output folder."""
        folder_path = (self.outdir / folder) if folder else self.outdir
        with self.lock:
            return sum(1 for p in self.known.values() if p.parent == folder_path)

    def save(self, data, sha, ext, folder):
        """-> (path, True) for a new file, (path of the earlier copy, False) for a duplicate."""
        with self.lock:
            old = self.known.get(sha[:16])
            if old is not None:
                return old, False
            folder_path = self.outdir / folder if folder else self.outdir
            folder_path.mkdir(parents=True, exist_ok=True)
            path = folder_path / f"{sha[:16]}{ext}"
            path.write_bytes(data)
            self.known[sha[:16]] = path
            return path, True


def download(row, store):
    if row.get("status"):  # rejected by a filter during the search: logged, not downloaded
        return row
    # Yandex results come with several copies of the image; the others have one URL.
    candidates = row.get("_copies") or [(row["image"], row.get("width") or "", row.get("height") or "")]
    status = ""
    for url, width, height in candidates:
        data, ctype, status = fetch(url, row.get("url"))
        if data is None:
            continue
        sha = hashlib.sha256(data).hexdigest()
        ext = sniff_ext(data) or EXT.get(ctype) or mimetypes.guess_extension(ctype) or ".img"
        path, new = store.save(data, sha, ext, row.get("folder") or "")
        folder = path.parent.relative_to(store.outdir).as_posix()
        out = {**row, "image": url, "width": width or "", "height": height or "",
               "folder": "" if folder == "." else folder,
               "file": path.name, "bytes": len(data), "sha256": sha,
               "status": "ok" if new else "duplicate"}
        if url != row["image"]:
            out["source"] = f"{row.get('source') or ''} copy".strip()
        return out
    return {**row, "status": status}


def main():
    for stream in (sys.stdout, sys.stderr):  # avoid crashes on non-UTF-8 consoles or redirected output
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queries", nargs="*", help="search queries")
    ap.add_argument("-f", "--file",
                    help="text file with one query per line; a [folder] line sends the queries after it "
                         "to that subfolder of the output folder; lines that start with # are comments")
    ap.add_argument("-o", "--out", default="images", help="output folder (default: images)")
    ap.add_argument("--backend", choices=["bing", "duckduckgo", "searxng", "yandex"], default="bing",
                    help="search backend (default: bing, 35 images per page; duckduckgo gives ~100 per page; "
                         "searxng uses the instance at --searxng-url; yandex gives 30 per page)")
    ap.add_argument("--pages", type=int, default=30, help="max result pages per query (default: 30)")
    ap.add_argument("--target", type=int, default=0,
                    help="stop a query when it has found this many new images (default: 0, no limit); "
                         "not all of them download, so set it above the number you need")
    ap.add_argument("--by-query", action="store_true",
                    help="put the images of each query that has no [folder] into a subfolder named after the query")
    ap.add_argument("--exclude", default="",
                    help="regular expression, case ignored: a result whose title or page address matches "
                         "is logged as filtered and not downloaded")
    ap.add_argument("--similar", type=int, default=0,
                    help="yandex only: also take the similar images of the first N results of each query "
                         "(about 30 per result; default: 0); with --target, only while the query is below it")
    ap.add_argument("--similar-pages", type=int, default=1,
                    help="yandex only: pages of about 30 similar images to read for each of those results "
                         "(default: 1); a page with no new image ends the list early")
    ap.add_argument("--image", action="append", default=[], metavar="FILE_OR_URL",
                    help="yandex only: search by image, take the similar images of this sample; "
                         "can be given more than once (an image: line in the queries file does the same)")
    ap.add_argument("--folder-target", type=int, default=0,
                    help="aim each folder at this many images: its remaining queries share what it still lacks, "
                         "and they are skipped once it is full (default: 0, no limit)")
    ap.add_argument("--rescreen", action="store_true",
                    help="before searching, test the similar images that metadata.csv logs as "
                         "'filtered (similar-title)' against the queries file's current patterns "
                         "(and the blacklist and --exclude), and download those that pass")
    ap.add_argument("--blacklist", action="append", default=[], metavar="FILE",
                    help="file of sites never to download from (domains and /patterns/); can be given more "
                         "than once; blacklist.txt next to the script is always read when it exists")
    ap.add_argument("--region", default="ru-ru",
                    help="DuckDuckGo region, also the SearXNG language: ru-ru becomes ru-RU, wt-wt "
                         "becomes all (default: ru-ru); Bing and Yandex ignore it")
    ap.add_argument("--searxng-url", default="http://localhost:8080",
                    help="SearXNG base URL (default: http://localhost:8080)")
    ap.add_argument("--engines", default="",
                    help="SearXNG only: comma-separated engine names, e.g. \"bing images,flickr\" "
                         "(default: the instance's enabled image engines)")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between page requests (default: 3)")
    ap.add_argument("--threads", type=int, default=8, help="parallel downloads (default: 8)")
    ap.add_argument("--restart", action="store_true",
                    help="search every query again, also those that progress.jsonl in the output folder "
                         "marks as finished; URLs already in its metadata.csv are still not fetched again")
    args = ap.parse_args()

    root = Group()
    queries = [Query(q, Group(safe_folder(q)) if args.by_query else root) for q in args.queries]
    queries += [Query(f"image: {x}", Group(safe_folder(Path(x).stem)) if args.by_query else root, image=x)
                for x in args.image]
    if args.file:
        queries += read_queries(args.file, args.by_query)
    if not queries:
        ap.error("give at least one query or -f FILE")
    exclude = None
    if args.exclude:
        try:
            exclude = re.compile(args.exclude, re.I)
        except re.error as ex:
            ap.error(f"--exclude is not a valid regular expression: {ex}")
    if args.similar and args.backend != "yandex":
        ap.error("--similar needs --backend yandex")
    if any(q.image for q in queries) and args.backend != "yandex":
        ap.error("search by image (--image, image: lines) needs --backend yandex")
    blacklist = Blacklist()
    default_blacklist = Path(__file__).with_name("blacklist.txt")
    for path in ([default_blacklist] if default_blacklist.is_file() else []) + [Path(b) for b in args.blacklist]:
        if not path.is_file():
            ap.error(f"no blacklist file {path}")
        blacklist.load(path)
    if blacklist:
        print(f"Blacklist: {len(blacklist.domains)} domains, {len(blacklist.patterns)} patterns "
              f"from {', '.join(blacklist.files)}")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    similar_of = image_page_of = None
    if args.backend == "searxng":
        page_of = searxng_pager(args.searxng_url, args.region, args.engines)
    elif args.backend == "yandex":
        page_of, similar_of, image_page_of = yandex_pager(outdir)
    else:
        page_of = ddgs_pager(args.backend, args.region)
    progress = Progress(outdir, args.backend, restart=args.restart)
    store = Store(outdir)
    searcher = Searcher(args.pages, args.delay, page_of, similar_of=similar_of, similar=args.similar,
                        target=args.target, exclude=exclude, known=progress.known,
                        similar_pages=args.similar_pages, image_page_of=image_page_of, blacklist=blacklist)
    todo = [q for q in queries if not progress.is_done(q)]
    if len(todo) < len(queries):
        print(f"Resuming: {len(queries) - len(todo)} of {len(queries)} queries are finished already "
              f"(see {progress.progress_path.name}); {len(progress.known)} URLs in {progress.csv_path.name} "
              "are not fetched again.")
    if not todo:
        print("Nothing to do. Use --restart to search all queries again.")

    # One query at a time: search it, then download its images before the next query.
    # The downloads give the search engine a pause, and every finished query is safe
    # on disk if a later one runs into a CAPTCHA.
    results = []
    blocked = None
    try:
        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            if args.rescreen:
                # Similar images that an earlier similar-title pattern rejected: test their
                # logged titles against the patterns of this run, download those that pass.
                groups = {q.folder: q.group for q in queries}
                again = []
                for r in progress.last.values():
                    group = groups.get(r.get("folder") or "")
                    if r.get("status") != "filtered (similar-title)" or group is None:
                        continue
                    row = {k: v for k, v in r.items() if k not in ("file", "bytes", "sha256")}
                    row["status"] = searcher.screen(row, group, True)
                    if not row["status"]:
                        again.append(row)
                print(f"Rescreen: {len(again)} similar images that an earlier pattern rejected pass now; "
                      "downloading...")
                for r in ex.map(lambda r: download(r, store), again):
                    progress.log(r)
                    results.append(r)
            for i, q in enumerate(todo, 1):
                target = None
                if args.folder_target:
                    have = store.count(q.folder)
                    if have >= args.folder_target:
                        print(f"[{q.text}] skipped: folder '{q.folder}' holds {have} images, "
                              f"--folder-target is {args.folder_target}")
                        continue
                    # The folder's remaining queries share what it still lacks, so that the
                    # first deep query does not fill the folder alone.
                    queries_left = sum(1 for o in todo[i - 1:] if o.folder == q.folder)
                    share = -(-(args.folder_target - have) // queries_left)
                    target = min(args.target, share) if args.target else share
                rows = []
                try:
                    searcher.query(q, rows, target)
                except Blocked as err:
                    blocked = err
                wanted = sum(1 for r in rows if not r.get("status"))
                print(f"  query {i}/{len(todo)}: downloading {wanted} images...")
                for r in ex.map(lambda r: download(r, store), rows):
                    progress.log(r)
                    results.append(r)
                if blocked:
                    break
                progress.finish(q, rows)
    finally:
        progress.close()
    if blocked:
        print(f"\nSTOPPED SEARCHING: {blocked}. The script does not try to pass it. The images found\n"
              "so far are saved. Wait some hours, then run the same command again: it resumes with\n"
              "the query that was stopped. A larger --delay makes this less likely.")
    if not searcher.any_results and todo and args.backend == "duckduckgo":
        # ddgs reports an HTTP 403 from i.js as "No results found", so a blocked
        # engine looks the same as an empty search.
        print("\nWARNING: DuckDuckGo returned no images for any query. This usually means it\n"
              "rejected the requests: as of October 2026 its image API needs tokens that\n"
              "only its own page script computes, and ddgs does not send them. Use --backend bing.")
    csv_path = progress.csv_path

    stats = {}
    saved = {}  # folder -> new files
    for r in results:
        key = r["status"].split(":")[0].split(" (")[0]
        stats[key] = stats.get(key, 0) + 1
        if r["status"] == "ok":
            saved[r.get("folder") or ""] = saved.get(r.get("folder") or "", 0) + 1
    print(f"{'Stopped' if blocked else 'Done'}. This run: {stats}")
    if any(q.folder for q in queries):
        print("New images per folder:")
        for folder in dict.fromkeys(q.folder for q in queries):
            print(f"  {folder or '(output folder)'}: {saved.get(folder, 0)}")
    print(f"Images and {csv_path.name} are in {outdir.resolve()}")


if __name__ == "__main__":
    main()
