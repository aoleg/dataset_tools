# Image search downloader

`ddg_images.py` runs image searches on Bing or DuckDuckGo through the [ddgs](https://pypi.org/project/ddgs/) package, on a [SearXNG](https://docs.searxng.org/) instance through its JSON API, or on Yandex Images. It goes through the result pages and downloads every image it finds into one folder, or into one subfolder for each group of queries. A CSV file records each image with its source page and the download result. Use it to collect raw material for a dataset, which you then sort and caption.

## Install

It needs Python 3.10 or newer. On Windows, run `install.bat`. It creates the shared `..\venv` folder when it is missing and installs `requirements.txt` into it. The virtual environment is shared by all tools of this repository: it is the `venv` folder in the repository root, next to the tool folders, and each tool's `install.bat` installs only its own dependencies into it.

Without `install.bat`, install the one package yourself:

```
pip install ddgs
```

Only the Bing and DuckDuckGo backends need `ddgs`. The SearXNG and Yandex backends need no package. A SearXNG instance must allow JSON output. See [SearXNG](#searxng).

## Usage

On Windows, use `run.bat`. It runs the script with the venv Python and passes all arguments to it unchanged. Relative paths, for `-f` and `-o`, are relative to the current folder.

```
run.bat "query one" "query two" -o posters
run.bat -f queries.txt -o posters --pages 30
run.bat "historic poster" --backend searxng
run.bat "historic poster" --backend searxng --engines "bing images,flickr,wikicommons.images"
run.bat -f queries.txt -o posters --backend yandex --target 80 --similar 5
```

Elsewhere, or with the package installed yourself, use `python ddg_images.py` with the same arguments.

`run.bat` pauses at the end when it is started by double-click, or when the script fails. PowerShell starts a `.bat` file in the same way as Explorer, so it also pauses there. Set `NOPAUSE=1` to prevent this.

Give the queries on the command line, in a text file with one query per line (`-f`), or both. The file can be UTF-8 or the Windows Cyrillic code page (cp1251) that Notepad writes as "ANSI". See [Queries file](#queries-file) for subfolders.

| option | default | meaning |
|---|---|---|
| `-f`, `--file` | none | text file with one query per line; see [Queries file](#queries-file) |
| `-o`, `--out` | `images` | output folder; it is created if it does not exist |
| `--backend` | `bing` | `bing` (about 35 images per page), `duckduckgo` (about 100 per page, but see [DuckDuckGo returns nothing](#duckduckgo-returns-nothing)), `searxng` (the instance at `--searxng-url`) or `yandex` (30 per page, see [Yandex](#yandex)) |
| `--pages` | 30 | maximum number of result pages per query |
| `--target` | 0 | stop a query when it has found this many new images; 0 means no limit |
| `--by-query` | off | put the images of each query that has no `[folder]` into a subfolder named after the query |
| `--exclude` | none | regular expression, case ignored; a result whose title or page address matches is logged as filtered and not downloaded |
| `--similar` | 0 | Yandex only: also take the similar images of the first N results of each query, about 30 for each result |
| `--similar-pages` | 1 | Yandex only: pages of about 30 similar images to read for each of those results; a page with no new image ends the list early |
| `--image` | none | Yandex only: search by image, a file or an image URL; can be given more than once; see [Search by image](#search-by-image) |
| `--folder-target` | 0 | aim each folder at this many saved images; see [Folder target](#folder-target) |
| `--rescreen` | off | before searching, test the similar images that `metadata.csv` logs as `filtered (similar-title)` against the current patterns, and download those that pass; see [Yandex](#yandex) |
| `--blacklist` | none | another file of sites never to download from; can be given more than once; see [Blacklist](#blacklist) |
| `--region` | `ru-ru` | search region, for example `us-en` or `de-de`; DuckDuckGo uses it as it is, SearXNG as its language (`ru-ru` becomes `ru-RU`, `wt-wt` becomes `all`), Bing and Yandex ignore it |
| `--searxng-url` | `http://localhost:8080` | base URL of the SearXNG instance |
| `--engines` | all enabled | SearXNG only: comma-separated engine names, as SearXNG shows them in Preferences, Engines, Images |
| `--delay` | 3 | seconds between search requests; the real wait is a random value between this and twice this |
| `--threads` | 8 | number of parallel downloads |
| `--restart` | off | search every query again, also the ones that an earlier run into the same output folder finished; see [Resume](#resume) |

Safe search is always off.

`--target` counts the image addresses that a query finds, not the files that download. Some downloads fail and some files are duplicates, so set it above the number of images that you need. Each query has its own count: three queries in one `[folder]` with `--target 80` can bring up to 240 images into it.

## Queries file

The simplest file has one query on each line. Empty lines and lines that start with `#` are ignored.

A line `[name]` starts a group. The images of all queries after it, up to the next `[name]` line, go into the subfolder `name` of the output folder. Use it to collect several subjects in one run, each in its own folder, and to give one subject several queries. An empty `[]` sends the queries after it to the output folder itself again.

```
# two subjects, two queries each
[posters]
historic poster
vintage travel poster

[maps]
old city map
antique map engraving
```

Characters that Windows does not allow in a folder name are replaced by `_`. With `--by-query`, a query that is not in a group gets a subfolder named after the query.

An image is saved once in an output folder. When two groups find the same image, the first group gets the file, and the row of the second is marked `duplicate` in `metadata.csv`. At the end the script prints the number of new images in each folder.

A line `image: FILE_OR_URL` in a group is a search by image instead of a text query; its similar images go into the group's folder. See [Search by image](#search-by-image).

A line `similar-title: PATTERN` in a group is a regular expression (case ignored) for `--similar`: a similar image is kept only when the title of its page matches. See [Yandex](#yandex).

## What it does

1. **Search.** For each query, the script requests page 1, 2, 3 and so on, up to `--pages`. It stops a query early when a page has no URL that the query did not already return, because the engine then repeats its last page. With `--target`, it also stops when the query has found that many new images. A "No results" answer also ends the query. On other errors it waits and tries again, three times in total, then goes to the next query.
2. **Deduplicate URLs.** An image URL that an earlier page or query already returned is not downloaded again. This includes the URLs in `metadata.csv` from earlier runs into the same output folder, except the ones that failed with an error.
3. **Filter.** A result from a blacklisted site is not downloaded, and neither is one whose title or page address matches `--exclude`. It stays in the log with the status `filtered (blacklist)` or `filtered (exclude)`, so you can check what was removed.
4. **Download.** When the search of a query is done, its images are downloaded in parallel, before the search of the next query starts. The downloads give the search engine a pause: the time they take counts towards `--delay`. Each request sends the result page as the referrer, because some sites refuse image requests without one. A response is rejected if it is not an image or is smaller than 2 KB.
5. **Deduplicate content.** Each file is named by the first 16 hex characters of the SHA-256 of its content, for example `29aa5d031150b92e.jpg`. The extension comes from the content type that the server sends. The same image from two different URLs gives the same name, so it is saved once and the second copy is marked `duplicate`. This also holds across the subfolders of the output folder, and for files that an earlier run saved there.
6. **Log.** `metadata.csv` in the output folder gets one row for each URL, including the failed and the filtered ones, as soon as its download is done. When all images of a query are done, the query is added to `progress.jsonl`. See [Resume](#resume).

## metadata.csv

The file is UTF-8 with a BOM, so Excel opens Cyrillic text correctly.

| column | content |
|---|---|
| `query`, `page` | the query and the result page that found the image; `page` is `similar` for a Yandex similar image |
| `folder` | the subfolder that holds the file, empty for the output folder itself; for a `duplicate`, the folder of the copy that was saved first |
| `title` | the title of the search result |
| `image` | the image URL that was downloaded; with Yandex, this can be one of the copies |
| `url` | the page that shows the image |
| `source` | the source that the engine reports, if any; with SearXNG, the engines that found the image; with Yandex, `yandex`, `yandex similar` or `yandex image` (search by image), with ` copy` added when another copy than the one of the result page was downloaded |
| `width`, `height` | the size that the engine reports; this can differ from the downloaded file |
| `file` | the saved file name, empty if the download failed |
| `bytes`, `sha256` | size and hash of the downloaded data |
| `status` | `ok`, `duplicate`, `too small (N bytes)`, `not an image (type)`, `filtered (blacklist)`, `filtered (exclude)`, `filtered (similar-title)`, or `error: ...` |
| `found_image` | the image URL that the search returned; it differs from `image` when a Yandex copy was downloaded |

At the end the script prints a count for each status in this run.

A new run into the same output folder adds its rows to the end of the file. A `metadata.csv` with other columns, from an older version of the script, stops the run with a message: rename or move it first.

## Resume

A run can stop before it is done: a CAPTCHA, a network failure, Ctrl+C, or a reboot. Run the same command again, with the same output folder, and it goes on from there:

- The queries in `progress.jsonl` are finished, and the script skips them. A query counts as finished for one backend and one folder: the same query with another `--backend` is searched again.
- The query that was stopped is searched again from page 1. Results that are already in `metadata.csv` are not downloaded again, but they count towards the `--target` of that query.
- URLs that failed with an `error: ...` status are tried again when a search returns them again. The other statuses are final.

The progress file does not record `--pages`, `--target` or `--similar`. To search finished queries again with other values, for example more pages, add `--restart`. URLs already in `metadata.csv` are still not downloaded again. To start from nothing, use a new output folder.

## Notes

- A second run into the same folder does not download the URLs in `metadata.csv` again, and it does not save a file whose content it already has, because the file names come from the content. See [Resume](#resume).
- At the default delay, each page waits 3 to 6 seconds, less the time that the downloads of the previous query took.
- Search engines limit automated requests. If you get many errors, increase `--delay`.
- The script removes the `Connection: keep-alive` header from the ddgs DuckDuckGo engine. Some ddgs versions send it, HTTP/2 does not allow it, and every DuckDuckGo request then fails with "malformed headers". Tested with ddgs 9.16.0.
- Image URLs with non-Latin characters, for example on `.рф` domains, are converted before the download: the host to its IDNA form (`xn--...`), the rest to percent-encoding.
- Downloads from Wikimedia (`upload.wikimedia.org`) use a user agent that names the tool and the repository, as the [Wikimedia User-Agent policy](https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy) requires. All other downloads use a browser user agent.
- On HTTP 429 (Too Many Requests) the script waits for the time that the server gives in `Retry-After` (at most 60 seconds) and tries again, three times in total.
- Some sites fail with `CERTIFICATE_VERIFY_FAILED`, usually because they send an incomplete certificate chain or use a certificate authority that Python does not trust. The script does not turn off certificate checks; these images are skipped and logged.
- Some sites refuse direct image downloads with HTTP 403. These are logged as errors.
- The downloaded images belong to their owners. Check the license before you use them.

## DuckDuckGo returns nothing

As of October 2026, `--backend duckduckgo` finds no images: every query shows `0 results` on page 1. The script then prints a warning. Use the Bing backend.

The cause is on the DuckDuckGo side. Its image API (`duckduckgo.com/i.js`) now expects extra parameters (`jsa`, `jsa_hash`, `dp`, `j_id`) that the script of its own search page computes in the browser. ddgs 9.16.0, the newest version at that time, does not send them. DuckDuckGo then answers 403 and marks the client as a bot, and ddgs reports this as "No results found". A normal browser on the same computer gets results, so the block is against the client, not the IP address. The backend may work again if a later ddgs version supports the new parameters.

## Yandex

`--backend yandex` reads the result pages of Yandex Images (`ya.ru`) directly. Each page has 30 results. It needs no package and no account. Tested on 2026-12-03.

**Copies.** For each result, Yandex lists other copies of the same image. Most of them are stored on Yandex servers, and they are often larger than the copy on the site that the result names: in a test page, a listed copy was larger for 24 of 30 results. The script tries a copy that is at least 20 % larger first, then the copy on the named site, then smaller copies. So a dead link or a site that refuses the download does not lose the image. A copy with another aspect ratio is a crop and is not used. The copies on Yandex servers have the stated size in pixels, but Yandex can compress them again.

**Similar images.** In the browser, a click on a result opens a panel of similar images. `--similar N` reads this panel for the first N results of each query, about 30 images for each result, and `--similar-pages M` reads M pages of it. In a test, 12 pages gave 360 different images with no end in sight. The similar images are related to the result and to the query, but they drift: in a test, about one third of them showed another subject. Two things control that:

- `--exclude PATTERN` removes results by title, for the search results and for the similar images.
- A `similar-title: PATTERN` line in a group of the queries file keeps a similar image only when the title of its page matches. Use a pattern that names the subject of the group, for example `similar-title: poster|plakat`.

Page titles are a weak signal: a similar image often shows the subject under a title that does not name it. Prefer a wide pattern, and keep `--exclude` and the blacklist for what must stay out. After you widen a pattern, `--rescreen` tests the similar images that the old pattern rejected, by their logged titles, and downloads those that pass now.

With `--target`, the script reads similar images only while the query is below its target. Without it, it reads them for the first N results of every query.

## Search by image

Yandex can search with an image instead of words: the camera button of its web page. `--image FILE_OR_URL`, or a line `image: FILE_OR_URL` in a queries file, does the same. The script uploads the image once and then reads the pages of its similar images, 40 on each page, up to `--pages`. In a test, 8 pages gave 320 different images. An image URL is downloaded first and then uploaded.

A relative file name is looked up in the current folder, then next to the queries file, then anywhere in the output folder. So the name of a file that an earlier run saved, such as `image: 5cb8a111c80f04b3.jpg`, is enough. The similar images of a search by image get no second round of similar images.

## Blacklist

`blacklist.txt` next to the script lists AI image generators and their image hosts, for example Yandex Shedevrum. The script reads it on every run and never downloads from these sites. `--blacklist FILE` adds the rules of another file, for example a list of stock photo previews and shops.

One rule per line. A domain blocks itself and all its subdomains. `/pattern/` blocks every URL that the regular expression matches, case ignored. Text after whitespace and `#` is a comment. A result is blocked when its image URL, its page, or any copy of it that Yandex lists matches a rule. The script prints the number of rules it read.

## Folder target

`--folder-target N` aims each folder of a queries file at N saved images. Before each query, the script counts the files in its folder; the folder's remaining queries share what it still lacks, so each query gets a target of its own (the lower of that share and `--target`). When the folder is full, its remaining queries are skipped, and they are not marked finished: a later run with a higher target searches them.

**CAPTCHA.** Yandex limits automated requests and then answers with a CAPTCHA. The script does not try to pass it. It stops all searching, says so, and downloads the images that it found up to then. Wait some hours, then run the same command again: it goes on with the query that was stopped (see [Resume](#resume)). A larger `--delay` makes a CAPTCHA less likely. Yandex offers a paid [Search API](https://aistudio.yandex.ru/docs/en/search-api/concepts/image-search) for automated image search; that API has no similar images, and this script does not use it.

## SearXNG

[SearXNG](https://docs.searxng.org/) is a metasearch engine that you can run on your own computer. It sends each query to many image engines at once, for example Bing, Flickr, Wikimedia Commons, Openverse and DeviantArt, and merges the results. With `--backend searxng`, the script asks your instance through its JSON API and pages through the results like with the other backends.

### Allow JSON output

By default SearXNG allows only HTML output, and the script then stops with "refused format=json (HTTP 403)". To allow JSON:

1. Open the `settings.yml` of your instance. In the official Docker setup it is in the folder that is mounted as `/etc/searxng`.
2. Find the `search:` section and add `json` to `formats`. If the file has no `formats` list, add one:

   ```yaml
   search:
     formats:
       - html
       - json
   ```

   If `search:` already exists, add only the `formats` lines under it. A second `search:` key replaces the first one.
3. Restart SearXNG, for example `docker restart searxng` or `docker compose restart`.
4. Check it: open `http://localhost:8080/search?q=test&categories=images&format=json` in a browser. You must get JSON text, not "Forbidden".

Only do this on an instance that is not reachable from the internet. A public instance with JSON output is easy to use for automated scraping.

If the script gets HTTP 429 (Too Many Requests), the SearXNG limiter is on. Turn it off for a private instance (`server: limiter: false` in `settings.yml`), or add `127.0.0.1` to `pass_ip` in `limiter.toml`.

### Engines

The script uses the image engines that are enabled in your instance, unless you give `--engines`. With `--engines`, only the named engines are asked, and these can include engines that are disabled in the SearXNG preferences. For example, `--engines "yandex images"` works on an instance where Yandex is off. When an engine does not answer, the script prints its name and the reason that SearXNG gives, once per run. Typical reasons are a CAPTCHA, "too many requests" or "access denied". The DuckDuckGo engine of SearXNG is blocked for the same reason as the DuckDuckGo backend of this script.

The engine names differ between SearXNG versions. For example, a 2026.7 instance has `google cse images` and no `google images`. SearXNG ignores a name that it does not know and then asks its general web engines, which return no images. So the script checks the names of `--engines` against the instance first, and stops with the list of its image engines when a name is wrong.

Do not use `yandex images` through SearXNG for more than one page: in a test on 2026-12-03 it returned page 1 and then a CAPTCHA, and SearXNG suspended the engine for an hour. Use `--backend yandex`.

The number of results per page depends on the engines. SearXNG removes duplicate results across engines, and the script removes duplicate URLs across pages and queries.

In a test on 2026-10-02 with three queries for historic photographs and 3 pages each, SearXNG found 1,339 unique image URLs, against about 260 from the Bing backend for 30 pages. Google Images supplied 866 of them. The stock photo engines (Pexels, Unsplash, Art Institute of Chicago) return mostly unrelated images for such queries; leave them out with `--engines`, for example `--engines "google images,bing images,yandex images,wikicommons.images,flickr"`.

### Pace

Each page request goes to every selected engine, so SearXNG sends many more upstream requests than one backend does. After that test run, Google answered "access denied" and SearXNG suspended its Google engine. SearXNG retries a suspended engine after a few minutes, for an "access denied" after 180 seconds by default, but Google can keep refusing for longer. For long runs, use a larger `--delay`, for example 10, and watch the "did not answer" lines.

## Sidecars for captioning

`sidecars.py` writes the search text of each downloaded image into `<stem>.txt` next to the image, for a captioning model to use as metadata. TagGUI, for example, puts the text of `<stem>.txt` into its prompt as `{tags}`. The script reads only `metadata.csv` and needs no package. Run it when the downloads into the folder are done:

```
..\venv\Scripts\python.exe sidecars.py posters
..\venv\Scripts\python.exe sidecars.py posters --dry-run
```

| option | meaning |
|---|---|
| `--overwrite` | replace sidecars that exist; by default the script keeps them |
| `--dry-run` | count, show the first five sidecars, and write nothing |
| `--ext` | sidecar extension, `.txt` by default |

A sidecar has one line for each search that found the image, in the form `query,folder,page,title`:

```
vintage travel poster,posters,3,Travel Poster Collection, Railway Art, 1930s
historic poster,posters,similar,Railway posters of the 1930s
```

- The `ok` row of the image comes first, then its `duplicate` rows: other searches that found the same content. A line with the same query, folder and title as an earlier line is left out, also when the page differs.
- `folder` is the folder of the query's group. A `duplicate` row logs the folder of the earlier copy; when the query has other rows in `metadata.csv`, all in one folder, the script uses that folder.
- A search by image gets the query `search by image`. The path or URL of the sample image is not written.
- Line breaks, tabs and runs of spaces become one space. The title is the last field and keeps its commas. A comma in the query or the folder becomes a semicolon, so the first three commas of a line are always the separators.
- Rows with other statuses (filtered, failed, not an image) have no file and get no sidecar.

The script finds each file by its name anywhere in the output folder. An image that you moved to another subfolder gets its sidecar where it is now, and an image that you deleted gets none. The `folder` field still names the group of the search, not the folder that the image is in now. At the end the script prints the number of sidecars written, the number kept because they exist, and the number of images that are no longer in the folder.

The other tools of this repository treat `<stem>.txt` as a caption. `deduplicate`, `classify` and `pipeline` move or copy it with its image. The TagGUI command-line captioner reads it for `{tags}`, then replaces it with the new caption and keeps the original in `<folder>_backup`. `deduplicate` also prefers a copy with a caption when two copies are equal, and copies a caption next to a kept copy that has none. To keep the search text out of the folders that you deduplicate against, write the sidecars after `deduplicate`.
