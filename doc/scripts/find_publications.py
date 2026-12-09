# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
"""Find publications that used Eelbrain and add them to ``doc/publications.bib``

Candidates come from `OpenAlex <https://openalex.org>`_: articles, preprints, reviews and conference papers that mention "eelbrain" in their full text or cite the Eelbrain paper. Every candidate that has not been decided on before is presented for a decision::

    $ python find_publications.py

A published article replaces its preprint in the bibliography without asking. The preprint is identified by its DOI (OpenAlex usually treats a preprint and the published article as one work, even if the title changed), or by an identical title.

Where `Crossref <https://www.crossref.org>`_ knows the DOI, the authors, the year of the issue and the title of conference proceedings are taken from there.

OpenAlex works without an account, but limits anonymous requests when it is busy. To avoid this, store a free `API key <https://openalex.org/settings/api>`_ in ``~/.openalex_key``.

OpenAlex does not index the full text of most paywalled articles, whereas Google Scholar does. To also consider Google Scholar results, store a `SerpApi <https://serpapi.com>`_ key in ``~/.serpapi_key`` and run::

    $ python find_publications.py --scholar

Google Scholar results are matched to OpenAlex works by DOI if their link contains one, and otherwise by title; results without a match can only be rejected, or added to ``publications.bib`` by hand.

The only state is ``publications.bib`` (accepted publications) and ``rejected.json`` (rejected publications, as ``{url: title}``). To remove a publication, delete it from ``publications.bib`` and reject it when it is presented again.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import time
import unicodedata

from eelbrain._utils import ask
from pybtex.database import BibliographyData, Entry, Person, parse_file
import requests


DIR = Path(__file__).absolute().parent
BIB_PATH = DIR.parent / 'publications.bib'
REJECTED_PATH = DIR / 'rejected.json'
OPENALEX_KEY_PATH = Path('~/.openalex_key').expanduser()
SERPAPI_KEY_PATH = Path('~/.serpapi_key').expanduser()
# {reason for considering a work: OpenAlex filter}; W4389142554 is Brodbeck et al. (2023), eLife
OPENALEX_FILTERS = {
    'mentions Eelbrain': 'fulltext.search:eelbrain',
    'cites the Eelbrain paper': 'cites:W4389142554',
}
# {OpenAlex type: (BibTeX type, field for the OpenAlex source)}; works of other types (theses, datasets, peer reviews, ...) are ignored
BIBTEX_TYPES = {
    'article': ('article', 'journal'),
    'preprint': ('article', 'journal'),
    'review': ('article', 'journal'),
    'conference-paper': ('inproceedings', 'booktitle'),
}
PREPRINT_JOURNAL = re.compile('rxiv|ssrn', re.IGNORECASE)
# DOI in a URL, excluding what publishers append ("10.1101/2024.11.01.621536v2.full", "10.1162/imag_a_00072/118936")
URL_DOI = re.compile(r'(10\.\d{4,9}/[^\s?#&]+?)(?:v\d+)?(?:[./](?:full|abstract|short|meta|pdf|epdf|full-text)|/\d+)*(?=$|[?#&])')


def normalize(title: str) -> str:
    "Reduce a title to a form that is comparable across sources"
    title = unicodedata.normalize('NFKD', re.sub(r'<[^>]+>', '', title))
    return re.sub(r'[^a-z0-9]+', '', title.lower())


def url_doi(url: str) -> str:
    "DOI contained in a URL (``''`` if there is none)"
    match = URL_DOI.search(url.lower())
    if match:
        return match.group(1)
    return ''


def version_dois(work: dict) -> set[str]:
    "DOIs of all versions of an OpenAlex work (such as the preprint and the published article)"
    dois = {url_doi(location['landing_page_url'] or '') for location in work['locations']}
    dois.discard('')
    return dois


def openalex_works(filter_: str) -> list[dict]:
    "All OpenAlex works matching ``filter_``"
    works = []
    cursor = '*'
    while True:
        params = {
            'filter': filter_,
            'select': 'id,doi,title,publication_year,type,authorships,biblio,primary_location,locations',
            'per-page': 200,
            'cursor': cursor,
        }
        if OPENALEX_KEY_PATH.exists():
            params['api_key'] = OPENALEX_KEY_PATH.read_text().strip()
        response = requests.get('https://api.openalex.org/works', params=params, timeout=60)
        retry_after = int(response.headers.get('Retry-After', 0))
        if response.status_code == 429 and retry_after <= 60:
            print(f"OpenAlex rate limit, retrying in {retry_after} s")
            time.sleep(retry_after)
            continue
        response.raise_for_status()
        content = response.json()
        works.extend(content['results'])
        cursor = content['meta']['next_cursor']
        if len(content['results']) < 200:
            return works


def scholar_results() -> list[dict]:
    "Google Scholar results that mention Eelbrain"
    api_key = SERPAPI_KEY_PATH.read_text().strip()
    results = []
    start = 0
    while True:
        params = {'engine': 'google_scholar', 'q': '"eelbrain"', 'as_ylo': 2015, 'as_vis': 1, 'hl': 'en', 'start': start, 'num': 20, 'api_key': api_key}
        response = requests.get('https://serpapi.com/search.json', params=params, timeout=60)
        response.raise_for_status()
        content = response.json()
        results.extend(content['organic_results'])
        start += 20
        if start >= content['search_information']['total_results']:
            return results


def crossref_work(doi: str) -> dict:
    "Crossref record for a DOI (``{}`` if Crossref does not know the DOI, as for arXiv)"
    response = requests.get(f'https://api.crossref.org/works/{doi}', timeout=60)
    if response.status_code == 404:
        return {}
    response.raise_for_status()
    return response.json()['message']


def bibtex_entry(work: dict) -> Entry:
    "Convert an OpenAlex work to a BibTeX entry, with details from Crossref where available"
    bibtex_type, source_field = BIBTEX_TYPES[work['type']]
    crossref = {}
    if work['doi']:
        crossref = crossref_work(work['doi'].removeprefix('https://doi.org/'))
    # the bibliography style changes titles to lower case, except for text in braces
    fields = {'title': re.sub(r'\b(\w+[A-Z]\w*)\b', r'{\1}', re.sub(r'<[^>]+>', '', work['title']))}
    location = work['primary_location'] or {}
    source = location.get('source')
    if source:
        # "bioRxiv (Cold Spring Harbor Laboratory)"
        fields[source_field] = re.sub(r' \([^)]+\)$', '', source['display_name'])
    # OpenAlex names the conference series; Crossref has the title of the proceedings (last, after a book series)
    if bibtex_type == 'inproceedings' and crossref.get('container-title'):
        fields['booktitle'] = crossref['container-title'][-1]
    biblio = work['biblio']
    if biblio['volume']:
        fields['volume'] = biblio['volume']
    if biblio['issue']:
        fields['number'] = biblio['issue']
    first_page, last_page = biblio['first_page'], biblio['last_page']
    if first_page and last_page and first_page != last_page:
        # OpenAlex splits an eLocator such as "ENEURO.0055-25.2025" into two pages
        if first_page.isdigit() and last_page.isdigit():
            fields['pages'] = f"{first_page}--{last_page}"
    elif first_page:
        fields['pages'] = first_page
    # OpenAlex has the year of the first (online) publication, which can precede the year of the issue
    if 'published-print' in crossref:
        fields['year'] = str(crossref['published-print']['date-parts'][0][0])
    elif work['publication_year']:
        fields['year'] = str(work['publication_year'])
    if work['doi']:
        fields['doi'] = work['doi'].removeprefix('https://doi.org/')
    else:
        fields['url'] = location.get('landing_page_url') or work['id']
    entry = Entry(bibtex_type, fields)
    # OpenAlex has full names, in which family names like "Van Hirtum" or "Lambon Ralph" are ambiguous
    crossref_authors = crossref.get('author', [])
    if crossref_authors and all('family' in author for author in crossref_authors):
        for author in crossref_authors:
            entry.add_person(Person(first=author.get('given', ''), last=author['family']), 'author')
    else:
        for authorship in work['authorships']:
            entry.add_person(Person(authorship['raw_author_name']), 'author')
    return entry


def save(bib: BibliographyData, rejected: dict[str, str]) -> None:
    out = bib.to_bytes('bibtex')
    # Fix escape-char bug in PybTex
    for bad_char in [br'\&', b'_']:
        out = out.replace(b'\\' + bad_char, bad_char)
    BIB_PATH.write_bytes(out)
    REJECTED_PATH.write_text(json.dumps(rejected, indent=1, ensure_ascii=False) + '\n')


def find_publications(scholar: bool) -> None:
    bib = parse_file(BIB_PATH, 'bibtex')
    rejected = json.loads(REJECTED_PATH.read_text())
    bib_keys = {normalize(entry.fields['title']): key for key, entry in bib.entries.items()}  # {title: key}
    bib_dois = {entry.fields['doi'].lower(): key for key, entry in bib.entries.items() if 'doi' in entry.fields}  # {DOI: key}
    rejected_titles = {normalize(title) for title in rejected.values()}

    works = {}  # {OpenAlex ID: work}
    reasons = {}  # {OpenAlex ID: [reason, ...]}
    for reason, filter_ in OPENALEX_FILTERS.items():
        for work in openalex_works(filter_):
            works[work['id']] = work
            reasons.setdefault(work['id'], []).append(reason)
    # Published versions of the preprints in the bibliography: OpenAlex finds a work by the DOI of any of its versions
    preprint_dois = [doi for doi, key in bib_dois.items() if PREPRINT_JOURNAL.search(bib.entries[key].fields.get('journal', ''))]
    for i in range(0, len(preprint_dois), 50):
        for work in openalex_works(f"doi:{'|'.join(preprint_dois[i:i + 50])}"):
            works.setdefault(work['id'], work)
            reasons.setdefault(work['id'], ['has the DOI of a preprint in the bibliography'])
    unmatched_scholar_results = []
    if scholar:
        known_titles = {*bib_keys, *rejected_titles, *(normalize(work['title']) for work in works.values())}
        known_dois = set(bib_dois).union(*map(version_dois, works.values()))
        for result in scholar_results():
            title = normalize(result['title'])
            doi = url_doi(result['link'])
            if title in known_titles or doi in known_dois:
                continue
            # Google Scholar often lists a work under a different title than OpenAlex, so the DOI is more reliable
            matches = []
            if doi:
                matches = openalex_works(f'doi:{doi}')
            if not matches:
                # punctuation has a special meaning in OpenAlex filters
                words = re.sub(r'[^\w\s]', ' ', result['title'])
                matches = [work for work in openalex_works(f'title.search:{words}') if normalize(work['title']) == title]
            if matches:
                works[matches[0]['id']] = matches[0]
                reasons[matches[0]['id']] = ['Google Scholar result']
            else:
                unmatched_scholar_results.append(result)

    # Published versions first, so that they take precedence over preprints with the same title
    try:
        for work in sorted(works.values(), key=lambda work: (work['type'] == 'preprint', work['publication_year'] or 0)):
            key = work['id'].rsplit('/', 1)[1]
            title = normalize(work['title'])
            doi = (work['doi'] or '').removeprefix('https://doi.org/')
            if work['type'] not in BIBTEX_TYPES:
                continue
            # Entries for this version of the work, and for other versions (or the same title)
            same_keys = {key, bib_dois.get(doi)}.intersection(bib.entries)
            other_keys = {bib_keys.get(title), *map(bib_dois.get, version_dois(work))}.intersection(bib.entries) - same_keys
            preprint_keys = {other_key for other_key in other_keys if PREPRINT_JOURNAL.search(bib.entries[other_key].fields.get('journal', ''))}
            if work['type'] == 'preprint':
                preprint_keys = set()
            for preprint_key in preprint_keys:
                print(f"Removing preprint: {bib.entries[preprint_key].fields['title']}\n  published as: {work['title']}")
                del bib.entries[preprint_key]
            if same_keys or other_keys - preprint_keys:
                continue
            elif not preprint_keys and (work['id'] in rejected or title in rejected_titles):
                continue
            entry = bibtex_entry(work)
            if not preprint_keys:
                authors = [authorship['raw_author_name'] for authorship in work['authorships']]
                if len(authors) > 4:
                    authors[3:-1] = ['...']
                source_name = entry.fields.get('journal') or entry.fields.get('booktitle')
                print(f"{work['type'].replace('-', ' ')}:")
                print(f"{work['title']}")
                print(f"{', '.join(authors)} ({work['publication_year']})")
                print(f"Source: {source_name}")
                print(f"Found:  {' and '.join(reasons[work['id']])}")
                print(work['doi'] or entry.fields['url'])
                response = ask("Add?", {'y': 'Include in bibliography', 'n': 'Reject', 's': 'Skip (ask again next time)', 'x': 'Abort selection'})
                print()
                if response == 'x':
                    return
                elif response == 's':
                    continue
                elif response == 'n':
                    rejected[work['id']] = work['title']
                    rejected_titles.add(title)
                    continue
            bib.add_entry(key, entry)
            bib_keys[title] = key
            if doi:
                bib_dois[doi] = key
        for result in unmatched_scholar_results:
            print(f"\n{result['title']}\n{result['publication_info']['summary']}\n{result['link']}")
            response = ask(f"Not found in OpenAlex (to include it, add it to {BIB_PATH.name} by hand). Show again next time?", {'y': 'Show again', 'n': 'Reject', 'x': 'Abort selection'})
            if response == 'x':
                return
            elif response == 'n':
                rejected[result['link']] = result['title']
    finally:
        save(bib, rejected)


if __name__ == '__main__':
    parser = ArgumentParser(description="Find publications that used Eelbrain")
    parser.add_argument('--scholar', action='store_true', help="Also consider Google Scholar results (requires a SerpApi key)")
    args = parser.parse_args()
    find_publications(args.scholar)
