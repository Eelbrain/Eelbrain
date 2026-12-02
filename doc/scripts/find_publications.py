# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
"""Find publications that used Eelbrain and add them to ``doc/publications.bib``

Candidates come from `OpenAlex <https://openalex.org>`_: articles, preprints, reviews and conference papers that mention "eelbrain" in their full text or cite the Eelbrain paper. Every candidate that has not been decided on before is presented for a decision::

    $ python find_publications.py

A published article replaces a preprint with the same title that is already in the bibliography without asking.

OpenAlex works without an account, but limits anonymous requests when it is busy. To avoid this, store a free `API key <https://openalex.org/settings/api>`_ in ``~/.openalex_key``.

OpenAlex does not index the full text of most paywalled articles, whereas Google Scholar does. To also consider Google Scholar results, store a `SerpApi <https://serpapi.com>`_ key in ``~/.serpapi_key`` and run::

    $ python find_publications.py --scholar

Google Scholar results are matched to OpenAlex works by title; results without a match can only be rejected, or added to ``publications.bib`` by hand.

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


def normalize(title: str) -> str:
    "Reduce a title to a form that is comparable across sources"
    title = unicodedata.normalize('NFKD', re.sub(r'<[^>]+>', '', title))
    return re.sub(r'[^a-z0-9]+', '', title.lower())


def openalex_works(filter_: str) -> list[dict]:
    "All OpenAlex works matching ``filter_``"
    works = []
    cursor = '*'
    while True:
        params = {
            'filter': filter_,
            'select': 'id,doi,title,publication_year,type,authorships,biblio,primary_location',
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


def bibtex_entry(work: dict) -> Entry:
    "Convert an OpenAlex work to a BibTeX entry"
    bibtex_type, source_field = BIBTEX_TYPES[work['type']]
    # the bibliography style changes titles to lower case, except for text in braces
    fields = {'title': re.sub(r'\b(\w+[A-Z]\w*)\b', r'{\1}', re.sub(r'<[^>]+>', '', work['title']))}
    location = work['primary_location'] or {}
    source = location.get('source')
    if source:
        # "bioRxiv (Cold Spring Harbor Laboratory)"
        fields[source_field] = re.sub(r' \([^)]+\)$', '', source['display_name'])
    biblio = work['biblio']
    if biblio['volume']:
        fields['volume'] = biblio['volume']
    if biblio['issue']:
        fields['number'] = biblio['issue']
    if biblio['first_page'] and biblio['last_page'] and biblio['first_page'] != biblio['last_page']:
        fields['pages'] = f"{biblio['first_page']}--{biblio['last_page']}"
    elif biblio['first_page']:
        fields['pages'] = biblio['first_page']
    if work['publication_year']:
        fields['year'] = str(work['publication_year'])
    if work['doi']:
        fields['doi'] = work['doi'].removeprefix('https://doi.org/')
    else:
        fields['url'] = location.get('landing_page_url') or work['id']
    entry = Entry(bibtex_type, fields)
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
    bib_dois = {entry.fields['doi'].lower() for entry in bib.entries.values() if 'doi' in entry.fields}
    rejected_titles = {normalize(title) for title in rejected.values()}

    works = {}  # {OpenAlex ID: work}
    reasons = {}  # {OpenAlex ID: [reason, ...]}
    for reason, filter_ in OPENALEX_FILTERS.items():
        for work in openalex_works(filter_):
            works[work['id']] = work
            reasons.setdefault(work['id'], []).append(reason)
    unmatched_scholar_results = []
    if scholar:
        known_titles = {*bib_keys, *rejected_titles, *(normalize(work['title']) for work in works.values())}
        for result in scholar_results():
            title = normalize(result['title'])
            if title in known_titles:
                continue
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
            if work['type'] not in BIBTEX_TYPES or key in bib.entries or doi in bib_dois or work['id'] in rejected or title in rejected_titles:
                continue
            elif title in bib_keys:
                old_entry = bib.entries[bib_keys[title]]
                if work['type'] == 'preprint' or not PREPRINT_JOURNAL.search(old_entry.fields.get('journal', '')):
                    continue
                print(f"Replacing preprint with published version: {work['title']}")
                del bib.entries[bib_keys[title]]
            else:
                authors = [authorship['raw_author_name'] for authorship in work['authorships']]
                if len(authors) > 4:
                    authors[3:-1] = ['...']
                entry = bibtex_entry(work)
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
            bib.add_entry(key, bibtex_entry(work))
            bib_keys[title] = key
        # Google Scholar often lists a work under a different title than OpenAlex
        for result in unmatched_scholar_results:
            print(f"\n{result['title']}\n{result['publication_info']['summary']}\n{result['link']}")
            response = ask(f"Not found in OpenAlex under this title (to include it, add it to {BIB_PATH.name} by hand). Show again next time?", {'y': 'Show again', 'n': 'Reject', 'x': 'Abort selection'})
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
