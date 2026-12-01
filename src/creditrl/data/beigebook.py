"""Phase 2 — Collecte du Beige Book et découpage par district.

Le site de la Réserve fédérale publie le Beige Book sous deux formats
(vérifiés sur le site, novembre 2026) :

=========  ==================================================  ==========================
Période    Rapport                                             Texte d'un district
=========  ==================================================  ==========================
≤ 2010     ``/fomc/beigebook/AAAA/AAAAMMJJ/default.htm``       page ``N.htm`` (N = 1..12)
≥ 2011     ``/monetarypolicy/beigebook/beigebookAAAAMM.htm``   bloc ``div_<district>``
=========  ==================================================  ==========================

Les rapports d'une année sont listés sur
``/monetarypolicy/beigebookAAAA.htm``. La date de publication est lue dans
l'adresse (ancien format) ou dans le titre ``<h1>`` (« Beige Book - January
12, 2011 »).

Le texte retenu est l'ensemble des paragraphes d'au moins
``MIN_PARAGRAPH_WORDS`` mots : cela écarte menus, titres de navigation et
pieds de page sans liste d'exclusion fragile.

Le dossier ``<raw>/beigebook_manual/`` complète les rapports manquants
(format ``AAAA-MM-JJ_DD.txt``) ; en configuration ``smoke``, il contient les
rapports synthétiques et aucune requête réseau n'est faite.

Sortie : ``<interim>/beigebook.jsonl``, un document par (date, district).
"""

from __future__ import annotations

import codecs
import json
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Comment, Tag

from creditrl.data.beigebook_files import MANUAL_DIRNAME, parse_manual_filename
from creditrl.data.districts import DISTRICT_NAMES
from creditrl.pipeline import OK, StepResult
from creditrl.utils import config as config_utils
from creditrl.utils.fileio import atomic_path
from creditrl.utils.paths import Paths

BASE_URL = "https://www.federalreserve.gov"
YEAR_PAGE = BASE_URL + "/monetarypolicy/beigebook{year}.htm"
HTML_CACHE_DIRNAME = "beigebook_html"
OUTPUT_FILENAME = "beigebook.jsonl"
USER_AGENT = "creditrl-research/0.1 (academic thesis; polite crawler)"
MIN_PARAGRAPH_WORDS = 8

OLD_REPORT_RE = re.compile(r"/fomc/beigebook/(\d{4})/(\d{8})/default\.htm$", re.IGNORECASE)
NEW_REPORT_RE = re.compile(r"/monetarypolicy/beigebook/beigebook(\d{6}|\d{8})\.htm$", re.IGNORECASE)
H1_DATE_RE = re.compile(r"Beige Book\s*[-–—]+\s*([A-Za-z]+ \d{1,2}, \d{4})")

# Identifiants des blocs de district du nouveau format (div_<slug>).
DISTRICT_SLUGS: dict[str, int] = {
    "boston": 1, "new_york": 2, "philadelphia": 3, "cleveland": 4,
    "richmond": 5, "atlanta": 6, "chicago": 7, "st_louis": 8,
    "minneapolis": 9, "kansas_city": 10, "dallas": 11, "san_francisco": 12,
}  # fmt: skip


@dataclass(frozen=True)
class ReportRef:
    url: str
    fmt: str  # "old" | "new"
    pub_date: date | None  # connue d'après l'adresse (ancien format, ou nouveau à 8 chiffres)


@dataclass(frozen=True)
class Document:
    pub_date: date
    district: int
    text: str
    url: str
    source: str  # "federalreserve" | "manual"

    @property
    def key(self) -> tuple[date, int]:
        return self.pub_date, self.district

    def to_record(self) -> dict[str, Any]:
        return {
            "doc_id": f"{self.pub_date.isoformat()}_{self.district:02d}",
            "district": self.district,
            "district_name": DISTRICT_NAMES[self.district],
            "pub_date": self.pub_date.isoformat(),
            "url": self.url,
            "source": self.source,
            "n_words": len(self.text.split()),
            "text": self.text,
        }


# --------------------------------------------------------------------------- #
#  Téléchargement poli avec cache
# --------------------------------------------------------------------------- #
Transport = Callable[[str], bytes]


def _requests_transport(timeout: float = 30.0, retries: int = 3) -> Transport:
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    def get(url: str) -> bytes:
        for attempt in range(1, retries + 1):
            try:
                response = session.get(url, timeout=timeout)
                if response.status_code == 404:
                    raise FileNotFoundError(f"404 : {url}")
                response.raise_for_status()
                return response.content
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
                if attempt == retries:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("inaccessible")

    return get


class Fetcher:
    """Télécharge une page une seule fois : le HTML brut est conservé dans ``cache_dir``.

    Le délai ``delay`` n'est appliqué qu'avant une vraie requête réseau, pas
    pour une page déjà en cache : une relance après interruption est donc
    immédiate.
    """

    def __init__(self, cache_dir: Path, delay: float = 1.0, transport: Transport | None = None):
        self.cache_dir = cache_dir
        self.delay = delay
        self.transport = transport
        self.n_network = 0
        self.n_cached = 0
        self._last_request = 0.0

    def cache_path(self, url: str) -> Path:
        path = urlparse(url).path.strip("/").replace("/", "__") or "index"
        return self.cache_dir / path

    def get(self, url: str) -> bytes:
        cached = self.cache_path(url)
        if cached.is_file():
            self.n_cached += 1
            return cached.read_bytes()
        if self.transport is None:
            self.transport = _requests_transport()
        wait = self.delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        content = self.transport(url)
        self._last_request = time.monotonic()
        self.n_network += 1
        with atomic_path(cached) as tmp:  # jamais de fichier de cache tronqué
            tmp.write_bytes(content)
        return content


# --------------------------------------------------------------------------- #
#  Décodage et réparation du texte
# --------------------------------------------------------------------------- #
def _cp1252_fallback(error: UnicodeError) -> tuple[str, int]:
    assert isinstance(error, UnicodeDecodeError)
    bad = error.object[error.start : error.end]
    return bad.decode("cp1252", errors="replace"), error.end


codecs.register_error("creditrl-cp1252", _cp1252_fallback)


def decode_html(raw: bytes) -> str:
    """Décode une page sans se fier au jeu de caractères qu'elle déclare.

    Plusieurs pages 2011-2015 se déclarent ISO-8859-1 mais sont en
    Windows-1252 (guillemets “ ” et apostrophes ’ codés 0x93, 0x94, 0x92),
    avec parfois quelques caractères en UTF-8. On décode donc en UTF-8, et
    chaque octet invalide en Windows-1252 : les pages UTF-8, Windows-1252 et
    mixtes sont toutes correctement lues.
    """
    return raw.decode("utf-8", errors="creditrl-cp1252")


# Le site de la Fed contient déjà des caractères perdus (U+FFFD, « � ») : des
# guillemets, des apostrophes, des tirets, des puces et des espaces
# insécables (deux espaces après un point dans les anciennes pages). On ne
# répare que les cas que le contexte rend sans ambiguïté ; les autres
# (« 1� years » : ½ ou ¼ ?) sont laissés tels quels et comptés au manifeste.
_FFFD = "�"
_REPAIRS = (
    (re.compile(rf"{_FFFD}{{2,}}"), " "),  # suite de � : espaces insécables perdues
    (re.compile(rf"^\s*{_FFFD}\s*"), ""),  # puce en début de paragraphe (« �Commercial real estate »)
    (re.compile(rf"(?<=[A-Za-z]){_FFFD}(?=(?:s|t|ll|re|ve|d|m)\b)"), "'"),  # Manhattan�s, don�t
    (re.compile(rf"(?:(?<=\s)|(?<=[(\[])){_FFFD}(?=\w)"), "“"),  # notes �enormous → notes “enormous
    (re.compile(rf"(?<=\s){_FFFD}(?=\s)"), "–"),  # tiret isolé entre deux espaces
    (re.compile(rf"(?<=[A-Za-z]){_FFFD}(?=[A-Za-z])"), "-"),  # mot composé : higher�end
)
# � en fin de mot ou après une ponctuation : guillemet fermant, apostrophe ou espace.
_TRAILING_FFFD = re.compile(rf"(?<=[A-Za-z,.!?;:\"]){_FFFD}(?=[\s,.;:)!?]|$)")
# Double encodage présent dans certaines pages (« â€“ » pour « – ») : la
# séquence est réencodée en Windows-1252 puis relue en UTF-8.
_DOUBLE_ENCODED = re.compile("â€.")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _close_quote_or_apostrophe(text: str) -> str:
    """``mot�`` ou ``mot,�`` : guillemet fermant si un guillemet est ouvert juste avant.

    Sinon : apostrophe de pluriel après une lettre (« manufacturers� »),
    espace après une ponctuation (espace insécable perdue).
    """

    def replace(match: re.Match[str]) -> str:
        before = text[max(0, match.start() - 300) : match.start()]
        if before.count("“") > before.count("”"):
            return "”"
        return "'" if before[-1:].isalpha() else " "

    # Remplacement un par un : chaque guillemet fermé compte pour le suivant.
    while (match := _TRAILING_FFFD.search(text)) is not None:
        text = text[: match.start()] + replace(match) + text[match.end() :]
    return text


def _fix_double_encoding(match: re.Match[str]) -> str:
    try:
        return match.group(0).encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return match.group(0)


def repair_text(text: str) -> str:
    text = _DOUBLE_ENCODED.sub(_fix_double_encoding, text)
    for pattern, replacement in _REPAIRS:
        text = pattern.sub(replacement, text)
    text = _close_quote_or_apostrophe(text)
    return _CONTROL_CHARS.sub(" ", text)


# --------------------------------------------------------------------------- #
#  Analyse HTML
# --------------------------------------------------------------------------- #
def _soup(html: bytes | str) -> BeautifulSoup:
    if isinstance(html, bytes):
        html = decode_html(html)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", repair_text(text.replace("\xa0", " "))).strip()


def _own_text(paragraph: Tag) -> str:
    """Texte qui appartient à CE paragraphe.

    L'ancien HTML ne ferme pas ses ``<p>`` : l'analyseur les imbrique. On ne
    garde que les morceaux de texte dont le ``<p>`` le plus proche est
    ``paragraph`` (et qui ne sont pas dans un tableau de navigation), ce qui
    conserve le texte en italique ou en lien à l'intérieur du paragraphe.
    """
    pieces = []
    for string in paragraph.find_all(string=True):
        if isinstance(string, Comment):
            continue
        if string.find_parent(["p", "table"]) is paragraph:
            pieces.append(str(string))
    return _normalize(" ".join(pieces))


def _is_navigation(text: str) -> bool:
    """Menu des districts (« Districts Boston New York … San Francisco »).

    Dans les pages de 2010, ce menu est un paragraphe ``<p>`` ordinaire. Un
    paragraphe court qui cite au moins 8 des 12 districts n'est jamais du
    contenu.
    """
    names = sum(1 for name in DISTRICT_NAMES.values() if name in text)
    return names >= 8 and len(text.split()) <= 30


def _paragraphs(container: Tag) -> list[str]:
    paragraphs = []
    for p in container.find_all("p"):
        text = _own_text(p)
        if len(text.split()) >= MIN_PARAGRAPH_WORDS and not _is_navigation(text):
            paragraphs.append(text)
    return paragraphs


def list_reports(year_html: bytes | str, year: int) -> list[ReportRef]:
    """Rapports de l'année ``year`` listés sur sa page d'archive."""
    refs: dict[str, ReportRef] = {}
    for link in _soup(year_html).find_all("a", href=True):
        href = link.get("href")
        if not isinstance(href, str):  # attribut multivalué : jamais un lien de rapport
            continue
        url = urljoin(BASE_URL + "/", href.strip())
        path = urlparse(url).path
        if match := OLD_REPORT_RE.search(path):
            if int(match.group(1)) == year:
                old_date = datetime.strptime(match.group(2), "%Y%m%d").date()
                refs[url] = ReportRef(url, "old", old_date)
        elif match := NEW_REPORT_RE.search(path):
            stamp = match.group(1)
            if int(stamp[:4]) == year:
                # Adresse AAAAMM : jour inconnu, lu plus tard dans le titre de la page.
                new_date = datetime.strptime(stamp, "%Y%m%d").date() if len(stamp) == 8 else None
                refs[url] = ReportRef(url, "new", new_date)
    return sorted(refs.values(), key=lambda r: (r.pub_date or date.min, r.url))


def parse_old_district_page(html: bytes | str) -> str:
    """Texte d'une page de district de l'ancien format (paragraphes séparés par une ligne vide)."""
    soup = _soup(html)
    return "\n\n".join(_paragraphs(soup.body or soup))


def parse_new_report(html: bytes | str) -> tuple[date | None, dict[int, str]]:
    """Date de publication (titre h1) et texte de chaque district du nouveau format."""
    soup = _soup(html)
    pub_date = None
    h1 = soup.find("h1")
    if h1 and (match := H1_DATE_RE.search(_normalize(h1.get_text(" ")))):
        pub_date = datetime.strptime(match.group(1), "%B %d, %Y").date()
    texts = {}
    for slug, district in DISTRICT_SLUGS.items():
        block = soup.find(id=f"div_{slug}")
        if block is not None:
            texts[district] = "\n\n".join(_paragraphs(block))
    return pub_date, texts


# --------------------------------------------------------------------------- #
#  Collecte
# --------------------------------------------------------------------------- #
def collect(fetcher: Fetcher, years: Iterable[int], log: Callable[[str], None] = lambda _: None) -> tuple[list[Document], list[dict[str, str]]]:
    """Télécharge et découpe les rapports ; les erreurs sont consignées, pas fatales."""
    documents: list[Document] = []
    errors: list[dict[str, str]] = []

    def fail(url: str, exc: Exception) -> None:
        errors.append({"url": url, "error": f"{type(exc).__name__}: {exc}"})

    for year in years:
        year_url = YEAR_PAGE.format(year=year)
        try:
            refs = list_reports(fetcher.get(year_url), year)
        except Exception as exc:  # noqa: BLE001
            fail(year_url, exc)
            continue
        log(f"{year} : {len(refs)} rapports")
        for ref in refs:
            if ref.fmt == "old":
                assert ref.pub_date is not None
                for district in DISTRICT_NAMES:
                    url = urljoin(ref.url, f"{district}.htm")
                    try:
                        text = parse_old_district_page(fetcher.get(url))
                    except Exception as exc:  # noqa: BLE001
                        fail(url, exc)
                        continue
                    documents.append(Document(ref.pub_date, district, text, url, "federalreserve"))
            else:
                try:
                    h1_date, texts = parse_new_report(fetcher.get(ref.url))
                except Exception as exc:  # noqa: BLE001
                    fail(ref.url, exc)
                    continue
                report_date = h1_date or ref.pub_date
                if report_date is None:
                    fail(ref.url, ValueError("date de publication introuvable"))
                    continue
                if h1_date and ref.pub_date and h1_date != ref.pub_date:
                    fail(ref.url, ValueError(f"date du titre {h1_date} ≠ date de l'adresse {ref.pub_date}"))
                for district, text in sorted(texts.items()):
                    documents.append(Document(report_date, district, text, f"{ref.url}#div_{_slug(district)}", "federalreserve"))
    return documents, errors


def _slug(district: int) -> str:
    return next(slug for slug, number in DISTRICT_SLUGS.items() if number == district)


def read_manual(manual_dir: Path, first_year: int, last_year: int) -> tuple[list[Document], list[str]]:
    """Rapports déposés à la main ; renvoie aussi les fichiers ignorés (nom invalide)."""
    documents: list[Document] = []
    ignored: list[str] = []
    if not manual_dir.is_dir():
        return documents, ignored
    for path in sorted(manual_dir.glob("*.txt")):
        try:
            pub_date, district = parse_manual_filename(path)
        except ValueError:
            ignored.append(path.name)
            continue
        if not first_year <= pub_date.year <= last_year:
            continue
        raw = path.read_text(encoding="utf-8")
        paragraphs = [_normalize(block) for block in re.split(r"\n\s*\n", raw)]
        text = "\n\n".join(p for p in paragraphs if p)
        documents.append(Document(pub_date, district, text, f"manual://{path.name}", "manual"))
    return documents, ignored


def merge(collected: list[Document], manual: list[Document]) -> tuple[dict[tuple[date, int], Document], int]:
    """Le dépôt manuel COMPLÈTE la collecte ; en cas de doublon, le document collecté est gardé."""
    merged = {doc.key: doc for doc in collected}
    duplicates = 0
    for doc in manual:
        if doc.key in merged:
            duplicates += 1
        else:
            merged[doc.key] = doc
    return merged, duplicates


def coverage(documents: dict[tuple[date, int], Document], min_words: int) -> dict[str, Any]:
    """Contrôle district × date : chaque rapport doit couvrir les 12 districts."""
    dates = sorted({pub for pub, _ in documents})
    missing = [
        f"{pub.isoformat()}_{district:02d}"
        for pub in dates
        for district in DISTRICT_NAMES
        if (pub, district) not in documents
    ]
    words = [len(doc.text.split()) for doc in documents.values()]
    short = sorted(
        f"{pub.isoformat()}_{district:02d}"
        for (pub, district), doc in documents.items()
        if len(doc.text.split()) < min_words
    )
    reports_per_year = Counter(pub.year for pub in dates)
    return {
        "n_reports": len(dates),
        "n_documents": len(documents),
        "reports_per_year": {str(y): n for y, n in sorted(reports_per_year.items())},
        "missing_documents": missing,
        "short_documents": short,
        "words_mean": round(statistics.fmean(words), 1) if words else None,
        "words_median": statistics.median(words) if words else None,
        # Caractères perdus dès la source (site de la Fed) et non réparables sans ambiguïté.
        "unrepaired_replacement_chars": sum(doc.text.count("�") for doc in documents.values()),
        "by_source": dict(Counter(doc.source for doc in documents.values())),
    }


# --------------------------------------------------------------------------- #
#  Étape du pipeline
# --------------------------------------------------------------------------- #
def run(cfg: dict[str, Any], *, transport: Transport | None = None, log: Callable[[str], None] = print, **_: Any) -> StepResult:
    """Étape ``creditrl beigebook``."""
    get = config_utils.get
    paths = Paths.from_config(cfg)
    first_year, last_year = (int(y) for y in get(cfg, "text.beigebook_years"))
    synthetic = bool(get(cfg, "data.synthetic", False))
    do_collect = bool(get(cfg, "text.beigebook_collect", True)) and not synthetic
    min_words = int(get(cfg, "text.beigebook_min_words", 150))

    collected: list[Document] = []
    errors: list[dict[str, str]] = []
    fetch_stats = {}
    if do_collect:
        fetcher = Fetcher(paths.raw / HTML_CACHE_DIRNAME, float(get(cfg, "text.beigebook_delay_s", 1.0)), transport)
        collected, errors = collect(fetcher, range(first_year, last_year + 1), log=log)
        fetch_stats = {"network_requests": fetcher.n_network, "cache_hits": fetcher.n_cached}

    manual, ignored = read_manual(paths.raw / MANUAL_DIRNAME, first_year, last_year)
    documents, duplicates = merge(collected, manual)
    if not documents:
        raise RuntimeError(
            "Aucun rapport Beige Book : collecte impossible et dossier "
            f"{paths.raw / MANUAL_DIRNAME} vide. Erreurs : {errors[:3]}"
        )

    out_path = paths.interim / OUTPUT_FILENAME
    with atomic_path(out_path) as tmp, tmp.open("w", encoding="utf-8") as handle:
        for key in sorted(documents):
            handle.write(json.dumps(documents[key].to_record(), ensure_ascii=False) + "\n")

    stats = coverage(documents, min_words)
    stats.update(
        {
            "years": [first_year, last_year],
            "collected": do_collect,
            "manual_documents": len(manual),
            "manual_duplicates_ignored": duplicates,
            "manual_files_ignored": ignored,
            "errors": errors,
            **fetch_stats,
        }
    )
    message = f"{stats['n_reports']} rapports, {stats['n_documents']} documents"
    if stats["missing_documents"] or errors:
        message += f" — {len(stats['missing_documents'])} manquants, {len(errors)} erreurs (voir le manifeste)"
    return StepResult(OK, outputs=[out_path], stats=stats, message=message)
