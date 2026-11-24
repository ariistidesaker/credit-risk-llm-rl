"""Phase 2 : analyse des deux formats de pages, cache, fusion et couverture.

Les pages HTML sont des reproductions MINIMALES de la structure réelle
(observée sur federalreserve.gov) : aucune requête réseau dans les tests.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from creditrl.data import beigebook as bb
from creditrl.data.beigebook_files import MANUAL_DIRNAME

PARA = "Retail sales rose modestly across the District during the survey period, contacts said."

# Ancien format : <p> non fermés, menu et pied de page dans des tableaux, commentaire HTML.
OLD_DISTRICT = f"""<html><head><title>FRB: Beige Book--Boston</title><script>var x = 1;</script></head>
<body><a name="pagetop"></a>
<p><table><tr><td><a href="../../2008/">Beige Book calendar of releases with many words here</a></td></tr></table>
<p><font size=+3>Federal Reserve Districts</font>
<p><br><font size=+2>First District--Boston</font>
<p>Districts Boston New York Philadelphia Cleveland Richmond Atlanta Chicago St. Louis Minneapolis Kansas City Dallas San Francisco
<table><tr><td><a href="1.htm">Boston</a> <a href="2.htm">New York</a> navigation menu with enough words to pass</td></tr></table>
<p><strong>Retail</strong>
<p>{PARA} <em>Tourism</em> was strong in coastal areas and hotel occupancy improved further.
<!-- commentaire à ignorer, avec beaucoup de mots pour dépasser le seuil -->
<p>Manufacturers reported mixed results, with orders down slightly from the previous report period.
<p><hr noshade><table><tr><td><a href="/">Home</a> | Monetary Policy | 2008 calendar Accessibility Contact Us
Last update: April 16, 2008</td></tr></table>
</body></html>"""

NEW_REPORT = """<html><body>
<div id="leftnav"><p>Full Report Summary Boston New York Philadelphia Cleveland Richmond Atlanta</p></div>
<div id="content"><h1>Beige Book - January 12, 2011</h1>
<div id="div_summary"><h2>Summary</h2><p>National summary paragraph that should not be assigned to a district at all.</p></div>
{blocks}
</div></body></html>"""


def _new_report(districts=bb.DISTRICT_SLUGS) -> str:
    blocks = "".join(
        f'<div id="div_{slug}"><h2>District {n}</h2><p><strong>Retail</strong> District {n} said: {PARA}</p>'
        f'<p><a href="#top">Return to top</a></p></div>'
        for slug, n in districts.items()
    )
    return NEW_REPORT.format(blocks=blocks)


YEAR_2008 = """<a href="https://www.federalreserve.gov/fomc/beigebook/2008/20080416/default.htm">April</a>
<a href="https://www.federalreserve.gov/fomc/beigebook/2008/20080116/default.htm">January</a>
<a href="https://www.federalreserve.gov/fomc/beigebook/2008/20080416/fullreport20080416.pdf">PDF</a>
<a href="https://www.federalreserve.gov/fomc/beigebook/2007/20071128/default.htm">autre année</a>"""

YEAR_2011 = """<a href="https://www.federalreserve.gov/monetarypolicy/beigebook/beigebook201101.htm">Jan</a>
<a href="https://www.federalreserve.gov/monetarypolicy/beigebook/beigebook20110302.htm">Mar</a>
<a href="/monetarypolicy/beigebook/beigebook2011.htm">page annuelle</a>
<a href="/monetarypolicy/beigebook/beigebook199610.htm">archive</a>"""


# --- Analyse --------------------------------------------------------------- #


def test_old_district_page_keeps_only_paragraphs():
    text = bb.parse_old_district_page(OLD_DISTRICT)
    paragraphs = text.split("\n\n")
    assert len(paragraphs) == 2
    assert paragraphs[0].startswith("Retail sales rose")
    assert "Tourism was strong" in paragraphs[0], "le texte en italique est conservé"
    assert paragraphs[1].startswith("Manufacturers reported")
    for noise in ("navigation", "Last update", "commentaire", "var x", "Federal Reserve Districts", "Kansas City"):
        assert noise not in text


def test_new_report_parses_date_and_all_districts():
    pub_date, texts = bb.parse_new_report(_new_report())
    assert pub_date == date(2011, 1, 12)
    assert sorted(texts) == list(range(1, 13))
    assert texts[8].startswith("Retail District 8 said:")
    assert all("Return to top" not in t and "National summary" not in t for t in texts.values())


def test_list_reports_filters_year_and_formats():
    old = bb.list_reports(YEAR_2008, 2008)
    assert [r.pub_date for r in old] == [date(2008, 1, 16), date(2008, 4, 16)]
    assert all(r.fmt == "old" for r in old)
    new = bb.list_reports(YEAR_2011, 2011)
    assert [(r.fmt, r.pub_date) for r in new] == [("new", None), ("new", date(2011, 3, 2))]


# --- Encodage ---------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Prices “rose” – it’s café".encode("utf-8"), "Prices “rose” – it’s café"),       # UTF-8
        ("Prices “rose” – it’s café".encode("cp1252"), "Prices “rose” – it’s café"),      # Windows-1252
        ("“a” ".encode("cp1252") + "higher–end".encode("utf-8"), "“a” higher–end"),        # page mixte
    ],
)
def test_decode_html_handles_utf8_cp1252_and_mixed_pages(raw, expected):
    assert bb.decode_html(raw) == expected


def test_page_declared_latin1_but_encoded_cp1252():
    """Cas réel 2011-2015 : en-tête ISO-8859-1, octets Windows-1252."""
    html = ('<html><head><meta charset="iso-8859-1"></head><body><div id="div_boston">'
            "<p>Contacts said “demand was firm” and the region’s outlook – overall – improved further.</p>"
            "</div></body></html>").encode("cp1252")  # fmt: skip
    _, texts = bb.parse_new_report(html)
    assert texts[1] == "Contacts said “demand was firm” and the region’s outlook – overall – improved further."


@pytest.mark.parametrize(
    ("broken", "repaired"),
    [
        ("Manhattan�s rents and don�t", "Manhattan's rents and don't"),   # contractions
        ("sales � mostly autos � rose", "sales – mostly autos – rose"),   # tirets
        ("higher�end homes", "higher-end homes"),                              # mot composé
        ("was �awful,� as dealers", "was “awful,” as dealers"),           # citation + ponctuation
        ("notes �enormous� wage gains", "notes “enormous” wage gains"),   # citation sans ponctuation
        ("manufacturers� results are", "manufacturers' results are"),          # pluriel possessif
        ("�Commercial real estate", "Commercial real estate"),                 # puce devant un intertitre
        ("interruptions â€“ most notably", "interruptions – most notably"),  # double encodage réel
        ("in 1� years", "in 1� years"),                                   # ½ ou ¼ ? on laisse
        ("held steady.�� Retail", "held steady.  Retail"),               # espaces insécables perdues
        ("were improving.� Prices", "were improving.  Prices"),               # idem, isolée
        ("� Tourism was strong", "Tourism was strong"),                        # puce
        ("a �really tough� year and �good.� Then", "a “really tough” year and “good.” Then"),
        ("a\x93b\x94c", "a b c"),                                                   # caractères de contrôle
    ],
)
def test_repair_text(broken, repaired):
    assert bb.repair_text(broken) == repaired


# --- Téléchargement -------------------------------------------------------- #


class FakeSite:
    """Transport factice : sert des pages en mémoire et compte les requêtes."""

    def __init__(self, pages: dict[str, str]):
        self.pages = pages
        self.requests: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.requests.append(url)
        if url not in self.pages:
            raise FileNotFoundError(f"404 : {url}")
        return self.pages[url].encode("utf-8")


def _site() -> FakeSite:
    pages = {bb.YEAR_PAGE.format(year=2008): YEAR_2008, bb.YEAR_PAGE.format(year=2011): YEAR_2011}
    for stamp in ("20080116", "20080416"):
        for d in range(1, 13):
            if (stamp, d) == ("20080416", 7):
                continue  # page manquante : doit être signalée, pas fatale
            pages[f"{bb.BASE_URL}/fomc/beigebook/2008/{stamp}/{d}.htm"] = OLD_DISTRICT
    pages[f"{bb.BASE_URL}/monetarypolicy/beigebook/beigebook201101.htm"] = _new_report()
    pages[f"{bb.BASE_URL}/monetarypolicy/beigebook/beigebook20110302.htm"] = _new_report().replace(
        "January 12, 2011", "March 2, 2011"
    )
    return FakeSite(pages)


def test_fetcher_caches_pages(tmp_path):
    site = FakeSite({"https://x.org/a/b.htm": "contenu"})
    fetcher = bb.Fetcher(tmp_path, delay=0, transport=site)
    assert fetcher.get("https://x.org/a/b.htm") == b"contenu"
    assert fetcher.get("https://x.org/a/b.htm") == b"contenu"
    assert site.requests == ["https://x.org/a/b.htm"]
    assert (fetcher.n_network, fetcher.n_cached) == (1, 1)
    assert not list(tmp_path.glob("*.part")), "aucun fichier temporaire ne doit rester"


def test_collect_both_formats_and_report_errors(tmp_path):
    fetcher = bb.Fetcher(tmp_path, delay=0, transport=_site())
    documents, errors = bb.collect(fetcher, [2008, 2011])
    keys = {d.key for d in documents}
    assert len(documents) == 2 * 12 - 1 + 2 * 12
    assert (date(2008, 4, 16), 7) not in keys
    assert (date(2011, 1, 12), 12) in keys and (date(2011, 3, 2), 1) in keys
    assert [e["url"] for e in errors] == [f"{bb.BASE_URL}/fomc/beigebook/2008/20080416/7.htm"]


# --- Étape complète -------------------------------------------------------- #


def _cfg(root, **text):
    return {"seed": 0, "paths": {"root": str(root)}, "data": {"synthetic": False},
            "text": {"beigebook_years": [2008, 2011], "beigebook_delay_s": 0, **text}}  # fmt: skip


def test_run_merges_manual_dropbox_and_checks_coverage(tmp_path):
    manual = tmp_path / "data/raw" / MANUAL_DIRNAME
    manual.mkdir(parents=True)
    (manual / "2008-04-16_07.txt").write_text("Chicago\n\n" + PARA + "\n", encoding="utf-8")  # comble le trou
    (manual / "2008-01-16_01.txt").write_text("doublon " + PARA, encoding="utf-8")  # déjà collecté
    (manual / "notes.txt").write_text("nom invalide", encoding="utf-8")

    site = _site()
    result = bb.run(_cfg(tmp_path), transport=site, log=lambda _: None)
    stats = result.stats
    assert stats["n_reports"] == 4 and stats["n_documents"] == 48
    assert stats["missing_documents"] == []
    assert stats["manual_documents"] == 2 and stats["manual_duplicates_ignored"] == 1
    assert stats["manual_files_ignored"] == ["notes.txt"]
    assert stats["by_source"] == {"federalreserve": 47, "manual": 1}
    # La page 7.htm absente, et les pages annuelles 2009-2010 que le faux site ne sert pas.
    assert sorted(e["url"] for e in stats["errors"]) == sorted([
        f"{bb.BASE_URL}/fomc/beigebook/2008/20080416/7.htm",
        bb.YEAR_PAGE.format(year=2009),
        bb.YEAR_PAGE.format(year=2010),
    ])
    assert len(stats["short_documents"]) == 48, "les pages factices sont plus courtes que 150 mots"

    records = [json.loads(line) for line in (tmp_path / "data/interim/beigebook.jsonl").read_text().splitlines()]
    assert [r["doc_id"] for r in records] == sorted(r["doc_id"] for r in records)
    chicago = next(r for r in records if r["doc_id"] == "2008-04-16_07")
    assert chicago["source"] == "manual" and chicago["district_name"] == "Chicago"
    boston = next(r for r in records if r["doc_id"] == "2008-01-16_01")
    assert boston["source"] == "federalreserve" and not boston["text"].startswith("doublon")

    # Relance : les pages obtenues viennent du cache ; seules les pages en
    # erreur sont redemandées (une erreur passagère se rattrape ainsi).
    n_requests = len(site.requests)
    rerun = bb.run(_cfg(tmp_path), transport=site, log=lambda _: None)
    assert sorted(site.requests[n_requests:]) == sorted(e["url"] for e in stats["errors"])
    assert rerun.stats["network_requests"] == 0 and rerun.stats["cache_hits"] == n_requests - 3


def test_synthetic_config_never_uses_network(tmp_path):
    from creditrl.data.synthetic import generate_beigebook

    generate_beigebook(tmp_path / "data/raw" / MANUAL_DIRNAME, 2008, 2008, seed=0)
    cfg = _cfg(tmp_path, beigebook_years=[2008, 2008])
    cfg["data"]["synthetic"] = True

    def no_network(url):
        raise AssertionError(f"requête réseau interdite : {url}")

    result = bb.run(cfg, transport=no_network, log=lambda _: None)
    assert result.stats["collected"] is False
    assert result.stats["n_documents"] == 8 * 12 and result.stats["missing_documents"] == []


def test_run_fails_when_nothing_available(tmp_path):
    with pytest.raises(RuntimeError, match="Aucun rapport"):
        bb.run(_cfg(tmp_path, beigebook_collect=False), log=lambda _: None)
