"""Contrôle qualité indépendant de la sortie de la Phase 2 (beigebook.jsonl).

Usage : python scripts/check_beigebook.py [racine du dépôt]
Relit le fichier produit et le cache HTML, sans passer par le code de
l'étape, et affiche un bilan contrôle par contrôle.
"""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from creditrl.data import beigebook as bb
from creditrl.data.districts import DISTRICT_NAMES

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
JSONL = ROOT / "data/interim/beigebook.jsonl"
CACHE = ROOT / "data/raw/beigebook_html"
MANIFEST = ROOT / "artifacts/manifests/manifest_beigebook.json"
ORDINALS = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh",
            "Eighth", "Ninth", "Tenth", "Eleventh", "Twelfth"]

results = []


def check(name, ok, detail=""):
    results.append((ok, name, detail))


# 1. Intégrité du fichier ------------------------------------------------------
lines = JSONL.read_text(encoding="utf-8").splitlines()
records, bad = [], 0
for line in lines:
    try:
        records.append(json.loads(line))
    except json.JSONDecodeError:
        bad += 1
check("Chaque ligne est un JSON valide", bad == 0, f"{len(lines)} lignes, {bad} invalides")
keys = {"doc_id", "district", "district_name", "pub_date", "url", "source", "n_words", "text"}
check("Tous les champs attendus sont présents", all(set(r) == keys for r in records))
ids = [r["doc_id"] for r in records]
check("doc_id uniques", len(ids) == len(set(ids)), f"{len(ids)} documents")
check("doc_id cohérent avec date et district",
      all(r["doc_id"] == f"{r['pub_date']}_{r['district']:02d}" for r in records))
check("Nom de district cohérent avec le numéro",
      all(DISTRICT_NAMES[r["district"]] == r["district_name"] for r in records))
check("n_words = nombre réel de mots", all(r["n_words"] == len(r["text"].split()) for r in records))
check("Trié par date puis district", ids == sorted(ids))

# 2. Calendrier -----------------------------------------------------------------
by_date = defaultdict(set)
for r in records:
    by_date[r["pub_date"]].add(r["district"])
check("12 districts pour chaque rapport", all(v == set(range(1, 13)) for v in by_date.values()),
      f"{len(by_date)} rapports")
per_year = Counter(d[:4] for d in by_date)
check("8 rapports par an, 2004-2015", per_year == Counter({str(y): 8 for y in range(2004, 2016)}))
dates = sorted(date.fromisoformat(d) for d in by_date)
gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
check("Écart entre rapports plausible (5 à 9 semaines)", all(35 <= g <= 63 for g in gaps),
      f"min {min(gaps)} j, max {max(gaps)} j")
# Le 12/10/2006 (jeudi) est confirmé par la page du site elle-même.
check("Dates de publication = mercredis (sauf 2006-10-12, confirmé sur le site)",
      all(d.weekday() == 2 or d == date(2006, 10, 12) for d in dates))

# Dates comparées aux pages annuelles du site (en cache), lues indépendamment.
expected = set()
for year in range(2004, 2016):
    page = CACHE / f"monetarypolicy__beigebook{year}.htm"
    html = page.read_text(encoding="utf-8", errors="replace")
    for d in re.findall(rf"/fomc/beigebook/{year}/({year}\d{{4}})/default\.htm", html):
        expected.add(f"{d[:4]}-{d[4:6]}-{d[6:]}")
    for stamp in re.findall(rf"/monetarypolicy/beigebook/beigebook({year}\d{{2}}(?:\d{{2}})?)\.htm", html):
        expected.add(stamp[:4] + "-" + stamp[4:6])  # mois seulement pour le nouveau format
got_old = {d for d in by_date if d < "2011"}
got_new_months = {d[:7] for d in by_date if d >= "2011"}
exp_old = {d for d in expected if len(d) == 10 and d < "2011"}
exp_new = {d[:7] for d in expected if d >= "2011"}
check("Rapports 2004-2010 = liste du site", got_old == exp_old, f"{len(got_old)} / {len(exp_old)}")
check("Mois des rapports 2011-2015 = liste du site", got_new_months == exp_new, f"{len(got_new_months)} / {len(exp_new)}")

# 3. Attribution des districts : titre de la page d'origine -----------------------
mismatch, checked = [], 0
for r in records:
    url = r["url"]
    if "/fomc/beigebook/" in url:  # ancien format : la page porte « Nth District--Ville »
        html = (CACHE / bb.Fetcher(CACHE).cache_path(url).name).read_bytes()
        title = BeautifulSoup(html, "html.parser").get_text(" ")
        label = f"{ORDINALS[r['district'] - 1]} District"
        checked += 1
        if label not in title:
            mismatch.append(r["doc_id"])
    else:  # nouveau format : l'ancre div_<slug> doit correspondre au district
        slug = url.split("#div_")[1]
        checked += 1
        if bb.DISTRICT_SLUGS[slug] != r["district"]:
            mismatch.append(r["doc_id"])
check("Chaque texte vient de la page de SON district", not mismatch, f"{checked} vérifiés, écarts : {mismatch[:5]}")


# 4. Qualité du texte -----------------------------------------------------------
mojibake = [r["doc_id"] for r in records if re.search(r"â€|Ã.|Â", r["text"])]
check("Aucun caractère mal décodé (â€™, Ã©)", not mojibake, f"{len(mojibake)} : {mojibake[:5]}")
control = [r["doc_id"] for r in records if re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", r["text"])]
check("Aucun caractère de contrôle (guillemets 0x93/0x94 mal lus)", not control, f"{len(control)} : {control[:5]}")
fffd = sum(r["text"].count("�") for r in records)
check("Caractères perdus à la source (�) : moins de 50 restants", fffd < 50, f"{fffd} restants")
left = Counter(m.group(0) for r in records for m in re.finditer(r".{0,10}�.{0,10}", r["text"]))
print("   restants :", [k for k, _ in left.most_common(8)])
opens = sum(r["text"].count("“") for r in records)
closes = sum(r["text"].count("”") for r in records)
# Deux écarts connus et examinés : 2006-09-06_01 (« booming �everybody's », sans
# doute un tiret long devenu guillemet ouvrant) et 2008-01-16_05 (citation
# légitime avec un guillemet ouvrant de plus). Au-delà de 3, une règle de
# réparation est probablement fausse (cas du 24/11/2026 : 44 « contre 298 »).
check("Guillemets ouvrants et fermants équilibrés (écart ≤ 3)", abs(opens - closes) <= 3, f"“ {opens} / ” {closes}")
curly = sum(1 for r in records if re.search("[“”’–]", r["text"]))
check("Guillemets/apostrophes typographiques présents (décodage effectif)", curly > 0, f"{curly} documents")
html_left = [r["doc_id"] for r in records if re.search(r"<[a-zA-Z/][^>]*>|&[a-z]+;|&#\d+;", r["text"])]
check("Aucun reste de HTML ni d'entité", not html_left, f"{html_left[:5]}")
noise = [r["doc_id"] for r in records
         if re.search(r"Return to top|Last update|Skip to content|Full report|Accessibility", r["text"])]
check("Aucun élément de navigation", not noise, f"{len(noise)} : {noise[:5]}")
hashes = Counter(hashlib.sha1(r["text"].encode()).hexdigest() for r in records)
check("Aucun texte identique pour deux documents", max(hashes.values()) == 1)
paras = Counter(p for r in records for p in r["text"].split("\n\n"))
# Exception connue : Philadelphie reprend un paragraphe d'oct. à nov. 2011 (présent dans les deux pages sources).
dup = [(p[:60], n) for p, n in paras.items() if n > 1 and len(p.split()) > 15
       and not p.startswith("Most Third District business contacts had already lowered")]
check("Aucun paragraphe long recopié (hors reprise connue de la Fed)", not dup, f"{dup[:3]}")
words = [r["n_words"] for r in records]
check("Longueur plausible (≥ 400 mots)", min(words) >= 400, f"min {min(words)}, max {max(words)}")
old_med = sorted(r["n_words"] for r in records if r["pub_date"] < "2011")[len([1 for r in records if r["pub_date"] < "2011"]) // 2]
new_med = sorted(r["n_words"] for r in records if r["pub_date"] >= "2011")[len([1 for r in records if r["pub_date"] >= "2011"]) // 2]
check("Longueurs comparables entre les deux formats", 0.8 < old_med / new_med < 1.25, f"médianes {old_med} / {new_med}")

# 5. Manifeste et cache ---------------------------------------------------------
manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
out = manifest["outputs"][0]
check("Manifeste valide, statut ok", manifest["status"] == "ok")
check("SHA-256 du manifeste = fichier actuel",
      out["sha256"] == hashlib.sha256(JSONL.read_bytes()).hexdigest())
n_cache = len([p for p in CACHE.iterdir() if p.is_file()])
check("Cache = 12 pages annuelles + 56×12 pages anciennes + 40 rapports", n_cache == 12 + 56 * 12 + 40, f"{n_cache} fichiers")
check("Aucun fichier temporaire .part dans le cache", not list(CACHE.glob("*.part")))

# Bilan ---------------------------------------------------------------------------
width = max(len(n) for _, n, _ in results)
for ok, name, detail in results:
    print(f"{'OK  ' if ok else 'ÉCHEC'} {name:<{width}}  {detail}")
print(f"\n{sum(ok for ok, _, _ in results)}/{len(results)} contrôles réussis")
