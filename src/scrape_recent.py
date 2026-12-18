"""Recoge noticias recientes en español para un conjunto de control posterior al corte de los LLM.

- True: portadas RSS de medios generalistas (texto completo del artículo).
- Fake: artículos de verificadores (Maldita, Newtral, EFE Verifica) que desmienten un bulo.
  Ojo: son el desmentido, no el bulo en sí; el registro es distinto al de una noticia falsa
  (hablan *sobre* la afirmación). Sirven bien como control de memorización (solo importa que
  el texto sea posterior al corte), pero no como evaluación de clasificación sin más cuidado.
  Se guarda `kind` para poder separarlos.

Salida: data/recent/recent.csv con las columnas del corpus (Id, Category, Topic, Source,
Headline, Text, Link, label; label 1 = Fake) más Date y kind.

Si la salida ya existe se acumula: se conservan sus artículos, solo se descargan los nuevos y la
versión anterior queda en recent.bak.csv (los feeds solo guardan lo reciente). Con --pages se
piden además páginas anteriores de los verificadores (`?paged=N`; no todos los feeds lo admiten).

Uso:
    python src/scrape_recent.py --per-feed 150 --pages 60 --since 2026-06-01
"""
import argparse
import re
import shutil
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path

import pandas as pd
import requests
import trafilatura

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0 (research; university project)"}
NS = {"c": "http://purl.org/rss/1.0/modules/content/"}
MIN_WORDS = 120
DELAY = 1.0   # segundos entre peticiones a artículos

FEEDS = {   # nombre: (url, label, kind)
    "El País":       ("https://feeds.elpais.com/mrss-s/pages/ep/site/elpais.com/portada", 0, "noticia"),
    "20minutos":     ("https://www.20minutos.es/rss/", 0, "noticia"),
    "Europa Press":  ("https://www.europapress.es/rss/rss.aspx", 0, "noticia"),
    "El Mundo":      ("https://e00-elmundo.uecdn.es/elmundo/rss/portada.xml", 0, "noticia"),
    "BBC Mundo":     ("https://feeds.bbci.co.uk/mundo/rss.xml", 0, "noticia"),
    "elDiario.es":   ("https://www.eldiario.es/rss/", 0, "noticia"),
    "Maldita":       ("https://maldita.es/malditobulo/feed/", 1, "desmentido"),
    "Newtral":       ("https://www.newtral.es/zona-verificacion/feed/", 1, "desmentido"),
    "EFE Verifica":  ("https://verifica.efe.com/feed/", 1, "desmentido"),
}
# Verificadores: solo desmentidos (no guías, explicativos ni "es cierto que...").
DEBUNK_RE = re.compile(r"\b(no,|falso|falsa|bulo|enga[ñn]os|manipulad|no es (cierto|real|actual)|"
                       r"no (hay|existe) (constancia|prueba)|desmiente|montaje|fake)", re.I)
TAG_RE = re.compile(r"<[^>]+>")


def strip_html(s):
    return " ".join(unescape(TAG_RE.sub(" ", s or "")).split())


def read_feed(url):
    r = requests.get(url, headers=UA, timeout=20)
    r.raise_for_status()
    for it in ET.fromstring(r.content).iter("item"):
        date = it.findtext("pubDate")
        try:
            date = parsedate_to_datetime(date).replace(tzinfo=None) if date else None
        except (TypeError, ValueError):
            date = None
        yield dict(title=strip_html(it.findtext("title")), link=(it.findtext("link") or "").strip(),
                   date=date, html=it.findtext("c:encoded", namespaces=NS) or "",
                   cats=[c.text or "" for c in it.findall("category")])


def article_text(item):
    body = strip_html(item["html"])
    if len(body.split()) >= MIN_WORDS:
        return body
    time.sleep(DELAY)
    try:
        page = requests.get(item["link"], headers=UA, timeout=20).text
        return trafilatura.extract(page, include_comments=False, include_tables=False) or ""
    except requests.RequestException:
        return ""


def feed_items(url, pages):
    """Entradas del feed y de sus páginas anteriores, hasta que una no aporte enlaces nuevos."""
    seen = set()
    for page in range(1, pages + 1):
        if page > 1:
            time.sleep(DELAY)
        try:
            items = list(read_feed(url if page == 1 else f"{url}?paged={page}"))
        except (requests.RequestException, ET.ParseError):
            if page == 1:
                raise
            return
        new = [it for it in items if it["link"] not in seen]
        if not new:
            return
        seen.update(it["link"] for it in new)
        yield from new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-feed", type=int, default=40, help="máx. artículos nuevos por fuente")
    ap.add_argument("--pages", type=int, default=1, help="páginas de cada feed de verificadores")
    ap.add_argument("--since", default="2026-06-01", help="descarta artículos anteriores")
    ap.add_argument("--out", default=str(ROOT / "data" / "recent" / "recent.csv"))
    a = ap.parse_args()
    since = pd.Timestamp(a.since)
    out = Path(a.out)
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    known = set(old["Link"]) if len(old) else set()

    rows = []
    for source, (url, label, kind) in FEEDS.items():
        kept = 0
        try:
            for it in feed_items(url, a.pages if kind == "desmentido" else 1):
                if kept >= a.per_feed:
                    break
                if it["date"] is None or it["date"] < since or not it["link"] or it["link"] in known:
                    continue
                if kind == "desmentido" and not (DEBUNK_RE.search(it["title"]) or "Fakes" in it["cats"]):
                    continue
                text = article_text(it)
                if len(text.split()) < MIN_WORDS:
                    continue
                rows.append(dict(Category="Fake" if label else "True", Topic="", Source=source,
                                 Headline=it["title"], Text=text, Link=it["link"], label=label,
                                 Date=it["date"].date().isoformat(), kind=kind))
                known.add(it["link"])
                kept += 1
        except Exception as e:   # un feed caído no debe parar el resto
            print(f"[{source}] error: {str(e)[:80]}")
        print(f"[{source}] {kept} artículos nuevos", flush=True)

    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    if df.empty:
        print("No se ha recogido ningún artículo.")
        return
    df = df.drop(columns="Id", errors="ignore").drop_duplicates("Link").reset_index(drop=True)
    df.insert(0, "Id", range(1, len(df) + 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.copy(out, out.with_suffix(".bak.csv"))
    df.to_csv(out, index=False)
    print(f"\n{len(df)} artículos ({len(rows)} nuevos) -> {out}")
    print(df.groupby(["kind", "Source"]).size())


if __name__ == "__main__":
    main()
