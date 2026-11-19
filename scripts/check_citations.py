"""Check that every citation in paper/main.tex is in custom.bib and that every bib identifier resolves.

  python -I scripts/check_citations.py
arXiv ids: queried in one batch on export.arxiv.org (title must match the bib title).
URLs / ACL Anthology / DOIs: HTTP status (GET, redirects followed).
"""
import json
import os
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
bib = open(os.path.join(ROOT, "paper", "custom.bib"), encoding="utf-8").read()
tex = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()

entries = {}
for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", bib, re.S):
    entries[m.group(2).strip()] = m.group(3)
cites = {k.strip() for c in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex) for k in c.split(",")}
print("cited:", len(cites), "| bib entries:", len(entries))
print("cited but missing from bib:", sorted(cites - set(entries)) or "none")
print("in bib but not cited:", sorted(set(entries) - cites) or "none")


def field(body, name):
    m = re.search(name + r'\s*=\s*[\{"](.+?)[\}"],?\s*\n', body, re.S)
    return re.sub(r"[{}\s]+", " ", m.group(1)).strip() if m else None


def http_status(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (citation check)"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status
    except Exception as e:  # noqa: BLE001
        return getattr(e, "code", str(e)[:60])


report = []
arx = {k: field(b, "eprint") for k, b in entries.items() if field(b, "eprint")}
if arx:
    url = "https://export.arxiv.org/api/query?id_list=" + ",".join(arx.values()) + "&max_results=50"
    data = urllib.request.urlopen(url, timeout=90).read()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    got = {}
    for e in ET.fromstring(data).findall("a:entry", ns):
        i = e.find("a:id", ns).text.split("/abs/")[-1].split("v")[0]
        got[i] = " ".join(e.find("a:title", ns).text.split())
    for k, i in arx.items():
        bt = field(entries[k], "title")
        ok = i in got and re.sub(r"\W", "", got[i].lower()) == re.sub(r"\W", "", (bt or "").replace("\\&", "&").lower())
        report.append((k, f"arXiv:{i}", "OK" if ok else f"CHECK (api title: {got.get(i)!r})"))
for k, b in entries.items():
    if k in arx:
        continue
    for name in ("doi", "url"):
        v = field(b, name)
        if v:
            u = v if name == "url" else "https://doi.org/" + v
            report.append((k, u, http_status(u)))
            time.sleep(1)
    hp = re.search(r"\\url\{([^}]+)\}", b)
    if hp:
        report.append((k, hp.group(1), http_status(hp.group(1))))
for r in report:
    print(" | ".join(str(x) for x in r))
bad = [r for r in report if r[2] not in ("OK", 200)]
print("PROBLEMS:", bad or "none")
json.dump(report, open(os.path.join(ROOT, "results", "citation_check.json"), "w"), indent=1, default=str)
