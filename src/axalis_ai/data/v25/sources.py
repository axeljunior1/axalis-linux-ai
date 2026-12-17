"""Collecte de références uniquement. Aucune entrée réseau dans le train."""
import concurrent.futures
import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT/"data/v25"
CACHE = ROOT/"data/raw/v25"
COMMIT = "351b676082e45e45752d2cdc1b5b65f261caf9c1"
GIT = f"https://raw.githubusercontent.com/tldr-pages/tldr/{COMMIT}/"
URLS = {
    "bash.html":"https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html",
    "bash-license.html":"https://www.gnu.org/software/bash/manual/html_node/Introduction.html",
    "coreutils.html":"https://www.gnu.org/software/coreutils/manual/html_node/head-invocation.html",
    "gnu-license.html":"https://www.gnu.org/software/coreutils/manual/html_node/index.html",
    "debian-head.html":"https://manpages.debian.org/bookworm/coreutils/head.1.en.html",
    "tldr-license.md":GIT+"LICENSE.md",
    **{f"tldr-{cmd}.md":GIT+f"pages/common/{cmd}.md" for cmd in
       ("head","tail","wc","ls","cut","sort","grep","du","cat","find","basename","dirname")}
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(name):
    target = CACHE/name
    if not target.exists():
        req = urllib.request.Request(URLS[name],headers={"User-Agent":"AXALIS-reference/2.5"})
        with urllib.request.urlopen(req,timeout=22) as response:
            if not response.url.startswith("https://"):
                raise ValueError("Redirection non sécurisée")
            raw=response.read(2_000_001)
            if not 100 < len(raw) <= 2_000_000:
                raise ValueError("Taille inattendue")
            raw.decode("utf-8")
            target.write_bytes(raw)
    return target


def metadata(path):
    name=path.name
    raw=path.read_bytes()
    text=raw.decode()
    author="Free Software Foundation, Inc."
    if name.startswith("tldr-"):
        author="tldr-pages team et contributeurs"
        license_id="CC-BY-4.0"
        revision=COMMIT
        if "Attribution 4.0" not in (CACHE/"tldr-license.md").read_text(encoding="utf-8"):
            raise ValueError("Licence tldr modifiée")
    elif name.startswith("debian"):
        license_id="GPL-3.0-or-later (page head)"
        revision="Debian bookworm, coreutils 9.1"
        if "GPLv3+" not in text:
            raise ValueError("Licence Debian non identifiée")
    else:
        license_id="GFDL-1.3-or-later (voir mentions de la page)"
        revision="Bash 5.3" if name.startswith("bash") else "Coreutils 9.12"
        if "GNU Free Documentation License, Version 1.3" not in text:
            raise ValueError("Licence GNU non identifiée")
    commands={}
    if name.startswith("tldr-") and name!="tldr-license.md":
        command=name[5:-3]
        if not text.startswith("# "+command+"\n"):
            raise ValueError(name)
        examples=re.findall(r"^\x60"+command+r" (.*)\x60$",text,re.M)
        commands[command]=sorted(set(re.findall(r"(?<!\w)--?[a-zA-Z][a-zA-Z-]*","\n".join(examples))))
    if name in ("coreutils.html","debian-head.html"):
        commands["head"]=[opt for opt in ["--lines","--bytes","--quiet","--verbose"] if opt in text]
    if name=="bash.html" and "pwd" in text:
        commands["pwd"]=[opt for opt in ["-L","-P"] if opt in text]
    return dict(file=name,url=URLS[name],revision=revision,author=author,license=license_id,
                fetched=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).date().isoformat(),
                sha256=digest(raw),bytes=len(raw),use="reference_only",options=commands)


def collect():
    CACHE.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        paths=list(pool.map(fetch,URLS))
    entries=[metadata(path) for path in paths]
    lock=BASE/"references.json"
    if lock.exists():
        previous=json.loads(lock.read_text(encoding="utf-8"))
        for r in entries:
            r["fetched"]=next(x["fetched"] for x in previous if x["file"]==r["file"])
        if previous!=entries:
            raise ValueError("Source modifiée : examiner avant de versionner une nouvelle révision")
    else:
        lock.write_text(json.dumps(entries,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(len(entries),"références contrôlées",sum(e["bytes"] for e in entries),"octets")


if __name__=="__main__":
    collect()
