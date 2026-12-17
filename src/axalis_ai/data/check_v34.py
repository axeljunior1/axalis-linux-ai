"""Exécute uniquement les références reconstruites sur liste fermée."""
import json
import subprocess
from .v34 import read, LOCK, ROOT, sha
from .v25.check import script


def run():
    data = [r for s in ("train","validation","test") for r in read(s)]
    source,count = script(data)
    image = subprocess.check_output(["docker","image","inspect","--format={{.Id}}",
                                     "axalis-v21-check"],text=True).strip()
    options = ("docker run --rm --pull=never -i --network=none --read-only --cap-drop=ALL "
               "--user=65534:65534 --hostname=axalis-demo --memory=192m --pids-limit=32 "
               "--cpus=1 --tmpfs=/tmp:rw,noexec,nosuid,size=48m,mode=1777").split()
    subprocess.run(options+[image,"timeout","420","bash","-s"],input=source.encode(),
                   check=True,timeout=440)
    result = dict(image=image,corpus=sha(LOCK),distinct=count)
    (ROOT/"reports/check-v34.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    run()
