from pathlib import Path
import subprocess

if __name__=="__main__":
    script=Path(__file__).with_name("references_v21.sh").read_text(encoding="utf-8")
    subprocess.run(["docker","run","--rm","-i","--pull=never","--network=none",
                    "--read-only","--cap-drop=ALL","--user=65534:65534",
                    "--hostname=axalis-demo","--memory=128m","--pids-limit=32",
                    "--cpus=1","--security-opt=no-new-privileges","axalis-v21-check",
                    "bash","-s"],input=script.encode(),check=True,timeout=30)
