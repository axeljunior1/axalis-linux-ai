import subprocess
from pathlib import Path

IMAGE = "debian@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e"
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", action="store_true")
    name = "references_v2.sh" if parser.parse_args().v2 else "debian.sh"
    script = Path(__file__).with_name(name).read_text(encoding="utf-8")
    subprocess.run([
        "docker", "run", "--rm", "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--user=65534:65534", "--pids-limit=32", "--memory=128m", "--cpus=1",
        "--tmpfs=/tmp:rw,noexec,nosuid,size=8m,mode=1777", "-i", IMAGE,
        "timeout", "20", "bash", "--noprofile", "--norc", "-s"
    ], input=script.encode(), timeout=45, check=True)
