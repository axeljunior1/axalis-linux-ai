"""Serveur local de démonstration. Pas d’accès au shell ou aux fichiers du client."""
import argparse
import hmac
import io
import ipaddress
import json
import secrets
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import segno
import torch
from src.axalis_ai.training.v2 import CK, ROOT, restore, tokenizer
from src.axalis_ai.inference.dialogue import Dialogue
from src.axalis_ai.inference import pointer, context, selective

STATIC = {"/": ("index.html","text/html; charset=utf-8"),
          "/app.js": ("app.js","text/javascript; charset=utf-8"),
          "/style.css": ("style.css","text/css; charset=utf-8")}


def neural_checkpoint():
    report = ROOT/"reports/comparison-v3.json"
    if report.is_file():
        profile = json.loads(report.read_bytes())["selected"]
        if profile in ("micro","v1"):
            path = CK/f"v3-{profile}.pt"
            if path.is_file():
                return path, "neural-3-"+profile
    return CK/"v2-v1-73.pt", "neural-2"


class Engine:
    def __init__(self):
        torch.set_num_threads(2)
        self.hybrid=Dialogue(torch.load(CK/"v2-hybrid.pt",map_location="cpu",weights_only=True))
        path,self.version=neural_checkpoint()
        self.model=restore(path)
        self.tok=tokenizer()
        if context.PATH.is_file():
            self.pointer,self.copy_version=selective.load()
        else:
            self.pointer=pointer.load() if pointer.PATH.is_file() else None
            self.copy_version="3.1"
        self.lock=threading.Lock()

    def reply(self, q, mode):
        if mode=="hybrid":
            kind,label,text=self.hybrid.predict(q)
            return dict(kind=kind,text=text,version="hybrid-2.1",intent=label)
        if mode=="pointer":
            if self.pointer is None:
                raise ValueError("Poids de copie indisponibles.")
            kind,label,text=self.pointer.predict(q)
            return dict(kind="structured" if kind=="answer" else kind,text=text,
                        version="pointer-"+self.copy_version,intent=label)
        ids=self.tok.prompt(q)
        if len(ids)>176:
            raise ValueError("Question trop longue pour le modèle neuronal. Raccourcis-la.")
        raw=self.tok.decode(self.model.generate(ids,80),errors="replace")
        return dict(kind="raw",version=self.version,text="".join(c for c in raw if c.isprintable() or c=="\n") or "Réponse vide.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def send(self,data,code=200,mime="application/json; charset=utf-8"):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(code)
        for k,v in {"Content-Type":mime,"Content-Length":str(len(data)),
                    "Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
                    "Referrer-Policy":"no-referrer",
                    "Content-Security-Policy":"default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"}.items():
            self.send_header(k,v)
        self.end_headers()
        self.wfile.write(data)

    def permitted(self):
        addr=ipaddress.ip_address(self.client_address[0])
        return (self.headers.get("Host") in self.server.hosts and
                (addr.is_loopback or (self.server.network and addr in self.server.network)))

    def local(self):
        return ipaddress.ip_address(self.client_address[0]).is_loopback and self.headers.get("Host") in self.server.local_hosts

    def do_GET(self):
        if not self.permitted():
            return self.send({},403)
        path=urlsplit(self.path).path
        if path in STATIC:
            name,mime=STATIC[path]
            return self.send((ROOT/"web"/name).read_bytes(),mime=mime)
        if path=="/status":
            return self.send(dict(local=self.local(),wifi=bool(self.server.network),pointer=bool(getattr(getattr(self.server,"engine",None),"pointer",None)),
                                  copy_version=getattr(getattr(self.server,"engine",None),"copy_version",None)))
        if self.local() and self.server.network and path=="/pair":
            link=self.server.link+"#"+self.server.key
            buf=io.BytesIO()
            segno.make(link,micro=False).save(buf,kind="png",scale=7)
            import base64
            return self.send(dict(qr=base64.b64encode(buf.getvalue()).decode(),
                                  url=self.server.link,pin=self.server.pin))
        return self.send({},404)

    def do_POST(self):
        if not self.permitted() or self.headers.get("Origin")!="http://"+self.headers.get("Host",""):
            return self.send({},403)
        if self.headers.get_content_type()!="application/json" or self.headers.get("Transfer-Encoding"):
            return self.send({},400)
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=4096:
                return self.send({},413)
            data=json.loads(self.rfile.read(n))
            if not isinstance(data,dict):
                raise ValueError
        except (ValueError,TypeError):
            return self.send({},400)
        if self.path=="/pair":
            with self.server.guard:
                attempts=self.server.attempts[self.client_address[0]]
                now=time.monotonic()
                while attempts and now-attempts[0]>60:
                    attempts.popleft()
                if len(attempts)>=5:
                    return self.send({},429)
                attempts.append(now)
            if hmac.compare_digest(str(data.get("pin","")).encode(),self.server.pin.encode()):
                return self.send(dict(key=self.server.key))
            return self.send({},403)
        if self.path!="/ask":
            return self.send({},404)
        if not self.local() and not hmac.compare_digest(self.headers.get("X-Axalis","").encode(),self.server.key.encode()):
            return self.send({},401)
        q,mode=data.get("q"),data.get("mode")
        if not isinstance(q,str) or not 1<=len(q.strip())<=500 or mode not in ("hybrid","neural","pointer"):
            return self.send(dict(error="Écris une question de 1 à 500 caractères."),400)
        engine=self.server.engine
        if not engine.lock.acquire(timeout=3):
            return self.send(dict(error="AXALIS est occupé. Réessaie dans un instant."),503)
        try:
            start=time.perf_counter()
            result=engine.reply(q.strip(),mode)
            result["ms"]=round((time.perf_counter()-start)*1000,1)
            self.send(result)
        except ValueError as exc:
            self.send(dict(error=str(exc)),400)
        except Exception:
            self.send(dict(error="Erreur du moteur local. Réessaie avec une autre question."),500)
        finally:
            engine.lock.release()


def serve(ip, prefix, port):
    network=ipaddress.ip_network(f"{ip}/{prefix}",strict=False) if ip else None
    if network and (not network.is_private or network.prefixlen<16 or network.version!=4):
        raise ValueError("Wi-Fi privé IPv4 attendu")
    engine=Engine()
    key=secrets.token_urlsafe(32)
    pin=f"{secrets.randbelow(10**8):08d}"
    local_hosts={f"127.0.0.1:{port}",f"localhost:{port}"}
    servers=[]
    for addr in ["127.0.0.1"]+([ip] if ip else []):
        srv=ThreadingHTTPServer((addr,port),Handler)
        srv.engine,srv.network,srv.key,srv.pin=engine,network,key,pin
        srv.local_hosts=local_hosts
        srv.hosts=local_hosts if addr=="127.0.0.1" else {f"{ip}:{port}"}
        srv.link=f"http://{ip}:{port}/"
        srv.guard,srv.attempts=threading.Lock(),defaultdict(deque)
        servers.append(srv)
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever,daemon=True).start()
    print(f"AXALIS http://127.0.0.1:{port}/",flush=True)
    servers[0].serve_forever()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--wifi")
    p.add_argument("--prefix",type=int,default=24)
    p.add_argument("--port",type=int,default=8765)
    args=p.parse_args()
    serve(args.wifi,args.prefix,args.port)
