import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from scripts.serve_ui import Handler


class TestUI(unittest.TestCase):
    def setUp(self):
        srv=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.port=srv.server_port
        self.origin=f"http://127.0.0.1:{self.port}"
        srv.hosts={self.origin[7:]}
        srv.local_hosts=set()
        srv.network=None
        srv.key="demo-session"
        threading.Thread(target=srv.serve_forever,daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

    def call(self,path,method="GET",**headers):
        conn=HTTPConnection("127.0.0.1",self.port,timeout=3)
        conn.request(method,path,body="{}" if method=="POST" else None,
                     headers={"Content-Type":"application/json",**headers})
        res=conn.getresponse()
        res.read()
        conn.close()
        return res.status

    def test_allowed_pages(self):
        self.assertEqual(self.call("/"),200)
        self.assertEqual(self.call("/../checkpoints/v2-hybrid.pt"),404)
        self.assertEqual(self.call("/pair"),404)
        self.assertEqual(self.call("/",Host="example.org"),403)

    def test_auth(self):
        self.assertEqual(self.call("/ask","POST",Origin="https://example.org"),403)
        self.assertEqual(self.call("/ask","POST",Origin=self.origin),401)
        self.assertEqual(self.call("/ask","POST",Origin=self.origin,
                                   **{"X-Axalis":"demo-session"}),400)
