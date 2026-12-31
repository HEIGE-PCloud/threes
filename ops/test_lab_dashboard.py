"""Exercise the Mac monitor entirely in memory and temporary directories."""

import gzip
import io
import ipaddress
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from . import lab_dashboard as dashboard
else:
    import lab_dashboard as dashboard


class LabDashboardTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "latest.json"

    def test_cache_retains_latest_and_bounded_history(self):
        self.cache.write_text("truncated")
        feed = dashboard.Feed(self.cache)
        feed.publish({"jobs": []})
        self.assertEqual(self.cache.read_text(), "truncated")
        feed.publish({"sample": {"time": 0}, "jobs": ["first"]})
        saved = json.loads(self.cache.read_bytes())
        self.assertEqual(saved["history"], [{"time": 0}])
        self.assertNotIn("sample", saved)
        self.assertFalse(self.cache.with_suffix(".tmp").exists())
        saved["history"] = [{"time": i} for i in range(720)]
        self.cache.write_text(json.dumps(saved))
        restored = dashboard.Feed(self.cache)
        restored.publish({"sample": {"time": 720}, "jobs": ["new"]})
        snapshot = json.loads(dashboard.Feed(self.cache).encode())
        self.assertEqual(snapshot["jobs"], ["new"])
        self.assertEqual([x["time"] for x in snapshot["history"]], list(range(1, 721)))
        self.assertGreaterEqual(snapshot["served"], snapshot["received"])

    def test_invalid_samples_do_not_poison_history(self):
        self.cache.write_text("null")
        feed = dashboard.Feed(self.cache)
        with self.assertRaises(ValueError):
            feed.publish({"sample": {"time": float("nan")}})
        feed.publish({"sample": {"time": 1}})
        self.assertEqual(json.loads(feed.encode())["history"], [{"time": 1}])

    def test_completed_report_is_archived_outside_the_site(self):
        feed = dashboard.Feed(self.cache)
        job = {"state": "running", "id": "12", "report": {"mean": 1}}
        feed.publish({"sample": {"time": 0}, "jobs": [job]})
        out = self.root / "experiment-12.json"
        self.assertFalse(out.exists())
        job.update(state="complete", report={"mean": 3})
        feed.publish({"sample": {"time": 1}, "jobs": [job]})
        self.assertEqual(json.loads(out.read_text()), {"mean": 3})
        self.assertEqual(self.get("/experiment-12.json")[0], 404)

    def test_peer_access(self):
        server = SimpleNamespace(lan=None)

        def allowed(address):
            return dashboard.Server.verify_request(server, None, (address, 56789))

        self.assertTrue(allowed("127.0.0.1"))
        self.assertFalse(allowed("192.168.1.22"))
        server.lan = ipaddress.ip_network("192.168.1.0/24")
        self.assertTrue(allowed("127.0.0.1"))
        self.assertTrue(allowed("192.168.1.22"))
        self.assertFalse(allowed("192.168.2.22"))

    def test_swipe_feed_and_archive_are_independent(self):
        (self.root / "swipe.html").write_text("Online")
        (self.root / "lab.html").write_text("Archived")
        self.assertEqual(gzip.decompress(self.get("/", swipe=True)[2]), b"Online")
        self.assertEqual(gzip.decompress(self.get("/")[2]), b"Archived")
        feed = dashboard.Feed(self.cache)
        feed.publish({"sample": {"gpu": 99}, "generations": [{"generation": 0}]})
        latest = json.loads(feed.encode())
        self.assertEqual(latest["history"], [{"gpu": 99}])
        self.assertEqual(latest["generations"], [{"generation": 0}])

    def get(self, path, host="localhost:8768", swipe=False):
        # Exercise real request parsing and response serialization without a socket.
        server = SimpleNamespace(
            server_port=8768, feed=dashboard.Feed(self.cache), swipe=swipe
        )
        request = Mock()
        request.getsockname.return_value = ("127.0.0.1", 8768)
        request.makefile.return_value = io.BytesIO(
            f"GET {path} HTTP/1.0\r\nHost: {host}\r\nAccept-Encoding: gzip\r\n\r\n".encode()
        )
        output = io.BytesIO()
        request.sendall.side_effect = output.write
        with patch.object(dashboard, "BASE", self.root):
            dashboard.Page(request, ("127.0.0.1", 56789), server)
        headers, body = output.getvalue().split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), headers, body

    def test_archive_only_serves_the_staged_report(self):
        page = self.root / "transformer-archive.html"
        self.assertEqual(self.get("/transformer-archive")[0], 404)
        page.symlink_to("latest.json")
        self.cache.write_text("{}")
        self.assertEqual(self.get("/transformer-archive")[0], 404)
        page.unlink()
        page.write_text("Archived training curves")
        status, headers, body = self.get("/transformer-archive")
        self.assertEqual(status, 200)
        self.assertIn(b"Content-Type: text/html", headers)
        self.assertEqual(gzip.decompress(body), b"Archived training curves")
        self.assertEqual(self.get("/transformer-archive/metrics")[0], 404)

    def test_only_monitor_and_metrics_are_served(self):
        (self.root / "lab.html").write_text("lab")
        status, headers, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Content-Type: text/html", headers)
        self.assertIn(b"Content-Security-Policy:", headers)
        self.assertEqual(gzip.decompress(body), b"lab")
        status, headers, body = self.get("/metrics", "127.0.0.1:8768")
        self.assertEqual(status, 200)
        self.assertIn(b"Content-Type: application/json", headers)
        self.assertIn(b"Cache-Control: no-store", headers)
        self.assertEqual(json.loads(gzip.decompress(body))["history"], [])
        self.assertEqual(self.get("/latest.json")[0], 404)
        self.assertEqual(self.get("/metrics", "localhost:8767")[0], 403)
        self.assertEqual(self.get("/metrics", "example.invalid:8768")[0], 403)
