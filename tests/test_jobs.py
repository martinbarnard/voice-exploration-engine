"""Job queue and job routes, with a stub in place of the GPU worker.

  .venv/bin/python -m unittest discover tests
"""

import hashlib
import os
import shutil
import tempfile
import threading
import time
import unittest

import numpy as np

_TMP = tempfile.TemporaryDirectory()
os.environ["BREEZE2_DATA_DIR"] = _TMP.name  # before breeze2.maps reads it

from fastapi.testclient import TestClient  # noqa: E402

from breeze2 import server  # noqa: E402
from breeze2.check import match  # noqa: E402
from breeze2.jobs import JobError, Jobs  # noqa: E402
from breeze2.worker import WorkerError  # noqa: E402


class StubWorker:
    """Takes 0.2 s a job, one at a time, and records the order jobs ran in."""

    def __init__(self, load_kwargs, idle_timeout):
        self.idle_timeout, self.info, self.last_error = idle_timeout, None, None
        self.loaded, self.idle_for, self.ran = False, 0.0, []
        self._lock = threading.Lock()

    @property
    def busy(self):
        return self._lock.locked()

    def probe(self):
        return False

    def load(self):
        with self._lock:
            time.sleep(0.2)
            self.loaded = True
            return {"device": "stub"}

    def unload(self):
        if not self._lock.acquire(blocking=False):
            return False
        self.loaded = False
        self._lock.release()
        return True

    def shutdown(self):
        pass

    def run(self, **job):
        with self._lock:
            time.sleep(0.2)
            self.ran.append(job["text"])
            if "FAIL" in job["text"]:
                raise WorkerError("oom", "GPU out of memory (stub)")
            return np.zeros(2400, dtype="float32"), 4242 if job.get("seed", -1) < 0 else job["seed"], "stub"


class JobsTest(unittest.TestCase):
    def test_runs_in_submission_order_and_reports_position(self):
        jobs, ran = Jobs(), []
        ids = [jobs.submit(lambda i=i: (time.sleep(0.05), ran.append(i), {"n": i})[2], kind="t")["id"] for i in range(4)]
        self.assertEqual(jobs.get(ids[3])["ahead"], 3)
        self.assertEqual([jobs.get(i, wait=5)["status"] for i in ids], ["done"] * 4)
        self.assertEqual(ran, [0, 1, 2, 3])
        self.assertEqual(jobs.get(ids[2])["result"], {"n": 2})

    def test_failures_keep_their_message_and_never_stay_running(self):
        jobs = Jobs()

        def boom():
            raise JobError("no VRAM")

        a, b = jobs.submit(boom, kind="t"), jobs.submit(lambda: 1 / 0, kind="t")
        self.assertEqual(jobs.get(a["id"], wait=5)["error"], "no VRAM")
        self.assertIn("ZeroDivisionError", jobs.get(b["id"], wait=5)["error"])
        self.assertEqual([j["status"] for j in jobs.list()], ["failed", "failed"])

    def test_dismiss_only_finished_and_unknown_is_keyerror(self):
        jobs, gate = Jobs(), threading.Event()
        j = jobs.submit(lambda: gate.wait(5) and {}, kind="t")
        self.assertFalse(jobs.dismiss(j["id"]))
        gate.set()
        jobs.get(j["id"], wait=5)
        self.assertTrue(jobs.dismiss(j["id"]))
        with self.assertRaises(KeyError):
            jobs.get(j["id"])

    def test_wait_returns_early_when_not_finished(self):
        jobs, gate = Jobs(), threading.Event()
        j = jobs.submit(lambda: gate.wait(5) and {}, kind="t")
        t = time.time()
        self.assertEqual(jobs.get(j["id"], wait=0.2)["status"], "running")
        self.assertLess(time.time() - t, 1)
        gate.set()


class RoutesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.ModelWorker = StubWorker
        cls.ctx = TestClient(server.app)
        cls.http = cls.ctx.__enter__()
        cls.map = cls.http.post("/api/maps", json={
            "name": "t", "description": "A calm voice.", "seed": 7, "probe": "Hello.",
            "axes": [{"a": "quiet", "b": "loud"}, {"a": "young", "b": "old"}]}).json()

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)

    def done(self, res):
        self.assertEqual(res.status_code, 202, res.text)
        job = self.http.get(f"/api/jobs/{res.json()['id']}", params={"wait": 20}).json()
        self.assertEqual(job["status"], "done", job)
        return job["result"]

    def test_render_then_clone_then_speak_are_saved(self):
        mid = self.map["id"]
        a = self.http.post(f"/api/maps/{mid}/render", json={"x": 0.5, "y": -0.5})
        b = self.http.post(f"/api/maps/{mid}/render", json={"x": 0.5, "y": -0.5})  # queued behind a
        first, second = self.done(a), self.done(b)
        self.assertEqual([first["take"], second["take"]], [0, 1])  # no two takes share a number
        here = [r for r in self.http.get(f"/api/maps/{mid}").json()["renders"] if (r["x"], r["y"]) == (0.5, -0.5)]
        self.assertEqual(len(here), 2)

        clone = self.done(self.http.post(f"/api/maps/{mid}/renders/{first['id']}/clone", json={"text": " New line. "}))
        self.assertEqual((clone["kind"], clone["text"], clone["take_seed"]), ("clone", "New line.", first["seed"]))
        speech = self.done(self.http.post("/api/speak", json={"text": "Hi.", "description": "A calm man.", "seed": 99}))
        self.assertEqual((speech["kind"], speech["seed"]), ("speech", 99))
        for rec in (clone, speech):
            wav = self.http.get(f"/api/saved/{rec['kind']}/{rec['id']}.wav")
            self.assertEqual((wav.status_code, wav.content[:4]), (200, b"RIFF"))
            self.assertTrue(rec["path"].endswith(f"{rec['id']}.wav"))
        saved = self.http.get("/api/queue").json()["saved"]
        self.assertEqual({s["id"] for s in saved} >= {clone["id"], speech["id"]}, True)

    def test_load_then_unload_and_unload_never_interrupts(self):
        loaded = self.done(self.http.post("/api/model/load"))
        self.assertEqual((loaded["loaded"], loaded["device"]), (True, "stub"))
        self.assertTrue(self.http.get("/health").json()["loaded"])
        busy = self.http.post("/api/speak", json={"text": "Hi.", "description": "A calm man."})
        refused = self.http.post("/api/model/unload").json()
        self.assertEqual((refused["unloaded"], "waiting or running" in refused["reason"]), (False, True))
        self.done(busy)
        self.assertEqual(self.http.post("/api/model/unload").json(), {"unloaded": True, "loaded": False})
        self.assertFalse(self.http.get("/health").json()["loaded"])

    def test_baked_voices_point_back_at_their_take(self):
        mid = self.map["id"]
        take = self.done(self.http.post(f"/api/maps/{mid}/render", json={"x": -1, "y": 1}))
        self.http.post(f"/api/maps/{mid}/renders/{take['id']}/bake")
        baked = [b for b in self.http.get("/api/baked").json() if b.get("render_id") == take["id"]]
        self.assertEqual(len(baked), 1)
        b = baked[0]
        self.assertEqual((b["map_id"], b["x"], b["y"], b["seed"], b["transcript"], b["description"]),
                         (mid, -1.0, 1.0, take["seed"], "Hello.", "A calm voice."))
        wav = self.http.get(f"/api/baked/{b['stem']}.wav")
        self.assertEqual((wav.status_code, wav.content[:4]), (200, b"RIFF"))
        self.assertEqual(self.http.get("/api/baked/..%2Fmaps%2Fx.wav").status_code, 404)

    def test_voice_card_follows_the_clip(self):
        mid = self.map["id"]
        take = self.done(self.http.post(f"/api/maps/{mid}/render", json={"x": 2, "y": 2}))
        self.http.patch(f"/api/maps/{mid}/renders/{take['id']}", json={"tags": ["keeper"], "note": "nice"})
        stem = self.http.post(f"/api/maps/{mid}/renders/{take['id']}/bake").json()["stem"]
        card = self.http.get(f"/api/baked/{stem}.json").json()
        wav = self.http.get(card["audio"]["url"])  # the card's own link, + signs and all
        self.assertEqual((wav.status_code, wav.content[:4]), (200, b"RIFF"))
        self.assertEqual(card["audio"]["sha256"], hashlib.sha256(wav.content).hexdigest())
        self.assertEqual((card["format"], card["id"], card["name"], card["transcript"], card["description"]),
                         ("voice-card/1", stem, "t", "Hello.", "A calm voice."))
        self.assertEqual((card["audio"]["seconds"], card["audio"]["sample_rate"]), (0.1, 24000))
        self.assertTrue(card["audio"]["path"].endswith(stem + ".wav"))
        self.assertEqual(card["source"], {"engine": "breeze2", "map_id": mid, "render_id": take["id"],
                                          "x": 2.0, "y": 2.0, "seed": take["seed"]})
        self.assertEqual((card["tags"], card["note"]), (["keeper"], "nice"))
        self.assertIn(card, self.http.get("/api/baked", params={"cards": 1}).json())
        self.assertNotIn("format", self.http.get("/api/baked").json()[0])  # the plain listing is unchanged

        # The same take baked again with different audio keeps its stem: only the hash says so.
        path = os.path.join(_TMP.name, "baked", stem + ".wav")
        with open(path, "ab") as f:
            f.write(b"\0\0")
        again = self.http.get(f"/api/baked/{stem}.json").json()
        self.assertEqual(again["id"], card["id"])
        self.assertNotEqual(again["audio"]["sha256"], card["audio"]["sha256"])

        # A voice outlives its map: still a card, with the parts that came from the map empty.
        os.rename(os.path.join(_TMP.name, "maps", mid + ".json"), os.path.join(_TMP.name, "maps", mid + ".gone"))
        try:
            orphan = self.http.get(f"/api/baked/{stem}.json").json()
        finally:
            os.rename(os.path.join(_TMP.name, "maps", mid + ".gone"), os.path.join(_TMP.name, "maps", mid + ".json"))
        self.assertEqual((orphan["name"], orphan["source"]["render_id"], orphan["transcript"], orphan["tags"]),
                         (None, None, "Hello.", []))
        with open(os.path.join(_TMP.name, "maps", "broken-map.json"), "w") as f:
            f.write("{}")  # a map file with nothing in it
        for ext in ("wav", "txt"):
            shutil.copyfile(os.path.join(_TMP.name, "baked", f"{stem}.{ext}"),
                            os.path.join(_TMP.name, "baked", f"broken-map_x+0.00_y+0.00_seed5.{ext}"))
        try:
            broken = self.http.get("/api/baked/broken-map_x+0.00_y+0.00_seed5.json")
            self.assertEqual((broken.status_code, broken.json()["name"]), (200, None))
            self.assertEqual(self.http.get("/api/baked").status_code, 200)
        finally:
            os.remove(os.path.join(_TMP.name, "maps", "broken-map.json"))
        self.assertEqual(self.http.get("/api/baked/nosuch_x+0.00_y+0.00_seed1.json").status_code, 404)
        self.assertEqual(self.http.get("/api/baked/..%2Fmaps%2Fx.json").status_code, 404)

    def test_failed_job_is_listed_until_dismissed(self):
        res = self.http.post("/api/speak", json={"text": "FAIL", "description": "x"})
        job = self.http.get(f"/api/jobs/{res.json()['id']}", params={"wait": 20}).json()
        self.assertEqual((job["status"], job["error"]), ("failed", "GPU out of memory (stub)"))
        self.assertIn(job["id"], [j["id"] for j in self.http.get("/api/queue").json()["jobs"]])
        self.assertEqual(self.http.delete(f"/api/jobs/{job['id']}").status_code, 200)
        self.assertEqual(self.http.get(f"/api/jobs/{job['id']}").status_code, 404)

    def test_bad_requests_never_start_a_job(self):
        mid = self.map["id"]
        self.assertEqual(self.http.post(f"/api/maps/{mid}/render", json={"x": 99, "y": 0}).status_code, 400)
        self.assertEqual(self.http.post(f"/api/maps/{mid}/renders/nosuch/clone", json={"text": "x"}).status_code, 404)
        self.assertEqual(self.http.post("/api/speak", json={"text": "   ", "description": "x"}).status_code, 400)
        self.assertEqual(self.http.get("/api/saved/clone/..%2F..%2Fmaps.wav").status_code, 404)
        self.assertEqual(self.http.get("/api/saved/maps/x.wav").status_code, 404)
        self.assertEqual([j for j in self.http.get("/api/queue").json()["jobs"] if j["status"] != "failed"], [])


class MatchTest(unittest.TestCase):
    def test_word_match_ignores_case_punctuation_and_events(self):
        self.assertEqual(match("Hello (laugh) there, mince-pies!", "hello there mince pies"), 1.0)
        self.assertEqual(match("one two three four", "something else"), 0.0)


if __name__ == "__main__":
    unittest.main()
