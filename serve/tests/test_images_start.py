"""(Lapilli, v0.18) An image asked for while the server starts. The page and the API answer before the models are checked, and a server of
one model loads it with no turn of the router (Service.start_load): that load was refused while the image had the card, and a refused
load of the start ends the server. The real router, registry and queue of the tab; sd-server is a flag, the engine a scripted one."""
from __future__ import annotations

import time
import unittest

from serve import images as I
from serve.frontend import ChatTemplate
from serve.images_cards import give_cards
from serve.router import Router
from serve.service import Service
from serve.startup import Registry, Shared
from serve.tests.images_beside import ME, SlotEngine, Tab
from serve.tests.test_co_resident import TEMPLATE
from serve.util.text import ByteTokenizer


class Start(unittest.TestCase):
    """A server of one model, whose checks are under way."""

    def start(self, max_loaded=1):
        self.events, self.registry = [], Registry([("A", "A.basalt")])
        self.router = Router([], shared=Shared(None), registry=self.registry, max_loaded=max_loaded)
        self.router.voice = None
        self.tab = self.router.images = Tab(self.router, 0, self.events)
        self.addCleanup(self.tab.close)
        self.addCleanup(self.tab.free.set)

    def checked(self):
        """The model passed its checks: on the router, not loaded yet (serve/server.py, register)."""
        tok = ByteTokenizer()
        self.engine = SlotEngine(tok, "A", self.events)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE), model_name="A")
        self.svc.gpu_indices, self.svc.gpu_index = [0], 0
        give_cards(self.router, self.svc)
        self.router.add_service(self.svc, 0)
        self.registry.finish()

    def image(self):
        return self.tab.submit(I.check({"prompt": "a fox"}))

    def until(self, what, seconds=10):
        end = time.monotonic() + seconds
        while not what():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.01)

    def test_before_the_model_is_checked_it_is_refused_as_a_request_is(self):
        for max_loaded in (1, 2):
            with self.subTest(max_loaded=max_loaded):
                self.start(max_loaded)
                job = self.image()
                self.assertTrue(job.done.wait(10))
                self.assertEqual((job.state, job.error),
                                 ("failed", "the server is starting: 0 of 1 models checked; try again shortly"))
                self.checked()
                self.svc.start_load()
                self.until(lambda: not self.svc.loading)
                self.assertIsNone(self.svc.boot_error)
                self.assertEqual(self.events, [("start", "A")])

    def test_the_load_of_the_start_waits_for_an_image_under_way(self):
        """Asked between the checks and that load: the image has the card first."""
        for max_loaded in (1, 2):
            with self.subTest(max_loaded=max_loaded):
                self.start(max_loaded)
                self.tab.free.clear()
                self.checked()
                job = self.image()
                self.until(lambda: job.state == "generating")
                self.svc.start_load()
                time.sleep(0.3)
                self.assertEqual((self.svc.boot_error, self.svc.loading, self.tab.up), (None, True, True))
                self.tab.free.set()
                self.until(lambda: not self.svc.loading)
                self.assertEqual((job.state, self.svc.boot_error, self.engine.alive()), ("completed", None, True))
                self.assertEqual(self.events, [("start", ME), ("image", "1"), ("end", ME), ("start", "A")])


if __name__ == "__main__":
    unittest.main()
