"""(Lapilli) The Images tab beside the chat models, for the tests: its jobs, its queue and its worker are the real ones (serve/images.py),
sd-server is a flag; the chat models run on the scripted engines of test_co_resident. What both sides start and end goes to `events`."""
from __future__ import annotations

import threading
import time

from serve import images as I
from serve.images_cards import give_cards
from serve.tests.test_co_resident import CardEngine, CoResident

ME = "images"                                           # sd-server, in `events`


class SlotEngine(CardEngine):
    """An engine of `slots` slots (0: one answer at a time), which it says once it runs, as the real one does. The answers whose number is
    in `held` do not end."""
    slots = 0

    def __init__(self, *args):
        super().__init__(*args)
        self.held, self.begun = set(), 0

    def restart(self, tries=3):
        self.batch = 0
        super().restart(tries)
        self.batch = self.slots

    def queue_depth(self):                              # for /v1/status
        return 0

    def slot_view(self):
        return None

    def generate(self, *args, **kwargs):
        self.begun += 1
        mine = self.begun
        for event in super().generate(*args, **kwargs):
            while mine in self.held:
                time.sleep(0.01)
            yield event


class Tab(I.Images):
    """The tab on one card. While `free` is clear, the image being made goes on; one whose server was stopped meanwhile fails."""

    def __init__(self, router, card: int, events: list):
        self.up, self.events, self.free = False, events, threading.Event()
        self.free.set()
        super().__init__(I.ImagesConfig(server="sd-server", models="models", card=card), router)

    def files(self) -> dict:
        return {"turbo": {"diffusion_model": "t", "llm": "l", "vae": "v"}}

    def _alive(self) -> bool:
        return self.up

    def _start(self) -> None:
        self.events.append(("start", ME))
        self.up, self.server_state = True, "ready"

    def stop(self) -> None:
        if self.up:
            self.events.append(("end", ME))
        self.up, self.server_state = False, "stopped"

    def _generate(self, job) -> None:
        self.events.append(("image", job.id.split("-")[1]))
        job.state = "generating"
        while not self.free.wait(0.01):
            if job.cancel:
                return self._finish(job, "cancelled", "cancelled")
        self._finish(job, *(("completed",) if self.up else ("failed", "the image server stopped")))


class Beside(CoResident):
    """Models A and B on their cards, the tab on `CARD`."""
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}
    MAX = 2
    CARD = 0

    def setUp(self):
        super().setUp()
        self.router.voice = None
        self.tab = self.router.images = Tab(self.router, self.CARD, self.events)
        for s in self.router.engines:
            give_cards(self.router, s)                  # as serve/server.py does for each model

    def tearDown(self):
        self.tab.free.set()
        super().tearDown()
        self.tab.close()

    def fresh(self, *names):
        """`names` loaded, in that order (the last one shown), no request running, the events cleared."""
        for name in names:
            self.assertEqual(self.chat(name)[0], 200)
        self.wait_until(self.idle)
        self.assertEqual(self.loaded(), list(names))
        del self.events[:]

    def image(self):
        """A job as the page asks for one."""
        return self.tab.submit(I.check({"prompt": "a fox"}))

    def making(self):
        """A job whose image goes on until `self.tab.free` is set."""
        self.tab.free.clear()
        job = self.image()
        self.wait_until(lambda: job.state == "generating" or job.done.is_set())
        self.assertEqual((job.state, job.error), ("generating", None))
        return job

    def made(self, job, state="completed", error=None):
        self.assertTrue(job.done.wait(10), job.state)
        self.assertEqual((job.state, job.error), (state, error))
        self.wait_until(lambda: not self.router.loans)
        return job

    def answering(self, name, replies, key=None):
        """A chat request whose answer goes on until the engine's `release` is set."""
        self.engines[name].release.clear()
        before = self.engines[name].generating
        thread = self.chat_later(name, replies, key=key)
        self.wait_until(lambda: self.engines[name].generating == before + 1)
        return thread

    def up(self) -> list:
        """The engines that hold their cards."""
        return [n for n, e in self.engines.items() if e.up and not e.asleep]

    def story(self) -> list:
        """What started, made an image and ended, in order."""
        return self.order(("start", "image", "end", "sleep", "wake", "evict"))
