"""(Lapilli, v0.18) What the page says of a 503. It said "The engine is starting or restarting: try again in a moment." of every one: a
server paused by another program, cards another program uses, a model that did not start, a wait over --queue-timeout. Now a start is
said only when the server says so, or says nothing. The page's own refus() runs in node, in English and in French, on the sentences their
producers make here: none is copied."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve import router as R
from serve import service_load as L
from serve.tests.test_page_french_words import restart_hint

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")
# lapilli-langue.js and lapilli-refus.js whole, with sansPoint() as lapilli.js writes it, over the few globals they read
HARNESS = r"""
const fs = require("fs"), path = require("path"), vm = require("vm");
const [web, langue, texte] = process.argv.slice(-3);
const doc = {documentElement: {}, getElementById: () => null, querySelectorAll: () => [], querySelector: () => null};
const c = vm.createContext({document: doc, location: {hash: "", pathname: "/", search: ""}, history: {replaceState() {}},
  localStorage: {getItem: () => langue, setItem() {}}, console});
vm.runInContext(fs.readFileSync(path.join(web, "lapilli-langue.js"), "utf8"), c);
const page = fs.readFileSync(path.join(web, "lapilli.js"), "utf8");
vm.runInContext(/^const sansPoint = .+$/m.exec(page)[0], c);
vm.runInContext(fs.readFileSync(path.join(web, "lapilli-refus.js"), "utf8"), c);
(async () => {
  const dits = [];
  for (const [statut, message] of JSON.parse(texte)) {
    const r = {status: statut, json: async () => { if (message === null) throw new Error("not JSON"); return {error: {type: "server_error", message}}; }};
    c.r = r;
    const e = statut ? await vm.runInContext("refus(r)", c) : new TypeError(message);     // 0: what fetch throws, no answer
    c.e = e;
    dits.push([vm.runInContext("refusLu(e)", c).replace(/\u00a0/g, " "), !!e.pause]);
  }
  console.log(JSON.stringify(dits));
})();
"""
STARTS = {"en": "The engine is starting or restarting: try again in a moment.",
          "fr": "Le moteur démarre ou se relance : réessaie dans un instant."}
PAUSED = {"en": "This server is paused by another program. When it has finished, resume the server in About > Models.",
          "fr": "Un autre programme a mis ce serveur en pause. Quand il a fini, reprends le serveur dans À propos › Modèles."}


def raised(kind, call, *args) -> str:
    """The sentence of the `kind` that `call` raises."""
    try:
        call(*args)
    except kind as e:
        return str(e)
    raise AssertionError(f"{call} raised no {kind.__name__}")


def a_router(**more):
    return types.SimpleNamespace(**{"cv": threading.Condition(), "paused": False, "stopping": False, "pools": {}, "slept": False,
                                    "_sleep_control": False, "clock": R.Router.clock, "registry": None, **more})


def a_service(**more):
    return types.SimpleNamespace(**{"external_sleep": False, "boot_error": None, "booting": False, "on_loaded": None, "release_gpu": None,
                                    "before_load": None, "min_free_vram_mib": 0, "gpu_index": 0, "stopping": threading.Event(),
                                    "engine": types.SimpleNamespace(asleep=False), "loaded": lambda: False,
                                    "_vision_down": lambda: False, **more})


def listed(held: dict):
    """What NVML lists on each card (`held`: its (pid, bytes) pairs), under serve/util/vram.py's own words for them."""
    names = {4242: "blender", 77: "python -m trainer (v2); x"}
    return mock.patch.multiple(L.vram, processes=lambda g: held.get(g, []), _command=names.get)


def cards_in_use(held: dict = {}) -> str:
    """service_load's refusal while min_free_vram_mib is not free: its own check, its 15 s of patience on a clock that jumps."""
    now = iter(range(0, 10_000, 20))
    clock = types.SimpleNamespace(time=lambda: next(now), sleep=lambda s: None)
    svc = a_service(min_free_vram_mib=8000, free_vram_mib=lambda: 2000)
    with mock.patch.object(L, "time", clock), listed(held):
        return raised(L.GpuBusy, L.ServiceLoad._ensure_loaded, svc)


def wake_refused(free: dict, held: dict) -> str:
    """service_load's refusal to wake a model whose cards (`free`: the MiB free on each, 20,000 needed) still hold other programs."""
    class Asleep:
        def wake(self, vram_check):
            raise L.WakeBlocked(vram_check(dict.fromkeys(free, 20_000)))
    svc = a_service(engine=Asleep(), before_wake=None, WAKE_VRAM_WAIT_S=0)
    svc._wake_vram_check = lambda parked: L.ServiceLoad._wake_vram_check(svc, parked)
    with mock.patch.object(L.vram, "free_mib", free.get), listed(held), mock.patch("builtins.print"):
        return raised(L.GpuBusy, L.ServiceLoad._wake, svc)


def did_not_start() -> str:
    """The router's refusal for a model whose start-up checks failed (Router.await_model)."""
    slot = types.SimpleNamespace(name="gemma-4-26b-a4b", error="the pack is cut short")
    registry = types.SimpleNamespace(done=True, slot_for=lambda name: slot, wait=lambda name, s: (R.FAILED, slot))
    return raised(R.ModelUnavailable, R.Router.await_model, a_router(registry=registry), slot.name)


def waited_too_long(svc) -> str:
    turn = R.Turn(svc)
    turn.at = R.Router.clock() - 31
    return raised(R.QueueTimeout, R.Router.check_timeout, a_router(queue_timeout=30.0, queue=[turn], refused={"timeout": 0}), turn)


@unittest.skipUnless(NODE, "node is not installed")
class Refusals(unittest.TestCase):
    svc = types.SimpleNamespace(model="qwen4-35b-a3b")

    def said(self, lang: str, *messages, status: int = 503) -> list:
        r = subprocess.run([NODE, "-e", HARNESS, "--", str(ROOT / "serve" / "web"), lang, json.dumps([[status, m] for m in messages])],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_a_pause_says_who_and_the_way_out(self):
        paused, held = a_router(paused=True), a_router(slept=True)
        sentences = [str(R.Router.join(paused, self.svc).error), raised(R.ServerPaused, R.Router.preload, paused, self.svc),
                     str(R.Router.join(held, self.svc).error), raised(R.GpuBusy, R.Router.preload, held, self.svc),
                     raised(L.GpuBusy, L.ServiceLoad.ensure_loaded, a_service(external_sleep=True))]
        for lang in ("en", "fr"):
            self.assertEqual(self.said(lang, *sentences), [[PAUSED[lang], True]] * len(sentences), sentences)

    def test_a_start_is_said_when_the_server_says_so_or_says_nothing(self):
        checking = types.SimpleNamespace(status=lambda: {"checked": 1, "total": 3})
        sentences = [R.Router.starting_text(a_router(registry=checking)), restart_hint("the engine ended"),
                     "the engine is starting (a minute or two); try again shortly", None]
        self.assertIn(sentences[2], (ROOT / "serve" / "service_prompt.py").read_text(encoding="utf-8"))
        for lang in ("en", "fr"):
            self.assertEqual(self.said(lang, *sentences), [[STARTS[lang], False]] * len(sentences), sentences)

    def test_anything_else_is_said_in_the_servers_own_words(self):
        busy, wait, failed = cards_in_use(), waited_too_long(self.svc), did_not_start()
        self.assertIn("in use by another program", busy)
        got = self.said("en", busy, wait, failed)
        self.assertEqual(got, [[f"The server returned 503: {m}.", False] for m in (busy, wait, failed)])
        fr = [t for t, _ in self.said("fr", busy, wait, failed)]
        self.assertTrue(all(t.startswith("Le serveur a répondu 503 : ") and t.endswith(".") for t in fr), fr)
        self.assertIn("un autre programme", fr[0])
        self.assertIn("queue-timeout", fr[1])
        self.assertNotIn(STARTS["fr"], fr)

    def test_a_resume_while_another_program_still_has_the_cards(self):
        """About > Models' Resume (POST /wake) after a POST /sleep: the French page said why in English ("GPU 0 needs 20000 MiB and...").
        A load names who holds the card the same way."""
        gib = 2**30
        one = wake_refused({0: 812}, {0: [(4242, int(27.4 * gib))]})
        two = wake_refused({0: 812, 1: 19_000}, {0: [(4242, int(27.4 * gib)), (77, None)], 1: [(77, 12 * gib)]})
        alone = wake_refused({1: 812}, {})
        self.assertIn("GPU 0 needs 20000 MiB and has 812 MiB free; held by pid 4242 (blender) 27.4 GiB on GPU 0 - the model stays", one)
        said = [t.replace("\u202f", " ") for t, _ in self.said("fr", one, two, alone)]
        start, end = "Le serveur a répondu 503 : le modèle ne se réveille pas : il lui faut 20 000 Mo sur la carte ", " ; il reste en veille tant qu'elle n'est pas libre."
        self.assertEqual(said, [
            f"{start}0, qui en a 812 de libres ; cette mémoire est tenue par pid 4242 (blender), 27,4 Go sur la carte 0{end}",
            f"{start}0, qui en a 812 de libres, et 20 000 Mo sur la carte 1, qui en a 19 000 de libres ; cette mémoire est tenue par "
            "pid 4242 (blender), 27,4 Go sur la carte 0 ; pid 77 (python -m trainer (v2); x), une part illisible sur la carte 0 ; "
            f"pid 77 (python -m trainer (v2); x), 12,0 Go sur la carte 1{end}",
            f"{start}1, qui en a 812 de libres{end}"])
        self.assertEqual(self.said("en", one), [[f"The server returned 503: {one}.", False]])
        load = self.said("fr", cards_in_use({0: [(4242, int(27.4 * gib))]}))[0][0].replace("\u202f", " ")
        self.assertIn("(min_free_vram_mib), elle est tenue par pid 4242 (blender), 27,4 Go sur la carte 0 ; il reste déchargé", load)

    def test_no_answer_is_said_in_french(self):
        """The words of Chromium, Firefox and WebKit, as each threw them with nobody on the port, then with the link cut in mid-answer."""
        words = ["Failed to fetch", "NetworkError when attempting to fetch resource.", "Load failed", "network error", "Error in input stream"]
        silent, cut = ["Le serveur ne répond pas.", False], ["La liaison avec le serveur a été coupée.", False]
        self.assertEqual(self.said("fr", *words, status=0), [silent] * 3 + [cut] * 2)
        self.assertEqual(self.said("en", *words, status=0), [[w, False] for w in words])


if __name__ == "__main__":
    unittest.main()
