"""(Lapilli) Who has the cards. What leaves them before a chat model loads (give_cards), or when another program takes them (leave_cards):
the image server (serve/images.py), the voice's ear and its voices on a card (serve/voice.py). And the chat models that leave the cards
for a job of the image server, through the router (on_lent_cards). give_cards is set on each replica of each model as it starts
(serve/server.py); leave_cards is the router's (Router.pause, Router.sleep_control)."""
from __future__ import annotations

import subprocess
import sys
import time

from serve.engine.errors import GpuBusy


def lent_at_once(router) -> bool:
    """(v0.18) Whether a job borrows its cards from the router at once, instead of taking the shown model's turn: several models may be
    loaded together; none is, and that turn would load the first one only to end it; or the model runs on several engines (a pool), of
    which its turn holds one. ServerStarting before the start has checked a model (Router.front): the checks read the cards' free memory,
    and the load that follows them takes no turn of the router."""
    router.shown()
    if getattr(router, "max_loaded", 1) > 1:
        return True
    loaded = router.loaded_models()
    return not loaded or len(router.replicas_for(loaded[-1])) > 1


def on_lent_cards(images, job) -> None:
    """(v0.18) An image job that borrows its cards from the router (serve/router_loans.py, Images._run). With several chat models loaded at
    once, the image server's card, and only that one: the models there finish what they write and leave it, the others go on serving and
    loading. With one at a time, every card: its engine ends the answers of all its slots, then leaves. A request for a model of these
    cards waits for the job."""
    router, card = images.router, images.cfg.card
    job.state = "waiting"                                # for its cards: a chat request or a load may hold them
    loan = router.lend({card} if router.max_loaded > 1 else None)
    try:
        while not loan.held:
            idle = router.wait_idle(loan, 0.5)
            if job.cancel:
                return images._finish(job, "cancelled", "cancelled while waiting for the cards")
            if idle:
                job.started = job.started or time.time()
                if router.loaded_on(loan):
                    job.state = "switching"              # their engines leave it
                if not router.take(loan):
                    time.sleep(0.1)
        if loan.ended:
            print(f"[server] {', '.join(s.model for s in loan.ended)} unloaded: card {card} makes images", flush=True)
        if not images._alive():
            job.state = "starting"
            images._start()
        images._generate(job)
    finally:
        router.give_back(loan)


def give_cards(router, s) -> None:
    """What leaves the cards before this model loads: the image server, the voice's ear if it sits on one of them. (v0.18) With several
    models loaded at once, the image server only when it is on a card of this one, and never while it makes an image there: a load that did
    not take a turn of the router is refused. Before it wakes, parked in RAM by the model cache, the same: the driver puts its memory back
    where it was, so the image server leaves that card, and the voice only if room lacks there (Service._wake_vram_check)."""
    images, voice = router.images, router.voice

    def making() -> GpuBusy:
        return GpuBusy(f"card {images.cfg.card} is working for the Images tab: try again when it is done")

    def release() -> None:
        if images is not None:
            while router.lent(s):
                if not s.booting:
                    raise making()
                time.sleep(0.1)                         # the load of the start waits: refused, it would end the server (boot_error)
            if router.max_loaded == 1 or images.cfg.card in router.cards(s):
                images.release_gpu()
        if voice is not None:
            voice.leave(getattr(s, "gpu_indices", None))

    def wakes(short: list | None = None) -> None:
        if images is not None and not short and images.cfg.card in router.cards(s):
            if images.making():
                raise making()
            images.release_gpu()
        if voice is not None and short:
            voice.leave(short)
    if images is not None or voice is not None:
        s.release_gpu, s.before_wake = release, wakes


def leave_cards(router) -> str:
    """(v0.18) Another program takes the cards until POST /wake: once the chat models have left them, the image server and what the voice
    runs on a card do too. No image is being made: one under way holds its turn, and the router answered "busy". "unloaded" when one of them
    left, "busy" when one would not end (asked again, it is tried again), else "not loaded"."""
    images, voice, woken = (getattr(router, k, None) for k in ("images", "voice", "end_woken"))
    leaving = [woken] if woken is not None else []       # and a parked model that an adapter woke
    if images is not None:
        leaving.append(images.release_gpu)
    if voice is not None:
        leaving.append(lambda: voice.leave("all", "the program that asked for it"))
    results = []
    for leave in leaving:
        try:
            results.append("unloaded" if leave() else "not loaded")
        except (OSError, subprocess.SubprocessError) as e:
            print(f"[server] warning: a card is still held: {e}", file=sys.stderr, flush=True)
            results.append("busy")
    return next((r for r in ("busy", "unloaded") if r in results), "not loaded")


def cards_given(router) -> str:
    """(v0.18) How another program has the cards, or is taking them: "pause" (POST /pause), "sleep" (POST /sleep for every model), "" when
    it has not. Until POST /wake the voice starts nothing on a card (serve/voice.py) and the page says Paused (serve/page_extras.py)."""
    if getattr(router, "paused", False):
        return "pause"
    return "sleep" if getattr(router, "slept", None) or getattr(router, "_sleep_control", False) else ""
