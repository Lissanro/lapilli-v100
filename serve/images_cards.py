"""(Lapilli) What leaves the cards before a chat model loads (give_cards), or when another program takes them (leave_cards): the image
server (serve/images.py), the voice's ear and its voices on a card (serve/voice.py). give_cards is set on each replica of each model as it
starts (serve/server.py); leave_cards is the router's (Router.pause, Router.sleep_control)."""
from __future__ import annotations

import subprocess
import sys


def give_cards(router, s) -> None:
    """What leaves the cards before this model loads: the image server, the voice's ear if it sits on one of them."""
    images, voice = router.images, router.voice

    def release() -> None:
        if images is not None:
            images.release_gpu()
        if voice is not None:
            voice.leave(getattr(s, "gpu_indices", None))
    if images is not None or voice is not None:
        s.release_gpu = release


def leave_cards(router) -> str:
    """(v0.18) Another program takes the cards until POST /wake: once the chat models have left them, the image server and what the voice
    runs on a card do too. No image is being made: one under way holds its turn, and the router answered "busy". "unloaded" when one of them
    left, "busy" when one would not end (asked again, it is tried again), else "not loaded"."""
    images, voice = getattr(router, "images", None), getattr(router, "voice", None)
    leaving = []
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
