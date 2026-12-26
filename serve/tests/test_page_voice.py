"""(Lapilli) The page's voice mode, in node over a stub DOM (serve/tests/page_in_node.py)."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play


@unittest.skipUnless(NODE, "node runs the page")
class Leaving(unittest.TestCase):
    def test_a_page_left_during_a_conversation_has_its_keyboard_back(self):
        """A browser that keeps the page for its Back button shows it again as it was left (its microphone and its link are closed): the
        voice's panel stood there, its buttons did nothing, and the text field was hidden until a reload."""
        got = play("""
            Object.assign(ctx, {isSecureContext: true, AudioContext: function () { return stub(); }, AudioWorkletNode: function () { return stub(); }});
            ctx.navigator.mediaDevices = {getUserMedia: () => new Promise(() => {})};        // the browser asks for the microphone
            ctx.VoixMoi.active = () => false;
            const seen = () => ({panel: !elements.voix.hidden, field: !elements["saisie-form"].hidden, open: run("Voix.active()")});
            run("Voix.ouvrir()");
            await wait();
            const during = seen();
            for (const f of listeners.pagehide) f({persisted: true});
            return {during, back: seen()};
        """, scripts=("lapilli-voix.js",))
        self.assertEqual(got["during"], {"panel": True, "field": False, "open": True}, got["broken"])
        self.assertEqual(got["back"], {"panel": False, "field": True, "open": False})

    def test_a_page_left_while_a_voice_is_recorded_offers_to_start_again(self):
        """The same, in About > Voice, "Record your voice": "I am done" stood there, and did nothing."""
        got = play("""
            Object.assign(ctx, {isSecureContext: true, AudioContext: function () { return stub(); }, AudioWorkletNode: function () { return stub(); }});
            ctx.navigator.mediaDevices = {getUserMedia: () => new Promise(() => {})};
            const seen = () => ({start: !elements["vx-moi-go"].hidden, done: !elements["vx-moi-fin"].hidden, on: run("VoixMoi.active()")});
            run("VoixMoi.ouvrir(null, 'Me')");
            elements["vx-moi-go"].onclick();
            await wait();
            const during = seen();
            for (const f of listeners.pagehide) f({persisted: true});
            return {during, back: seen(), note: elements["vx-moi-note"].textContent};
        """, scripts=("lapilli-voix.js", "lapilli-voix-moi.js"))
        self.assertEqual(got["during"], {"start": False, "done": True, "on": True}, got["broken"])
        self.assertEqual((got["back"], got["note"]), ({"start": True, "done": False, "on": False},
                                                      "The recording stopped when you left this page: start again."))


if __name__ == "__main__":
    unittest.main()
