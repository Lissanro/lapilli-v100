"""(Lapilli, v0.18) What the Monitor says is what the server says: a card by its own number, a response set aside as one that waits."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

TITLES = r"""
  const written = [...String(elements.tuiles.innerHTML).matchAll(/id="tt-(\w+)">([^<]*)</g)].map((m) => [m[1], m[2]]);
  const title = (id) => { const e = elements[`tt-${id}`], t = e && e.textContent; return typeof t === "string" ? t : Object.fromEntries(written)[id]; };
"""


def card(index: int, used: int) -> dict:
    return {"index": index, "util": 7, "mem_used": used << 30, "mem_total": 32 << 30, "temp": 40, "power": 60}


@unittest.skipUnless(NODE, "node is not installed")
class TheMonitorSaysWhatIsThere(unittest.TestCase):
    def draw(self, metrics: dict, result: str, before: str = "") -> dict:
        shown = json.dumps(f"Moniteur.dessiner({json.dumps(metrics)})")
        got = play(f"{before}\nrun({shown}); await wait(); run({shown});\n{TITLES}\nreturn {result};", scripts=("lapilli-monitor.js",))
        self.assertEqual(got.pop("broken"), [])
        return got

    def test_the_overview_names_each_card_by_its_number(self):
        """A model on card 1 alone (--gpu 1): the header and Hardware say 1, the Overview said 0."""
        for cards, names in (([1], ["GPU 1"]), ([0], ["GPU 0"]), ([0, 1], ["GPU 0", "GPU 1"]), ([1, 0], ["GPU 1", "GPU 0"])):
            with self.subTest(cards=cards):
                got = self.draw({"live": {"state": "idle"}, "hardware": {"gpus": [card(i, 10 + i) for i in cards]}},
                                "{titles: [title('carte0'), title('carte1')]}")
                self.assertEqual(got["titles"][:len(cards)], names)

    def test_a_response_set_aside_waits(self):
        """Several long responses at once: the engine sets one aside until the cards have room (state "preempted" in /slots). Its slot
        said "Idle" over that response's own figures."""
        row = {"id": 1, "is_processing": True, "n_ctx": 8192, "ctx_used": 4100, "generated": 100, "prompt_tokens": 4000,
               "path": "/v1/chat/completions", "api": "openai", "tok_s": 0.0}
        for state, live, badge, figure in (("preempted", "generating", "Waiting for room", "Waiting"), ("decoding", "generating", "Writing", "0.0"),
                                           ("preempted", "idle", "Idle", "Idle")):
            with self.subTest(state=state, live=live):
                active = int(live != "idle")
                got = self.draw({"live": {"state": live, "slots": {"total": 2, "active": active}}},
                                "{badge: elements['cr-etat-1'].textContent, figure: elements['cr-v-1'].textContent}",
                                f"""run('Moniteur.montrerSousVue("creneaux")'); run('Moniteur.dessiner({{live: {{}}}})'); await wait();
                                requests(/slots/)[0].ok(json({json.dumps([{"id": 0}, {**row, "state": state}])})); await wait();""")
                self.assertEqual(got, {"badge": badge, "figure": figure})


if __name__ == "__main__":
    unittest.main()
