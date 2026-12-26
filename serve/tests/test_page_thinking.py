"""(Lapilli, v0.18) The thinking shows while it is written and closes when the answer starts, however short that answer is."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

ANSWER = r"""
  const box = {open: false, dataset: {}}, parts = {"details.reflexion": box};
  const bubble = {dataset: {}, classList: {toggle() {}}, querySelectorAll: () => [],
    querySelector: (what) => (parts[what] ??= ctx.document.createElement("p"))};
  ctx.elementMessage = () => bubble;                                        // one element, that keeps its state, for the message on its way
  run("reglages.montrer = true; sante = {model: 'm', max_context: 8192}; santeLue = true;");
  const line = (delta, finish_reason = null) => new TextEncoder().encode(`data: ${JSON.stringify({choices: [{delta, finish_reason}]})}\n\n`);
  const pieces = [[0, line({reasoning_content: "Two and two."})], [150, line({content: "4"})], [PAUSE, line({}, "stop")]], seen = [];
  await send("2 + 2?");
  chats()[0].ok({ok: true, status: 200, body: {getReader: () => ({read: async () => {
    if (!pieces.length) return {done: true};
    const [ms, value] = pieces.shift();
    await wait(ms); seen.push(box.open);
    return {value, done: false};
  }})}});
  await wait(500);
  return {while_it_thinks: seen[1], then: box.open, text: run("convs[0].messages[1].texte")};
"""


@unittest.skipUnless(NODE, "node runs the page")
class TheThinking(unittest.TestCase):
    def test_it_closes_when_the_answer_starts(self):
        """An answer that came and ended between two paintings of the page (one word: 40 ms) left it open."""
        for pause in (120, 0):
            with self.subTest(ms_between_the_answer_and_its_end=pause):
                self.assertEqual(play(ANSWER.replace("PAUSE", json.dumps(pause))), {"while_it_thinks": True, "then": False, "text": "4", "broken": []})


if __name__ == "__main__":
    unittest.main()
