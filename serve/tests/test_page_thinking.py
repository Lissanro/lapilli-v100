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

BUTTON = r"""
  let button = null, made = 0, words = "";
  const changes = [], line = {dataset: {}, childNodes: [], querySelector: () => button};     // the line under the answer, as a browser would
  Object.defineProperty(line, "innerHTML", {set(html) {
    button = /data-repondre-maintenant/.test(html) ? {insertAdjacentHTML(where, more) { words = more; }} : null;
    if (button) made++;
    words = html;
  }});
  const parts = {".activite": line}, bubble = {dataset: {}, classList: {toggle() {}}, querySelectorAll: () => [],
    querySelector: (what) => (parts[what] ??= ctx.document.createElement("p"))};
  ctx.elementMessage = () => bubble;
  run("sante = {model: 'm', max_context: 8192}; santeLue = true;");
  const piece = (delta, finish_reason = null) => new TextEncoder().encode(`data: ${JSON.stringify({choices: [{delta, finish_reason}]})}\n\n`);
  const pieces = [...Array(6)].map(() => piece({reasoning_content: "Hm. "})).concat(piece({content: "4"}), piece({}, "stop")), seen = [];
  await send("2 + 2?");
  chats()[0].ok({ok: true, status: 200, body: {getReader: () => ({read: async () => {
    await wait(100); seen.push(!!button);
    if (!changes.includes(words)) changes.push(words);
    return pieces.length ? {value: pieces.shift(), done: false} : {done: true};
  }})}});
  await wait(1500);
  return {made, words_changed: changes.length > 4, while_it_thinks: seen.slice(1, 7), at_the_answer: seen[7]};
"""

PRESS = r"""
  const pressed = (name) => {                                               // the pointers a press on this button of the conversation holds
    const held = [], button = {setPointerCapture(id) { held.push(id); }};
    ctx.heard.pointerdown({pointerId: 7, target: {closest: (what) => (what.includes(`[${name}]`) ? button : null)}});
    return held;
  };
  return {answer_now: pressed("data-repondre-maintenant"), copy_the_code: pressed("data-copier-code"), regenerate: pressed("data-regenerer")};
"""


@unittest.skipUnless(NODE, "node runs the page")
class TheThinking(unittest.TestCase):
    def test_the_button_that_ends_it_stays_while_its_count_grows(self):
        """Drawn again with every token, it was another button at the release of a click than at its press: the click went nowhere."""
        self.assertEqual(play(BUTTON), {"made": 1, "words_changed": True, "while_it_thinks": [True] * 6, "at_the_answer": False, "broken": []})

    def test_a_click_on_that_button_counts_wherever_it_has_gone(self):
        """A line more of thinking takes it 23 px down between the press and the release: the mouse let go beside it, and nothing happened."""
        got = play(PRESS, before="c.heard = {}; document.getElementById('fil').addEventListener = (k, f) => { c.heard[k] = f; };")
        self.assertEqual(got, {"answer_now": [7], "copy_the_code": [7], "regenerate": [], "broken": []})      # a press on the others can still be let go

    def test_it_closes_when_the_answer_starts(self):
        """An answer that came and ended between two paintings of the page (one word: 40 ms) left it open."""
        for pause in (120, 0):
            with self.subTest(ms_between_the_answer_and_its_end=pause):
                self.assertEqual(play(ANSWER.replace("PAUSE", json.dumps(pause))), {"while_it_thinks": True, "then": False, "text": "4", "broken": []})


if __name__ == "__main__":
    unittest.main()
