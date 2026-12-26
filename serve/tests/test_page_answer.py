"""(Lapilli, v0.18) The blocks of an answer that are written stay the same elements while the rest of it comes."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

ANSWER = r"""
  class Block {                                                             // one block of the answer, as a browser would hold it
    constructor(html) { this.html = html; }
    isEqualNode(other) { return !!other && other.html === this.html; }
    remove() { if (this.box) this.box.childNodes = this.box.childNodes.filter((x) => x !== this); }
    replaceWith(other) { other.box = this.box; this.box.childNodes = this.box.childNodes.map((x) => (x === this ? other : x)); }
  }
  class Box {
    constructor() { Object.assign(this, {childNodes: [], dataset: {}, classList: {add() {}, remove() {}}}); }
    cloneNode() { return new Box(); }
    append(...blocks) { for (const x of blocks) { x.remove(); x.box = this; this.childNodes = [...this.childNodes, x]; } }
    set innerHTML(html) { this.childNodes = []; this.append(...html.split(/(?<=\n)(?=<)/).filter(Boolean).map((x) => new Block(x))); }
    querySelectorAll() { return []; }
  }
  const parts = {".reponse": new Box()}, seen = [], bubble = {dataset: {}, classList: {toggle() {}}, querySelectorAll: () => [],
    querySelector: (what) => (parts[what] ??= ctx.document.createElement("p"))};
  ctx.elementMessage = () => bubble;
  run("sante = {model: 'm', max_context: 8192}; santeLue = true;");
  const piece = (delta, finish_reason = null) => new TextEncoder().encode(`data: ${JSON.stringify({choices: [{delta, finish_reason}]})}\n\n`);
  const pieces = ["Here:\n\n```js\nlet a = 1;\n```\n\n", "One", " more.\n\n", "The", " end."].map((content) => piece({content})).concat(piece({}, "stop"));
  await send("Write it");
  chats()[0].ok({ok: true, status: 200, body: {getReader: () => ({read: async () => {
    await wait(100); seen.push(parts[".reponse"].childNodes);
    return pieces.length ? {value: pieces.shift(), done: false} : {done: true};
  }})}});
  await wait(1200);
  const last = parts[".reponse"].childNodes, whole = run("enHtml")(run("convs[0].messages[1].texte"));
  return {blocks: last.length, code: last[1].html.includes("data-copier-code"), the_same_since_it_came: seen.slice(1).every((x) => x[1] === last[1]),
          the_answer_is_whole: last.map((x) => x.html).join("") === whole};
"""


@unittest.skipUnless(NODE, "node runs the page")
class TheAnswer(unittest.TestCase):
    def test_a_written_block_stays_while_the_rest_comes(self):
        """The whole answer was drawn again with every few words: its copy buttons and links heard no click, and a selection was lost at once."""
        got = play(ANSWER, scripts=("marked.umd.js", "highlight.min.js"))
        self.assertEqual(got, {"blocks": 4, "code": True, "the_same_since_it_came": True, "the_answer_is_whole": True, "broken": []})


if __name__ == "__main__":
    unittest.main()
