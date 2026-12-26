"""(Lapilli, v0.18) What a model has written stays the same elements in the page while the rest of it comes."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

BLOCKS = r"""
  class Block {                                                             // one block of what is written, as a browser would hold it
    constructor(html) { this.html = html; }
    isEqualNode(other) { return !!other && other.html === this.html; }
    remove() { if (this.box) this.box.childNodes = this.box.childNodes.filter((x) => x !== this); }
    replaceWith(other) { other.box = this.box; this.box.childNodes = this.box.childNodes.map((x) => (x === this ? other : x)); }
  }
  class Box {
    constructor() { Object.assign(this, {childNodes: [], dataset: {}, classList: {add() {}, remove() {}}, scrollHeight: 0, scrollTop: 0, clientHeight: 0}); }
    cloneNode() { return new Box(); }
    append(...blocks) { for (const x of blocks) { x.remove(); x.box = this; this.childNodes = [...this.childNodes, x]; } }
    set innerHTML(html) { this.childNodes = []; this.append(...html.split(/(?<=\n)(?=<)/).filter(Boolean).map((x) => new Block(x))); }
    get html() { return this.childNodes.map((x) => x.html).join(""); }
    get textContent() { return this.html.replace(/<[^>]*>/g, ""); }
    querySelectorAll() { return []; }
  }
  const box = new Box(), seen = [], fold = {dataset: {}, open: true, querySelector: (what) => (what === ".outil__corps" ? box : new Box())},
    parts = {".reponse": new Box(), "details.reflexion": fold, ".outils": {children: [], appendChild() { this.children.push(fold); }}, [WHERE]: box};
  ctx.elementMessage = () => ({dataset: {}, classList: {toggle() {}}, querySelectorAll: () => [],
    querySelector: (what) => (parts[what] ??= ctx.document.createElement("p"))});
  run("sante = {model: 'm', max_context: 8192}; santeLue = true;");
  const piece = (delta, finish_reason = null) => new TextEncoder().encode(`data: ${JSON.stringify({choices: [{delta, finish_reason}]})}\n\n`);
  const pieces = PIECES.map((x) => piece(x)).concat(piece({}, "stop"));
  await send("Write it");
  chats()[0].ok({ok: true, status: 200, body: {getReader: () => ({read: async () => {
    await wait(100); seen.push(box.childNodes);
    return pieces.length ? {value: pieces.shift(), done: false} : {done: true};
  }})}});
  await wait(1200);
  const m = run("convs[0].messages[1]"), last = box.childNodes, first = last.findIndex((x) => x.html.includes("first"));
  return {found: first >= 0, the_same_since_it_came: seen.slice(2).every((x) => x[first] === last[first]), whole: WHOLE};
"""
STAYS = {"found": True, "the_same_since_it_came": True, "whole": True, "broken": []}


def written(where: str, pieces: str, whole: str) -> dict:
    """A model writes `pieces`: is the block that holds the word "first" the same element until the end, and all of it there?"""
    script = BLOCKS.replace("WHERE", f'"{where}"').replace("PIECES", pieces).replace("WHOLE", whole)
    return play(script, scripts=("marked.umd.js", "highlight.min.js"))


@unittest.skipUnless(NODE, "node runs the page")
class WhatIsWritten(unittest.TestCase):
    """All of it was drawn again with every few words: its copy buttons and links heard no click, and a selection was lost at once."""

    def test_a_block_of_the_answer_stays(self):
        pieces = r'["Here:\n\n```js\nlet first = 1;\n```\n\n", "One", " more.\n\n", "The", " end."].map((content) => ({content}))'
        self.assertEqual(written(".reponse", pieces, 'box.html === run("enHtml")(m.texte)'), STAYS)

    def test_a_line_of_the_thinking_stays(self):
        pieces = r'["The first line.\n", "One", " more.\n", "The", " end."].map((reasoning_content) => ({reasoning_content}))'
        self.assertEqual(written(".reflexion__corps", pieces, "box.textContent === m.reflexion"), STAYS)

    def test_an_argument_of_a_tool_call_stays(self):
        pieces = r"""['{"note": "the first\\nof two", "text": "One', ' more,\\n', 'and', ' the end\\n."}'].map((x, i) => (
          {tool_calls: [{index: 0, function: {...(i ? {} : {name: "write"}), arguments: x}}]}))"""
        self.assertEqual(written("", pieces, 'box.html === run("corpsOutil")(m.outils[0], false)'), STAYS)


if __name__ == "__main__":
    unittest.main()
