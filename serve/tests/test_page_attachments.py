"""(Lapilli, v0.18) The files a message carries, in node over a stub DOM (serve/tests/page_in_node.py)."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

# files that take their own time to be read, the way a browser reads them: a photo is decoded, a text comes in one piece
CHOSEN = r"""
  ctx.FileReader = function () {
    this.readAsText = (f) => setTimeout(() => { this.result = f.text; if (f.text === null) this.onerror?.(); else this.onload?.(); this.onloadend?.(); }, f.ms);
  };
  run("sante = {model: 'm', max_context: 8192, images: true}; santeLue = true; "
    + "lireImage = (f) => new Promise((ok, no) => setTimeout(() => f.text === null ? no(new Error('unreadable')) : "
    + "ok({nom: f.name, image: 'data:', l: 1, h: 1}), f.ms));");
  const file = (name, ms, text = "x") => ({name, ms, text, size: 9, type: /png$/.test(name) ? "image/png" : "text/plain"});
  const choose = async (...files) => {
    ctx.chosen = files; run("pieces = []; ajouterFichiers(chosen)");
    files.length = 0;                                                       // the page empties its field at once, and Firefox the list with it
    await wait(160);
    return run("pieces.map((p) => p.nom)");
  };
"""


@unittest.skipUnless(NODE, "node runs the page")
class Attached(unittest.TestCase):
    def test_files_stay_in_the_order_they_were_chosen(self):
        """Each one was attached when its own reading ended: of six photos the page showed, and sent, 1, 5, 6, 2, 3, 4."""
        got = play(CHOSEN + """return {photos: await choose(file("1.png", 60), file("2.png", 5), file("3.png", 20)),
          mixed: await choose(file("big.txt", 40), file("small.png", 1), file("small.txt", 1))};""")
        self.assertEqual(got, {"photos": ["1.png", "2.png", "3.png"], "mixed": ["big.txt", "small.png", "small.txt"], "broken": []})

    def test_one_that_cannot_be_read_leaves_the_others(self):
        got = play(CHOSEN + """return {left: await choose(file("1.png", 5), file("bad.png", 5, null), file("bad.txt", 5, null), file("2.txt", 5))};""")
        self.assertEqual(got, {"left": ["1.png", "2.txt"], "broken": []})


if __name__ == "__main__":
    unittest.main()
