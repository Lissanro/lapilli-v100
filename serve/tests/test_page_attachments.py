"""(Lapilli, v0.18) The files a message carries, in node over a stub DOM (serve/tests/page_in_node.py)."""
from __future__ import annotations

import json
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

# attached and sent in the same gesture; then how many requests have gone, and what the first one's message carries
SENT_AT_ONCE = r"""
  const paste = (...files) => { ctx.chosen = files; run("ajouterFichiers(chosen)"); };
  const sent = async (ms = 160) => { await wait(ms); return [chats().length, ...(chats().length ? run(`(() => { const m = convCourante().messages[0];
    return [m.texte, ...m.images.map((i) => i.nom), ...m.fichiers.map((f) => f.nom)]; })()`) : [])]; };
  elements.saisie.value = "What is it?";
"""

# a photo is drawn again before it is sent: in a browser that gives back what a page draws, and in one that hides it from the page
DRAWN = r"""
  const colors = (n) => Uint8ClampedArray.from({length: n}, (_, i) => i % 4 === 3 ? 255 : HIDDEN ? 37 * i % 256 : 64), create = document.createElement;
  document.createElement = (tag) => tag !== "canvas" ? create(tag) : {toDataURL: () => "the drawing",
    getContext: () => ({fillRect() {}, drawImage() {}, getImageData: (x, y, w, h) => ({data: colors(4 * w * h)})})};
  ctx.Image = class { set src(v) { this.naturalWidth = 3000; this.naturalHeight = 1500; setTimeout(() => this.onload()); } };
  ctx.FileReader = class { readAsDataURL(f) { setTimeout(() => { this.result = "the file"; this.onload(); }); } };
  ctx.URL = {createObjectURL: () => "blob:", revokeObjectURL() {}};
  ctx.photo = {name: "a.png", type: "image/png", size: 9};
  run("sante = {model: 'm', max_context: 8192, images: true}; pieces = []; ajouterFichiers([photo])");
  await wait();
  return {sent: run("pieces.map((p) => [p.image, p.l, p.h])")};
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

    def test_a_message_waits_for_those_being_read(self):
        """An image pasted, then Enter at once: the message went without it, and without a word."""
        got = play(CHOSEN + SENT_AT_ONCE + """
          paste(file("1.png", 60), file("2.png", 5), file("notes.txt", 20)); run("envoyer()"); run("envoyer()");
          return {meanwhile: [chats().length, elements.saisie.value], sent: await sent(), field: elements.saisie.value};""")
        self.assertEqual(got, {"meanwhile": [0, "What is it?"], "sent": [1, "What is it?", "1.png", "2.png", "notes.txt"], "field": "", "broken": []})

    def test_it_does_not_go_without_one_that_cannot_be_read(self):
        for bad in ('file("bad.png", 5, null)', 'file("bad.txt", 5, null)', 'file("zip.txt", 5, "PK\\0")', 'file("last.png", 60, null)'):
            with self.subTest(bad):
                got = play(CHOSEN + SENT_AT_ONCE + f"""paste({bad}, file("1.png", 30)); run("envoyer()");
                  const then = await sent(), left = [elements.saisie.value, run("pieces.map((p) => p.nom)")]; run("envoyer()");
                  return {{then, left, again: await sent()}};""")
                self.assertEqual(got, {"then": [0], "left": ["What is it?", ["1.png"]], "again": [1, "What is it?", "1.png"], "broken": []})

    def test_nor_in_another_conversation_than_its_own(self):
        for here, leave in (("a", "choisirConv('b')"), ("a", "nouvelleConv()"), (None, "choisirConv('b')"), (None, "nouvelleConv()")):
            with self.subTest(here=here, leave=leave):
                got = play(CHOSEN + SENT_AT_ONCE + f"""run("convs = ['a', 'b'].map((id) => ({{id, titre: id, cree: 1, modifie: 1, messages: []}}))");
                  run(`courante = {json.dumps(here)}`); paste(file("1.png", 30)); run("envoyer()"); run(`{leave}`); return {{then: await sent()}};""")
                self.assertEqual(got, {"then": [0], "broken": []})

    def test_what_is_said_aloud_does_not_wait(self):
        got = play(CHOSEN + SENT_AT_ONCE + """paste(file("1.png", 60)); run("envoyer({texte: 'Hello'})"); await wait(12); return {sent: await sent(0)};""")
        self.assertEqual(got, {"sent": [1, "Hello"], "broken": []})

    def test_a_photo_the_page_cannot_draw_is_an_error_not_an_endless_wait(self):
        got = play(DRAWN.replace("HIDDEN", "false").replace("getContext: () => ({fillRect", "getContext: () => OFF ? null : ({fillRect")
                   .replace("return {sent:", 'elements.saisie.value = "And this one?"; OFF = true; run("ajouterFichiers([photo]); envoyer()"); await wait();\n'
                            '  run("envoyer()"); return {asked: chats().length, sent:').replace("const colors", "let OFF = false; const colors"))
        self.assertEqual(got, {"asked": 1, "sent": [], "broken": []})

    def test_a_photo_the_browser_hides_goes_as_its_file(self):
        """Firefox's resistFingerprinting gives a page noise for what it drew, and no error: the model was sent that noise."""
        for hidden, sent in ((False, ["the drawing", 1600, 800]), (True, ["the file", 3000, 1500])):
            with self.subTest(hidden=hidden):
                self.assertEqual(play(DRAWN.replace("HIDDEN", json.dumps(hidden))), {"sent": [sent], "broken": []})


if __name__ == "__main__":
    unittest.main()
