"""(Lapilli, v0.18) The page in a browser that blocks its storage (cookies refused, some private windows), or has no room left."""
from __future__ import annotations

import json
import subprocess
import unittest

from serve.tests.page_in_node import NODE, WEB, play

BEGIN = r"""
  const said = [], annonce = ctx.annonce, shut = () => { throw Object.assign(new Error("The operation is insecure."), {name: "SecurityError"}); };
  const full = (room) => (k, v) => { if (v.length > room) throw Object.assign(new Error("full"), {name: "QuotaExceededError"}); stock[k] = v; };
  const ask = async (text) => { const n = chats().length; await send(text); chats()[n].ok(answer("Yes.")); await wait(); };
  const list = () => run("convs.map((c) => c.titre)");
  ctx.annonce = (...x) => { said.push(x[1]); return annonce(...x); };
  run(`sante = {model: "m", max_context: 8192, images: true}; santeLue = true;`);
  const photos = (n, size) => run(`pieces = [...Array(${n})].map((_, i) => ({nom: i + ".jpg", image: "data:image/jpeg;base64," + "A".repeat(${size}), l: 1, h: 1}))`);
  const kinds = (c) => c.body.messages.filter((m) => m.role === "user").map((m) => (Array.isArray(m.content) ? m.content.map((p) => p.type) : "text"));
"""
BLOCKED = BEGIN + r"""
  Object.assign(ctx.localStorage, {getItem: shut, setItem: shut});
  run("memoire.lire('cle', '')");                                           // the page's first reading says it
  elements["cle-api"].value = "secret"; elements["cle-api"].onchange();
  said.length = 0;
  for (const t of ["one", "two", "three"]) { run("nouvelleConv()"); await ask(t); }
  photos(1, 900);
  await ask("what is it?");
  run("Partage.dessiner()");
  return {list: list(), sent: kinds(chats().at(-1)), key: run("entetes().Authorization"), said, note: elements["convs-note"].textContent};
"""
FULL = BEGIN + r"""
  ctx.localStorage.setItem = full(ROOM);
  photos(3, 1500);
  await ask("look");
  await ask("and now?");
  const kept = JSON.parse(stock["lapilli.conversations"] || "[]").flatMap((c) => c.messages[0].images.map((i) => !!i.image));
  return {sent: kinds(chats().at(-1)), shown: run("convs[0].messages[0].images.map((i) => !!i.image)"), kept, said};
"""
# the language button, then the page it opens: lapilli-langue.js alone, in a page that is nothing but its two buttons
LANGUAGE = r"""
const vm = require("vm"), src = require("fs").readFileSync(process.argv[1] + "/lapilli-langue.js", "utf8");
const page = (hash) => {
  const buttons = ["en", "fr"].map((v) => ({dataset: {v}, setAttribute() {}, addEventListener(_, f) { this.click = f; }}));
  const c = {location: {hash, pathname: "/", search: "", reload() { c.again = c.location.hash; }}, history: {replaceState() {}},
    document: {documentElement: {dataset: {theme: "dark"}}, querySelectorAll: () => [], getElementById: () => ({querySelectorAll: () => buttons})}};
  Object.defineProperty(c, "localStorage", {get() { throw new Error("blocked"); }});
  vm.runInContext(src, vm.createContext(c));
  return {c, buttons, language: vm.runInContext("LANGUE", c), theme: c.document.documentElement.dataset.theme};
};
const first = page(""), out = [first.language];
first.buttons[1].click();
const then = page(first.c.again || "");
process.stdout.write(JSON.stringify([...out, first.c.again, then.language, then.theme]));
"""


@unittest.skipUnless(NODE, "node runs the page")
class Blocked(unittest.TestCase):
    def test_nothing_is_lost_while_the_page_is_open(self):
        """Each writing failed as on a full storage: the page removed every image, then every conversation but one, to make room."""
        got = play(BLOCKED)
        self.assertEqual(got, {"list": ["three", "two", "one"], "sent": ["text", ["text", "image_url"]], "key": "Bearer secret",
                               "said": ["Conversations not kept"], "note": "Only until this page closes: this browser blocks storage.",
                               "broken": []})

    def test_the_language_button_works(self):
        r = subprocess.run([NODE, "-e", LANGUAGE, str(WEB)], capture_output=True, text=True, timeout=30)
        self.assertEqual((r.stderr, json.loads(r.stdout or "null")), ("", ["en", "#sure/fr/dark", "fr", "dark"]))


@unittest.skipUnless(NODE, "node runs the page")
class Full(unittest.TestCase):
    def test_the_model_gets_every_image_just_sent(self):
        """The ones the browser had no room for were removed from the message itself, before it was sent: of six photos the model saw four."""
        for room, kept, said in ((4000, [False, True, True], ["Images removed from the browser"]),
                                 (300, [], ["Browser storage full", "Images removed from the browser"])):
            with self.subTest(room=room):
                got = play(FULL.replace("ROOM", str(room)))
                self.assertEqual(got, {"sent": [["text"] + ["image_url"] * 3, "text"], "shown": [True] * 3, "kept": kept, "said": said, "broken": []})


if __name__ == "__main__":
    unittest.main()
