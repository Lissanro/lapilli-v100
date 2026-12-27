"""(Lapilli, v0.18) A finished image on its way to the page is not forgotten: a page opened again before it is there, or after a
transfer that failed, asks the server for it again. The page forgot its job as soon as the job was finished, then read its files: a
video that takes a minute to come through a slow link was lost by a reload, while the server still had it."""
from __future__ import annotations

import base64
import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import page_conversations as C
from serve import page_gallery as G
from serve.tests.page_in_node import NODE, play
from serve.tests.test_page_header import FRENCH

GESTURES = r"""
  const params = {model: "turbo", prompt: "a cat", width: 64, height: 64, count: 1, seed: 7};
  const polls = () => requests(/jobs\/job1\?images=0/), files = () => requests(/jobs\/job1$/);
  await wait(60);
  const followed = polls().length;
  if (followed) polls()[0].ok(json({id: "job1", kind: "image", state: "completed", params, progress: {}, created: 1, finished: 3, now: 4}));
  await wait();
  const body = (o) => new TextEncoder().encode(JSON.stringify(o)).buffer;
  if (THEN === "it comes") {
    Object.assign(files()[0], {status: 200, response: body({id: "job1", state: "completed", images: [btoa("a picture")]})}).onload();
  }
  if (THEN === "the link fails") for (let k = 0; k < 4; k++) { files()[k].onerror(); await wait(); }
  if (THEN === "the server refuses") Object.assign(files()[0], {status: 404, response: body({error: {message: "gone"}})}).onload();
  if (THEN === "another tab makes one") {
    stock["lapilli.images.travail"] = JSON.stringify({id: "job2"});
    Object.assign(files()[0], {status: 200, response: body({id: "job1", state: "completed", images: [btoa("a picture")]})}).onload();
  }
  await wait(80);
  return {followed, asked: files().length, kept: JSON.parse(stock["lapilli.images.travail"])};
"""


@unittest.skipUnless(NODE, "node is not installed")
class AFinishedImageOnItsWay(unittest.TestCase):
    def go(self, then: str) -> dict:
        got = play(GESTURES.replace("THEN", json.dumps(then)), {"images.travail": {"id": "job1"}}, ("lapilli-images.js",))
        self.assertEqual(got.pop("broken"), [])
        self.assertEqual(got.pop("followed"), 1)
        return got

    def test_a_page_opened_again_meanwhile_asks_for_it_again(self):
        self.assertEqual(self.go("the page is closed"), {"asked": 1, "kept": {"id": "job1"}})

    def test_so_does_one_opened_after_a_transfer_that_failed(self):
        self.assertEqual(self.go("the link fails"), {"asked": 4, "kept": {"id": "job1"}})

    def test_once_there_or_refused_it_is_not_asked_for_again(self):
        self.assertEqual(self.go("it comes"), {"asked": 1, "kept": None})
        self.assertEqual(self.go("the server refuses"), {"asked": 1, "kept": None})

    def test_a_job_begun_since_stays_known(self):
        self.assertEqual(self.go("another tab makes one"), {"asked": 1, "kept": {"id": "job2"}})


NOT_KEPT = r"""
  const params = {model: "turbo", prompt: "a cat", width: 64, height: 64, count: 1, seed: 7}, said = [], annonce = ctx.annonce;
  const other = (travail) => ({id: `${travail}-0`, travail, index: 0, nombre: 1, cree: 1, prompt: "a dog", fichiers: ["image"], empreinte: "e"});
  const body = (o) => new TextEncoder().encode(JSON.stringify(o)).buffer;
  let rev = 1;
  const serve = async (finished = true) => {                                 // the server's side: its gallery has another image, and those it KEPT
    for (let k = 0; k < 20; k++) {
      for (const d of asked.splice(0)) {
        if (/conversations\/list/.test(d.url)) d.ok(json({shared: true, period: "p1", rev: 1, deleted: [], conversations: []}));
        else if (/galerie\/list/.test(d.url)) d.ok(json({shared: true, rev, items: ["job0", ...(finished ? KEPT : [])].map(other), deleted: []}));
        else if (/jobs\/job1\?images=0/.test(d.url)) {
          d.ok(json({id: "job1", kind: "image", state: finished ? "completed" : "generating", error: finished ? WHY : null, params, progress: {},
            created: 1, finished: finished ? 3 : null, now: 4}));
        }
        else if (/jobs\/job1$/.test(d.url)) Object.assign(d, {status: 200, response: body({images: MADE.map(btoa)})}).onload();
        else if (/galerie\/delete/.test(d.url)) d.ok({ok: false, status: 500, json: async () => ({error: {message: WHY}})});     // its disk is still full
      }
      await wait(5);
    }
    return elements["im-galerie-note"].innerHTML.replace(/<\/span>(?=<)/g, ", ").replace(/<[^>]*>/g, "").replace(/\u00a0/g, " ");
  };
  let undo = null;
  ctx.annonce = (...x) => { said.push(x.slice(0, 3).map((t) => t.replace(/\u00a0/g, " "))); undo = x[4] || undo; return annonce(...x); };
  const remove = {dataset: {a: "supprimer"}};                                // the button under the last image
  elements["im-scene"].querySelectorAll = (what) => (what === "[data-a]" ? [remove] : []);
  document.hidden = false; await wait(60);
  run(`Partage.mesures({shared: true, period: "p1", rev: 1})`);
  const before = await serve(false);
  await wait(600);                                                          // the page asks for its job twice a second
  const made = await serve();
  rev = 2; run(`Imagier.mesures({galerie: {rev: 2}})`);                       // the gallery moved: the page reads its list again
  const later = await serve(), kept = said.filter((x) => /ept|gard/.test(x[1]));
  if (!GESTURE) return {before, made, later, said: kept};
  said.length = 0;
  remove.onclick();
  const removed = await serve(), told = said.map((x) => x[1]);
  if (removed !== later) { undo.faire(); await wait(); rev = 3; run(`Imagier.mesures({galerie: {rev: 3}})`); }
  return {before, removed, told, back: await serve()};
"""


def refused(why: int = errno.ENOSPC, *file) -> str:
    """What the server's gallery says of an image that it could not write (a full disk, unless told): its own words, and the system's inside."""
    with tempfile.TemporaryDirectory() as folder, mock.patch.object(G, "_write", side_effect=OSError(why, os.strerror(why), *file)):
        switch = C.PageConversations(Path(folder))
        switch.share(True)
        try:
            G.PageGallery(Path(folder), switch).put({"id": "a-0", "cree": 1, "prompt": "x"}, {"image": base64.b64encode(b"a picture").decode()})
        except C.ConversationError as e:
            return str(e)
    raise AssertionError("it was written")


def note(images: int, but: int = 0) -> str:
    """The line over the gallery."""
    return f"{images} image{'s' * (images > 1)}, kept by the server, " + (f"except {but}" if but else "for every device")


@unittest.skipUnless(NODE, "node is not installed")
class AnImageTheServerCouldNotKeep(unittest.TestCase):
    """The server keeps the gallery, and its disk is full: the image showed as kept by the server, then was gone at the gallery's next change."""

    def go(self, why: str | None, made: int, kept: list, then_delete=False, french=False) -> dict:
        script = NOT_KEPT.replace("WHY", json.dumps(why)).replace("MADE", json.dumps(["a picture"] * made)).replace("KEPT", json.dumps(kept))
        script = script.replace("GESTURE", json.dumps(then_delete))
        got = play(script, {"partage-actif": True, "partage-periode": "p1", "images.travail": {"id": "job1"}}, ("lapilli-images.js",),
                   FRENCH if french else "")
        before = "1 image, gardée par le serveur, pour tous les appareils" if french else note(1)
        self.assertEqual((got.pop("broken"), got.pop("before")), ([], before))
        return got

    def test_the_page_says_it_and_holds_it(self):
        said = "The item could not be written: [Errno 28] No space left on device. Download %s before you close the page."
        one, two = [["alerte", "Not kept by the server", said % them] for them in ("this image", "these images")]
        self.assertEqual(self.go(refused(), 1, []), {"made": note(2, but=1), "later": note(2, but=1), "said": [one]})
        # two images, and room for the first one only: shown once, and its next reading of the server's list tells which one is there
        self.assertEqual(self.go(refused(), 2, ["job1"]), {"made": note(3, but=2), "later": note(3, but=1), "said": [two]})

    def test_all_of_it_in_french(self):
        line = "2 images, gardées par le serveur, sauf 1"
        for sentence, why in ((refused(), "le disque est plein"), (refused(errno.EACCES, "a-0.png"), "accès refusé : 'a-0.png'")):
            with self.subTest(sentence):
                said = f"L'élément n'a pas pu être écrit : {why}. Télécharge cette image avant de fermer la page."
                self.assertEqual(self.go(sentence, 1, [], french=True),
                                 {"made": line, "later": line, "said": [["alerte", "Pas gardée par le serveur", said]]})

    def test_it_is_deleted_without_the_server_and_comes_back_with_undo(self):
        """The server never had it, and its full disk takes no deletion either."""
        self.assertEqual(self.go(refused(), 1, [], then_delete=True), {"removed": note(1), "told": ["Image deleted"], "back": note(2, but=1)})

    def test_one_that_was_kept_then_deleted_elsewhere_goes(self):
        self.assertEqual(self.go(None, 1, []), {"made": note(2), "later": note(1), "said": []})


# the browser's IndexedDB, with one image of before; what it does of a new one: REFUSED, [the error's name, whether the request says it too]
GALLERY_OF_THE_BROWSER = r"""
  const rows = c.rows = new Map([["old-0", {id: "old-0", travail: "old", index: 0, nombre: 1, cree: 1, prompt: "a dog", vignette: new Blob(["x"])}]]);
  const db = {transaction: () => {
    const tx = {error: null, objectStore: () => ({getAll: () => later(() => [...rows.values()]), delete: (id) => { rows.delete(id); return later(() => {}); },
      put(f) { const {...copy} = f; wrote.push(copy); }})};
    const wrote = [], later = (read) => { const q = {result: undefined}; setTimeout(() => { q.result = read(); q.onsuccess && q.onsuccess(); }, 0); return q; };
    setTimeout(() => {
      if (!wrote.length || !REFUSED) { for (const f of wrote) rows.set(f.id, f); return tx.oncomplete(); }
      const error = {name: REFUSED[0]};
      if (REFUSED[1]) tx.onerror({target: {error}});                         // comes up from the request: the transaction has no error yet
      tx.error = error; tx.onabort({target: tx});
    }, 3);
    return tx;
  }};
  c.indexedDB = {open: () => { const r = {result: db}; setTimeout(() => r.onsuccess(), 0); return r; }};
"""
MADE = r"""
  const params = {model: "turbo", prompt: "a cat", width: 64, height: 64, count: 1, seed: 7}, said = [], annonce = ctx.annonce;
  const note = () => elements["im-galerie-note"].innerHTML.replace(/<\/span>(?=<)/g, ", ").replace(/<[^>]*>/g, "");
  ctx.annonce = (...x) => { if (x[0] === "alerte") said.push(x.slice(1, 3)); return annonce(...x); };
  await wait(60);
  requests(/jobs\/job1\?images=0/)[0].ok(json({id: "job1", kind: "image", state: "completed", params, progress: {}, created: 1, finished: 3, now: 4}));
  await wait();
  const answer = new TextEncoder().encode(JSON.stringify({id: "job1", state: "completed", images: [btoa("a picture")]})).buffer;
  Object.assign(requests(/jobs\/job1$/)[0], {status: 200, response: answer}).onload();
  await wait(80);
  const made = note();
  run("Imagier.montrer()");                                                 // the person goes to the chat, and back to the images
  await wait(60);
  return {made, back: note(), said};
"""

# a canvas that gives back what is drawn on it, or noise: HIDDEN
CANVAS = r"""
  const create = document.createElement;
  document.createElement = (tag) => tag !== "canvas" ? create(tag) : {toBlob: (ok) => ok(new Blob(["drawn smaller"])),
    getContext: () => ({fillRect() {}, drawImage() {}, getImageData: (x, y, w, h) =>
      ({data: Uint8ClampedArray.from({length: 4 * w * h}, (_, i) => i % 4 === 3 ? 255 : HIDDEN ? 37 * i % 256 : 64)})})};
  c.createImageBitmap = async () => ({width: 960, height: 960, close() {}});
"""


@unittest.skipUnless(NODE, "node is not installed")
class AnImageTheBrowserCouldNotKeep(unittest.TestCase):
    """The page said "kept in this browser", and the image was gone as soon as the person came back from the chat."""

    def go(self, refused: list | None) -> dict:
        got = play(MADE, {"images.travail": {"id": "job1"}}, ("lapilli-images.js",), GALLERY_OF_THE_BROWSER.replace("REFUSED", json.dumps(refused)))
        self.assertEqual(got.pop("broken"), [])
        return got

    def test_the_page_says_it_and_holds_it(self):
        full = "The browser's storage is full: delete some images from the gallery. Download this image before you close the page."
        private = "The gallery could not be written (UnknownError). Download this image before you close the page."
        for browser, refused, why in (("Chromium, full", ["QuotaExceededError", False], full), ("Firefox, full", ["QuotaExceededError", True], full),
                                      ("Safari's private window", ["UnknownError", True], private)):
            with self.subTest(browser):
                note = "2 images, kept in this browser, except 1"
                self.assertEqual(self.go(refused), {"made": note, "back": note, "said": [["Not kept in this browser", why]]})

    def test_one_it_keeps_is_as_before(self):
        self.assertEqual(self.go(None), {"made": "2 images, kept in this browser", "back": "2 images, kept in this browser", "said": []})

    def test_a_thumbnail_the_browser_hides_is_the_image_itself(self):
        """Firefox's resistFingerprinting gives a page noise for what it drew: every image of the gallery was that noise."""
        gestures = MADE.replace("return {made, back: note(), said};", 'return {kept: await ctx.rows.get("job1-0").vignette.text()};')
        for hidden, kept in ((False, "drawn smaller"), (True, "a picture")):
            with self.subTest(hidden=hidden):
                before = GALLERY_OF_THE_BROWSER.replace("REFUSED", "null") + CANVAS.replace("HIDDEN", json.dumps(hidden))
                got = play(gestures, {"images.travail": {"id": "job1"}}, ("lapilli-images.js",), before)
                self.assertEqual(got, {"kept": kept, "broken": []})


# two photos given to an edit model while a pack installs, and what stands in their row from one reading of the server to the next
A_PACK_INSTALLS = r"""
  const box = elements["im-refs"], create = document.createElement, file = elements["im-fichiers"];
  let row = [];
  document.createElement = (tag) => { const el = create(tag), parts = {}; el.querySelector = (what) => (parts[what] ??= create(what)); return el; };
  Object.defineProperty(box, "textContent", {set() { row = []; }});
  box.appendChild = (el) => row.push(el);
  const state = {limits: {}, models: {turbo: {available: true, edit: true}}, jobs: [],
    install_job: {id: "i1", model: "base", label: "Base", state: "downloading", started: 1, done: 1e9, total: 2e9, step: 1, steps: 2, file: "a.gguf"}};
  let readings = 0;
  const read = async () => {                                                 // the page asks every second (20 ms here), the server answers
    await wait(60);
    for (const d of asked.splice(0)) if (/^api\/images$/.test(d.url)) { readings++; d.ok(json(state)); }
    await wait();
  };
  document.hidden = false; run("Imagier.montrer()"); await read();
  file.files = ["a.png", "b.png"].map((name) => new File([name], name, {type: "image/png"}));
  file.onchange(); await wait();
  const names = () => row.map((el) => el.querySelector("img").alt).filter((x) => typeof x === "string"), given = names(), before = row;
  readings = 0; await read(); await read();
  const same = row === before;
  row[0].querySelector("button").onclick();                                  // the first one's cross
  await wait();
  return {given, readings, same, then: names(), and_the_button_to_add: row.length === 2};
"""
# two photos chosen, and "Generate" pressed twice before they are read
GENERATE_AT_ONCE = r"""
  run("Imagier.montrer()"); await wait();
  for (const d of requests(/^api\/images$/)) d.ok(json({limits: {}, models: {turbo: {available: true, edit: true}}, jobs: []}));
  await wait();
  const made = () => requests(/^api\/images\/jobs$/).map((d) => (d.body.refs || []).length), press = () => ctx.heard.submit({preventDefault() {}});
  elements["im-prompt"].value = "in blue";
  elements["im-fichiers"].files = NAMES.map((name) => new File([name], name, {type: "image/png"}));
  elements["im-fichiers"].onchange(); press(); press();
  const meanwhile = made();
  await wait(60);
  return {meanwhile, made: made()};
"""
PICTURES = r"""
  const later = c.setTimeout; c.setTimeout = (f, ms) => later(f, ms === 1000 ? 20 : ms);
  c.heard = {}; document.getElementById("im-form").addEventListener = (k, f) => { c.heard[k] = f; };
  c.createImageBitmap = async (f) => { if (/bad/.test(f.name)) throw new Error("unreadable"); return {width: 640, height: 480, close() {}}; };
  c.FileReader = function () { this.readAsDataURL = () => { this.result = "data:image/png;base64,AA=="; setTimeout(() => this.onload(), 0); }; };
"""


@unittest.skipUnless(NODE, "node is not installed")
class TheReferenceImages(unittest.TestCase):
    def test_they_stay_under_the_hand_while_a_pack_installs(self):
        """The row was made again every second: the click on "Add" or on a cross was lost if it came then, and the keyboard lost its place."""
        self.assertEqual(play(A_PACK_INSTALLS, {"images.reglages": {"modele": "turbo"}}, ("lapilli-images.js",), PICTURES),
                         {"given": ["a.png", "b.png"], "readings": 2, "same": True, "then": ["b.png"], "and_the_button_to_add": True, "broken": []})

    def test_generate_waits_for_those_being_read(self):
        """Pressed at once after a paste, it made an image without them; and it does not make one without an image that cannot be read."""
        for names, made in ((["a.png", "b.png"], [2]), (["a.png", "bad.png"], [])):
            with self.subTest(names):
                got = play(GENERATE_AT_ONCE.replace("NAMES", json.dumps(names)), {"images.reglages": {"modele": "turbo"}}, ("lapilli-images.js",), PICTURES)
                self.assertEqual(got, {"meanwhile": [], "made": made, "broken": []})


if __name__ == "__main__":
    unittest.main()
