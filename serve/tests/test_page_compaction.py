"""(Lapilli, v0.18) A message that waits for a summary is sent once the summary is written, whatever is clicked meanwhile. Another
conversation could be opened, begun or the same one deleted while the page summarized one: the message then never left, and the page
stayed "writing" until it was reloaded (its Stop button had nothing to stop). The page's own scripts run in node over a stub DOM."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
NODE = shutil.which("node")
HARNESS = r"""
const fs = require("fs"), path = require("path"), vm = require("vm");
const [web, gesture] = process.argv.slice(-2);
function stub() {
  return new Proxy(function () { return stub(); }, {
    get(t, k) {
      if (k === Symbol.toPrimitive) return () => "";
      if (k === "then") return undefined;
      if (k === Symbol.iterator) return function* () {};
      if (k === "length") return 0;
      if (!(k in t)) t[k] = stub();
      return t[k];
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
const elements = {}, document = stub(), asked = [], broken = [], observer = function () { return {observe() {}, disconnect() {}}; };
document.getElementById = (id) => elements[id] || (elements[id] = stub());
document.documentElement = {lang: "en", dataset: {}, classList: {toggle() {}}};
const base = {document, console, navigator: {language: "en-US"}, location: {search: "", hash: "", pathname: "/", origin: "http://x"},
  localStorage: {getItem: () => null, setItem() {}}, matchMedia: () => ({matches: false, addEventListener() {}}),
  fetch: (url, o) => new Promise((ok) => { asked.push({url, ok}); }),                                  // answered below, never by itself
  setTimeout: (f, ms) => (ms > 1000 ? 0 : setTimeout(f, ms)), clearTimeout, setInterval: () => 0, clearInterval() {},
  requestAnimationFrame: (f) => setTimeout(f, 0), addEventListener() {}, ResizeObserver: observer, MutationObserver: observer,
  getComputedStyle: () => stub(), performance, HTMLElement: function () {}, AbortController, TextDecoder, history: {replaceState() {}},
  innerHeight: 800};
const src = ["lapilli-langue.js", "lapilli-refus.js", "lapilli.js"].map((f) => fs.readFileSync(path.join(web, f), "utf8")).join("\n;\n");
let ctx = null;
for (const others = []; !ctx && others.length < 40;) {                      // the page's other scripts' globals, as stubs
  const c = vm.createContext({...base, ...Object.fromEntries(others.map((m) => [m, stub()]))});
  c.window = c;
  try { vm.runInContext(src, c); ctx = c; }
  catch (e) { const m = /^(\w+) is not defined/.exec(e.message); if (!m) throw e; others.push(m[1]); }
}
process.on("unhandledRejection", (e) => broken.push(String(e)));
const run = (s) => vm.runInContext(s, ctx), wait = () => new Promise((r) => setTimeout(r, 60));
const chats = () => asked.filter((d) => /chat\/completions/.test(d.url));
const stream = (...events) => {
  const parts = events.map((e) => ({value: new TextEncoder().encode(`data: ${JSON.stringify(e)}\n\n`), done: false}));
  return {ok: true, status: 200, body: {getReader: () => ({read: async () => parts.shift() || {done: true}})}};
};
const answer = (text) => stream({choices: [{delta: {content: text}}]},
  {choices: [{delta: {}, finish_reason: "stop"}], usage: {completion_tokens: 3, prompt_tokens: 9}});
(async () => {
  run(`sante = {model: "m", max_context: 8192}; santeLue = true;
    const turn = (i) => [{role: "user", texte: "q" + i, temps: 1}, {role: "assistant", texte: "a" + i, ecrits: 1500, lus: 1000 + 1200 * i, temps: 1, meta: []}];
    convs = [{id: "a", titre: "A", modifie: 2, messages: [1, 2, 3, 4, 5].flatMap(turn)}, {id: "b", titre: "B", modifie: 1, messages: turn(1)}];
    courante = "a"; const a = convs[0];`);
  await wait();
  elements.saisie.value = "and then?";
  run("envoyer()");
  await wait();
  const summary = {asked: chats().length, writing: run("!!compactage")};
  run(gesture);                                                             // while the summary is being written
  chats()[0].ok(answer("A summary."));
  await wait();
  for (const d of asked.filter((x) => /tokenize/.test(x.url))) d.ok({ok: true, json: async () => ({tokens: [1, 2]})});
  await wait();
  const sent = chats().length - 1;
  if (sent) chats()[1].ok(answer("The answer."));
  await wait();
  console.log(JSON.stringify({summary, sent, stuck: run("!!enCours || !!compactage"), last: run("a.messages.at(-1).texte"), open: run("courante"), broken}));
  process.exit(0);
})().catch((e) => { console.error(e, broken); process.exit(1); });
"""


@unittest.skipUnless(NODE, "node is not installed")
class WhileASummaryIsWritten(unittest.TestCase):
    def play(self, gesture: str) -> dict:
        r = subprocess.run([NODE, "-e", HARNESS, "--", str(WEB), gesture], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_the_message_is_sent_and_the_page_is_free_again(self):
        for gesture in ("", 'choisirConv("b")', "nouvelleConv()", 'supprimerConv("a")', 'supprimerConv("b")',
                        'courante = "b"; dessinerFil()'):                  # the last: a deletion's "Undo" opens its conversation again
            with self.subTest(gesture):
                got = self.play(gesture)
                self.assertEqual(got.pop("summary"), {"asked": 1, "writing": True})
                self.assertEqual(got, {"sent": 1, "stuck": False, "last": "The answer.", "broken": [],
                                       "open": "b" if gesture.startswith("courante") else "a"})


if __name__ == "__main__":
    unittest.main()
