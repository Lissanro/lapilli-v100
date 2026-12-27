"""(Lapilli, v0.18) "This page was updated", when it did not come: the server's page has no longer one of the files the open page runs (that
404 was read as a server out of reach), or the browser gave the tab its old page (Back, a tab put to sleep, the last session opened again).
And what it says of the conversations: "Your conversations stay in this browser" was said also when the server keeps them, or nobody does,
or when the browser's storage is full."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

FILES = """c.document.querySelectorAll = (s) => (/lapilli/.test(s) ? ["web/lapilli.js", "web/lapilli-refus.js"] : [])
  .map((f) => ({getAttribute: () => f}));
  const plain = c.fetch; c.fetch = (url, o = {}) => { const r = plain(url, o); asked.at(-1).cache = o.cache; return r; };"""
READ = r"""
  const said = [], texts = [], now = {"./": "page", "web/lapilli.js": "script", "web/lapilli-refus.js": "refusals"}, kept = {...now, ...KEPT};
  Object.assign(ctx, {said, texts});
  run("annonce = (kind, title, text) => { said.push(title); texts.push(text); return document.getElementById('notice'); }");
  const read = async () => {
    for (let k = 0; k < 3; k++) {
      await wait(10);
      for (const d of asked.splice(0)) if (d.url in now) {
        const t = (d.cache === "force-cache" ? kept : now)[d.url];           // what the browser kept, or the server's
        d.ok({ok: typeof t === "string", status: typeof t === "string" ? 200 : t, text: async () => String(t)});
      }
    }
    return said.splice(0);
  };
  const start = await read();                                               // the page this tab was given
  run(`sante = {model: "m", max_context: 8192}; santeLue = true;`);
  await send("hello"); chats()[0].ok(answer("Hi.")); await wait(); texts.length = 0;
  Object.assign(now, NOW); run("verifierPage()");
  return {start, said: await read(), text: texts.join()};
"""
KEPT_WHERE = [({}, "", "Your conversations stay in this browser."),
              ({"partage-actif": True}, "", "Your conversations are kept by the server."),
              ({}, "const no = () => { throw new Error('blocked'); }; c.localStorage = {getItem: no, setItem: no};",
               "This browser blocks storage: reloading loses the conversations of this page."),
              ({}, "c.localStorage.setItem = () => { throw new Error('full'); };",
               "Browser storage is full: reloading loses what it could not keep.")]

# the server keeps them, and is away while a message goes: what the notice says when it is back with a newer page, then once that
# conversation has gone on
AWAY = r"""
  const texts = [], files = {"./": "page", "web/lapilli.js": "script", "web/lapilli-refus.js": "refusals"}, words = {textContent: ""};
  const notice = {isConnected: true, querySelector: () => words}, held = new Map();
  let there = true, rev = 11;
  Object.assign(words, {addEventListener() {}});
  ctx.show = (text) => { words.textContent = text; return notice; };
  run("{ const other = annonce; annonce = (...x) => (x[1] === 'This page was updated' ? show(x[2]) : other(...x)); }");
  const serve = async () => {
    for (let k = 0; k < 6; k++) {
      await wait(10);
      for (const d of asked.splice(0)) {
        if (!there) d.ok({ok: false, status: 502, text: async () => "", json: async () => ({})});
        else if (d.url in files) d.ok({ok: true, status: 200, text: async () => files[d.url]});
        else if (/conversations\/list/.test(d.url)) d.ok(json({shared: true, period: "p1", rev, deleted: [], conversations: [...held.values()]}));
        else if (/conversations\/put/.test(d.url)) {
          const {id, titre, modifie} = d.body.conversation, empreinte = String(++rev);
          held.set(id, {id, titre, modifie, empreinte}); d.ok(json({kept: "page", rev, empreinte}));
        }
        else if (/chat\/completions/.test(d.url)) d.ok(answer("Yes."));
      }
    }
  };
  const reading = async () => { run(`Partage.mesures({shared: true, period: "p1", rev: ${rev}})`); await serve(); };
  run(`sante = {model: "m", max_context: 8192}; santeLue = true;`);
  await serve(); await reading();
  there = !AWAY; await send("hello"); await serve();
  there = true; files["web/lapilli.js"] = "newer"; rev += 100;
  run("verifierPage()"); await reading(); texts.push(words.textContent);
  await send("and now?"); await serve(); texts.push(words.textContent);
  return {texts};
"""


@unittest.skipUnless(NODE, "node is not installed")
class ThePageWasUpdated(unittest.TestCase):
    def said(self, now: str) -> list:
        r = play(READ.replace("NOW", now).replace("KEPT", "{}"), before=FILES)
        self.assertEqual((r["start"], r["broken"]), ([], []))
        return r["said"]

    def test_a_file_changed_or_gone_is_another_page(self):
        for now in ('{"web/lapilli.js": "newer"}', '{"./": "older", "web/lapilli-refus.js": 404}', '{"web/lapilli-refus.js": 404}'):
            self.assertEqual(self.said(now), ["This page was updated"], now)

    def test_the_same_page_or_no_server_says_nothing(self):
        gone = '{"./": 404, "web/lapilli.js": 404, "web/lapilli-refus.js": 404}'          # a proxy whose server is away
        for now in ("{}", gone, '{"web/lapilli.js": 503}'):
            self.assertEqual(self.said(now), [], now)

    def test_a_tab_the_browser_restored_runs_the_old_page(self):
        r = play(READ.replace("NOW", "{}").replace("KEPT", '{"web/lapilli.js": "older"}'), before=FILES)
        self.assertEqual((r["start"], r["said"], r["broken"]), (["This page was updated"], [], []))

    def test_it_says_where_the_conversations_are(self):
        for stock, browser, where in KEPT_WHERE:
            r = play(READ.replace("NOW", '{"web/lapilli.js": "newer"}').replace("KEPT", "{}"), stock, before=FILES + browser)
            self.assertEqual((r["text"], r["broken"]), (f"Reload to use the new version. {where}", []))

    def test_it_says_when_the_server_does_not_have_the_last_message(self):
        kept, lost = KEPT_WHERE[1][2], "Your last changes are not on the server: reloading loses them."
        for away, first in (("false", kept), ("true", lost)):
            r = play(AWAY.replace("AWAY", away), {"partage-actif": True, "partage-periode": "p1"}, before=FILES)
            self.assertEqual(r, {"texts": [f"Reload to use the new version. {t}" for t in (first, kept)], "broken": []})


if __name__ == "__main__":
    unittest.main()
