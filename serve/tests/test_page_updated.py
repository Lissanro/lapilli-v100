"""(Lapilli, v0.18) "This page was updated" also when the server's page has no longer one of the files the open page runs. That 404 was
read as a server out of reach, and the notice never came: after a return to v0.17, or a version that renames a script."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

FILES = """c.document.querySelectorAll = (s) => (/lapilli/.test(s) ? ["web/lapilli.js", "web/lapilli-refus.js"] : [])
  .map((f) => ({getAttribute: () => f}));"""
READ = r"""
  const said = [], now = {"./": "page", "web/lapilli.js": "script", "web/lapilli-refus.js": "refusals"};
  ctx.said = said; run("annonce = (kind, title) => { said.push(title); return document.getElementById('notice'); }");
  const read = async () => {
    await wait(10);
    for (const d of asked.splice(0)) if (d.url in now) {
      const t = now[d.url]; d.ok({ok: typeof t === "string", status: typeof t === "string" ? 200 : t, text: async () => String(t)});
    }
    await wait(10); return said.splice(0);
  };
  const start = await read();                                               // the page this tab was given
  Object.assign(now, NOW); run("verifierPage()");
  return {start, said: await read()};
"""


@unittest.skipUnless(NODE, "node is not installed")
class ThePageWasUpdated(unittest.TestCase):
    def said(self, now: str) -> list:
        r = play(READ.replace("NOW", now), before=FILES)
        self.assertEqual((r["start"], r["broken"]), ([], []))
        return r["said"]

    def test_a_file_changed_or_gone_is_another_page(self):
        for now in ('{"web/lapilli.js": "newer"}', '{"./": "older", "web/lapilli-refus.js": 404}', '{"web/lapilli-refus.js": 404}'):
            self.assertEqual(self.said(now), ["This page was updated"], now)

    def test_the_same_page_or_no_server_says_nothing(self):
        gone = '{"./": 404, "web/lapilli.js": 404, "web/lapilli-refus.js": 404}'          # a proxy whose server is away
        for now in ("{}", gone, '{"web/lapilli.js": 503}'):
            self.assertEqual(self.said(now), [], now)


if __name__ == "__main__":
    unittest.main()
