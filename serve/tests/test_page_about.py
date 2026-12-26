"""(Lapilli, v0.18) The About window, in node over a stub DOM (serve/tests/page_in_node.py)."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

COPY = r"""
  // a page opened by plain http from another device: no clipboard API; under an open window, the rest of the page is inert
  const page = {in: []}, dialog = {in: []}, button = {focus() { document.activeElement = this; }, querySelector: () => null,
    closest: (what) => (OPEN && what === "dialog" ? dialog : null)};
  let clipboard = "before", said = null;
  for (const box of [page, dialog]) box.appendChild = (e) => { box.in.push(e); };
  document.body = page; document.activeElement = button;
  document.createElement = () => ({style: {}, setAttribute() {}, remove() {},
    select() { if ((OPEN ? dialog : page).in.includes(this)) document.activeElement = this; }});
  document.execCommand = () => {                                            // it says true with nothing selected too
    if (WORKS && document.activeElement !== button) clipboard = document.activeElement.value;
    return WORKS;
  };
  ctx.annonce = (kind) => { said = kind; };
  await ctx.copier("http://10.0.0.2:8080/v1", button);
  return {clipboard, said, focus: document.activeElement === button};
"""


@unittest.skipUnless(NODE, "node runs the page")
class ItsCopyButtons(unittest.TestCase):
    def test_they_copy_from_another_device_too(self):
        """They said "Copied to the clipboard", and the clipboard still held what was there before."""
        for is_open in (True, False):
            for works in (True, False):
                with self.subTest(in_the_window=is_open, the_browser_lets_it=works):
                    got = play(COPY.replace("OPEN", json.dumps(is_open)).replace("WORKS", json.dumps(works)))
                    self.assertEqual(got, {"clipboard": "http://10.0.0.2:8080/v1" if works else "before", "said": "succes" if works else "erreur",
                                           "focus": True, "broken": []})


if __name__ == "__main__":
    unittest.main()
