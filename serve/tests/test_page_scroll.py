"""(Lapilli, v0.18) The page follows a response as it is written, until the user scrolls up, by however little. Any 140 px from the end
counted as the end: one step of the wheel up, and the next words pulled the page back down. The page's own lines run in node, over a
box that scrolls."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "web" / "lapilli.js"
NODE = shutil.which("node")
HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const page = fs.readFileSync(process.argv.at(-1), "utf8");
const from = page.indexOf('const filDefile = $("fil-defile")'), last = page.indexOf('filDefile.addEventListener("scroll"', from);
const lines = page.slice(from, page.indexOf("{passive: true});", last) + "{passive: true});".length);
let top_ = 0, heard = [];
const box = {scrollHeight: 500, clientHeight: 500, addEventListener: (type, f) => { if (type === "scroll") heard.push(f); },
  get scrollTop() { return top_; },
  set scrollTop(v) { const was = top_; top_ = Math.max(0, Math.min(v, this.scrollHeight - this.clientHeight)); if (top_ !== was) heard.forEach((f) => f()); }};
const button = {hidden: true};
const c = vm.createContext({$: (id) => (id === "fil-defile" ? box : button)});
vm.runInContext(lines, c);
const written = (px) => { box.scrollHeight += px; vm.runInContext("descendre()", c); return [top_, button.hidden]; };
const to = (px) => { box.scrollTop = px; };
const out = {};
out.follows = [written(200), written(20)];
to(215); out.fivePxUp = written(20);
to(210); out.slowlyFurther = [written(20), written(20), written(100)];
to(330); out.nearTheEnd = written(20);
to(100); out.farUp = written(20);
box.scrollHeight -= 60; to(box.scrollHeight); out.backAtTheEnd = written(20);
box.scrollHeight -= 60; box.scrollTop = top_; out.aShorterText = written(20);      // the thinking folds: the browser moves the view up itself
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(NODE, "node is not installed")
class Scroll(unittest.TestCase):
    def test_a_small_step_up_is_enough_to_stay(self):
        r = subprocess.run([NODE, "-e", HARNESS, str(PAGE)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        o = json.loads(r.stdout)
        self.assertEqual(o["follows"], [[200, True], [220, True]])
        self.assertEqual(o["fivePxUp"], [215, True])
        self.assertEqual(o["slowlyFurther"], [[210, True], [210, True], [210, False]])     # far enough: the button down shows
        self.assertEqual(o["nearTheEnd"], [400, True])
        self.assertEqual(o["farUp"], [100, False])
        self.assertEqual(o["backAtTheEnd"], [380, True])
        self.assertEqual(o["aShorterText"], [340, True])


if __name__ == "__main__":
    unittest.main()
