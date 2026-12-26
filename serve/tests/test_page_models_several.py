"""(Lapilli, v0.18) About > Models with several models loaded at once (--max-loaded-models 2 or more): the card said "one runs at a time.
Switching unloads the one running", and asked for a switch with that same sentence, when the other model was loaded beside it or
would load on another card."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

GESTURES = r"""
  const made = [], create = document.createElement;
  document.createElement = (...x) => { const e = create(...x); made.push(e); return e; };
  run("Catalogue.suppression = () => null");
  const row = (id, value) => ({id, status: {value}, meta: {n_ctx: 65536}});
  const m = {engine: {model: "A"}, live: {state: "idle"}, models: [row("A", "loaded"), row("B", "loaded"), row("C", "unloaded")], ...MORE};
  const out = {};
  for (const id of ["B", "C"]) {
    made.length = 0;
    run(`confirmation = {quoi: "use", modele: "${id}"}; dessinerModeles(${JSON.stringify(m)})`);
    out[id] = made.map((e) => e.textContent).find((t) => typeof t === "string" && t.startsWith("Switch to"));
  }
  return {...out, help: elements["modeles-aide"].textContent};
"""


@unittest.skipUnless(NODE, "node is not installed")
class SeveralLoaded(unittest.TestCase):
    def said(self, more: dict) -> dict:
        got = play(GESTURES.replace("MORE", json.dumps(more)))
        self.assertEqual(got.pop("broken"), [])
        return got

    def test_one_at_a_time_is_said_where_it_is_so(self):
        switch = "Switch to {0}? The server unloads A, then loads {0}; requests wait meanwhile."
        self.assertEqual(self.said({}), {
            "B": switch.format("B"), "C": switch.format("C"),
            "help": "3 models on this server; one runs at a time. Switching unloads the one running, then loads the other; requests wait meanwhile."})

    def test_several_stay_loaded_where_the_server_keeps_them(self):
        self.assertEqual(self.said({"loaded_models": ["B", "A"]}), {
            "B": "Switch to B? It is loaded already.", "C": "Switch to C? The server loads it, and unloads only those it replaces.",
            "help": "3 models on this server; several can stay loaded, each on its own cards. Loading one unloads only those it replaces."})


if __name__ == "__main__":
    unittest.main()
