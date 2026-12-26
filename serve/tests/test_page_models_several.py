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
IN_LINE = r"""
  run("Catalogue.suppression = () => null");
  const row = (id, status) => ({id, status: {value: status}, meta: {n_ctx: 65536}}), out = {};
  for (const [what, model, job, status] of CASES) {
    const live = {state: "unloaded", queued: 1, queue: [{api: null, model}]};
    const m = {engine: {model: "A"}, live, images: {job}, models: [row("A", status), row("B", status)]};
    run(`geste = {quoi: "${what}", modele: "${model}", apres: null, ok: null}; dessinerModeles(${JSON.stringify(m)})`);
    out[elements["mo-etat"].textContent] = run(`etatModele(${JSON.stringify(row(model, status))}, ${JSON.stringify(m)}).texte`);
  }
  return {out};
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


@unittest.skipUnless(NODE, "node is not installed")
class LoadInLine(unittest.TestCase):
    """Load asked for while the Images tab works: it waits for the job to end, minutes for a video, and the card said "Loading"."""

    def test_what_it_waits_for_is_said(self):
        image, video, later = {"kind": "image", "state": "generating"}, {"kind": "video", "state": "starting"}, {"kind": "image", "state": "waiting"}
        cases = [("load", "A", image, "unloaded"), ("load", "A", video, "unloaded"), ("use", "B", image, "unloaded"), ("use", "B", later, "unloaded"),
                 ("use", "B", None, "unloaded"), ("load", "A", None, "loading")]
        got = play(IN_LINE.replace("CASES", json.dumps(cases)))
        self.assertEqual(got.pop("broken"), [])
        self.assertEqual(got["out"], {
            "Waiting for the image being made to finish, then loading A…": "Waiting…",
            "Waiting for the video being made to finish, then loading A…": "Waiting…",
            "Waiting for the image being made to finish, then switching to B…": "Waiting…",
            "Waiting for the current response to finish, then switching to B…": "Waiting…",
            "Loading A…": "Loading…"})


if __name__ == "__main__":
    unittest.main()
