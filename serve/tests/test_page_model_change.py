"""(Lapilli, v0.18) What About shows follows the model that serves. A context, an image input, adapters or a temperature chosen for the
model before and not applied stayed on the next one's cards ("Not applied yet."), and Apply or Save gave them to that one. The thinking
effort "none" kept the words of the first model shown, whether the one that serves can answer without thinking or not."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

START = r"""
  const settings = {supported: true, context: {value: 65536, choices: [65536, 131072]}, vision: {value: "on", available: true},
    drafts: {value: "on"}, loaded: true, state: {status: "idle"},
    defaults: [{key: "temperature", value: 0.6, source: "model file", model_file: 0.6}, {key: "reasoning_effort", value: null, source: "none"}]};
  // a reading of /metrics, and what the page asks after it
  const read = async (model, health = {}) => {
    run("relever()");
    for (let k = 0; k < 6; k++) {
      await wait(10);
      for (const d of asked.splice(0)) {
        if (/metrics/.test(d.url)) d.ok(json({engine: {model, max_context: 65536}, live: {state: "idle"}, models: []}));
        else if (/health/.test(d.url)) d.ok(json({model, max_context: 65536, images: true, loaded: true, ...health}));
        else if (/api\/engine-settings/.test(d.url)) d.ok(json(settings));
      }
    }
  };
"""
APPLIED = START + r"""
  await read("A");
  await Promise.all([run("lireReglagesMoteur()"), read("A")]);
  run("nouveauChoix({context: 131072}); choixDefauts = {temperature: 0.2};");
  await read("A");                                                          // the next readings of the same model leave the choice alone
  if (OTHER) await read("B");
  run('$("m-appliquer").onclick(); $("d-enregistrer").onclick();');
  await wait();
  return {sent: requests(/engine-settings/).filter((d) => d.body).map((d) => d.body)};
"""
EFFORT = START + r"""
  run("Apropos.ouvert = () => true");
  let blocks = "";
  document.getElementById("d-liste").replaceChildren = (...els) => { blocks = els.map((e) => e.innerHTML).join(""); };
  const none = () => (/<option value="none">([^<]*)</.exec(blocks) || [])[1];
  await read("A", {always_thinks: false});
  await run("lireReglagesMoteur(), 0"); await read("A", {always_thinks: false});
  const out = [none()];
  for (const [model, always_thinks] of [["B", true], ["A", false]]) {
    await read(model, {always_thinks}); await read(model, {always_thinks});    // the first reading asks /health, the next one draws
    out.push(none());
  }
  return {out};
"""


@unittest.skipUnless(NODE, "node is not installed")
class AnotherModelServes(unittest.TestCase):
    def test_no_thinking_is_said_of_a_model_that_can(self):
        plain, little = "none (no thinking)", "none (this model still thinks a little)"
        self.assertEqual(play(EFFORT), {"out": [plain, little, plain], "broken": []})

    def test_a_choice_not_applied_is_for_the_model_it_was_made_for(self):
        chosen = [{"context": 131072}, {"defaults": {"temperature": 0.2}}]
        self.assertEqual(play(APPLIED.replace("OTHER", "false")), {"sent": chosen, "broken": []})
        self.assertEqual(play(APPLIED.replace("OTHER", "true")), {"sent": [], "broken": []})


if __name__ == "__main__":
    unittest.main()
