"""(Lapilli, v0.18) A conversation that holds an image goes on with a model that reads text only (another model chosen in About, or
"Image input" turned off): the page sends every message with the whole conversation, and the server refused each one, for an image
sent long before. The model now reads that there was one, as it already does for an image this browser no longer keeps."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

GESTURES = r"""
  run(`sante = {model: "m", max_context: 8192, images: IMAGES}; santeLue = true; mesures = {engine: {model: SERVED}, live: {state: "idle"}};
    convs = [{id: "a", titre: "A", modifie: 1, messages: [
      {role: "user", texte: "what is it?", images: [{nom: "cat.png", image: "data:image/png;base64,AAAA"}, {nom: "old.png", image: null}], temps: 1},
      {role: "assistant", texte: "A cat.", temps: 1, meta: []}]}];
    courante = "a";`);
  await send("and its color?");
  const sent = chats()[0].body.messages;
  chats()[0].ok(answer("Grey."));
  await wait();
  return {sent, last: run("convs[0].messages.at(-1).texte"), kept: run("convs[0].messages[0].images[0].image")};
"""
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
GONE = {"type": "text", "text": '[image "old.png": no longer kept by this browser]'}


@unittest.skipUnless(NODE, "node is not installed")
class AnImageInTheConversation(unittest.TestCase):
    def content(self, images: bool, served: str = "m") -> list:
        got = play(GESTURES.replace("IMAGES", json.dumps(images)).replace("SERVED", json.dumps(served)))
        self.assertEqual((got["broken"], got["last"]), ([], "Grey."))
        self.assertEqual(got["kept"], IMAGE["image_url"]["url"])           # the conversation keeps it, for a model that reads it
        self.assertEqual([m["role"] for m in got["sent"]], ["user", "assistant", "user"])
        return got["sent"][0]["content"]

    def test_a_model_that_reads_images_gets_it(self):
        self.assertEqual(self.content(True), [{"type": "text", "text": "what is it?"}, IMAGE, GONE])

    def test_a_model_that_reads_text_only_is_told(self):
        self.assertEqual(self.content(False), [{"type": "text", "text": "what is it?"},
                                               {"type": "text", "text": '[image "cat.png": this model reads text only]'}, GONE])

    def test_the_model_before_does_not_speak_for_the_one_just_chosen(self):
        self.assertEqual(self.content(False, "another")[1], IMAGE)          # /health has not been read again yet: the server says


if __name__ == "__main__":
    unittest.main()
