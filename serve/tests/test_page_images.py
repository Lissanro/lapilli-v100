"""(Lapilli, v0.18) A finished image on its way to the page is not forgotten: a page opened again before it is there, or after a
transfer that failed, asks the server for it again. The page forgot its job as soon as the job was finished, then read its files: a
video that takes a minute to come through a slow link was lost by a reload, while the server still had it."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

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


if __name__ == "__main__":
    unittest.main()
