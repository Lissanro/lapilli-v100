"""(Lapilli) The page's voice mode, in node over a stub DOM (serve/tests/page_in_node.py)."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

# a conversation by voice: a microphone, a loudspeaker and a server that say what the real ones say
TALK = r"""
  const nodes = {}, link = {readyState: 1, send() {}, close() {}}, plain = ctx.fetch;
  Object.assign(ctx, {isSecureContext: true, AudioContext: function () { return stub(); }, WebSocket: function () { return link; },
    AudioWorkletNode: function (c, name) { return nodes[name] = Object.assign(stub(), {port: {postMessage() {}}}); },
    fetch: (url, o = {}) => Promise.race([plain(url, o), new Promise((_, no) => o.signal             // a request that is stopped ends
      && o.signal.addEventListener("abort", () => no(Object.assign(new Error("stopped"), {name: "AbortError"}))))])});
  ctx.location.href = "http://x/";
  ctx.navigator.mediaDevices = {getUserMedia: async () => Object.assign(stub(), {getAudioTracks: () => [], getTracks: () => []})};
  ctx.VoixMoi.active = () => false;
  const server = (m) => link.onmessage({data: m instanceof ArrayBuffer ? m : JSON.stringify(m)}), state = () => run("Voix.etat()");
  const piece = () => nodes["lapilli-micro"].port.onmessage({data: {niveau: 0, son: new ArrayBuffer(8)}});
  const time = async () => { for (let k = 0; k < 4; k++) { piece(); await wait(20); } };            // it sends one every 20 ms
  const say = async (text) => { for (const m of [{type: "speech"}, {type: "turn"}, {type: "heard", text, ms: 1, seconds: 1}]) server(m); await time(); };
  const last = () => chats().at(-1).body.messages.at(-1).content.replace(/^\[I am speaking[^\]]*\]\s*/, "");
  elements.saisie.value = "";
  run(`sante = {model: "m", max_context: 8192}; santeLue = true; courante = "a";
    const turn = (i) => [{role: "user", texte: "q" + i, temps: 1},
                         {role: "assistant", texte: "a" + i, ecrits: 1500, lus: 1000 + 1200 * i, temps: 1, meta: []}];
    convs = [{id: "a", titre: "A", modifie: 2, messages: ${FULL} ? [1, 2, 3, 4, 5].flatMap(turn) : []}, {id: "b", titre: "B", modifie: 1, messages: []}];
    const a = convs[0];`);
  run("Voix.ouvrir()");
  await wait();
  requests(/api\/voice$/)[0].ok(json({settings: {}}));
  await wait();
  link.onopen(); server({type: "ready", tongue: "en", who: "all", talk: "t1"});
"""


@unittest.skipUnless(NODE, "node runs the page")
class Talking(unittest.TestCase):
    def go(self, gestures: str, full: bool) -> dict:
        got = play(TALK.replace("${FULL}", str(full).lower()) + gestures, scripts=("lapilli-voix.js",))
        self.assertEqual(got.pop("broken"), [])
        return got

    def test_what_is_said_before_an_answer_is_heard_goes_on_in_the_same_message(self):
        """While the page summarized a long conversation first, each sentence became a message of its own: the first was answered without
        the rest, aloud, and cut by the answer to the next one; and the orb said it was listening."""
        summary = """
            const states = [state(), run("!!compactage")];
            server({type: "speech"}); server({type: "silence"});                     // a noise
            states.push(state());
            await say("in Rome"); await say("under Trajan?");
            chats()[0].ok(answer("A summary."));
            await wait();
            for (const d of requests(/tokenize/)) d.ok(json({tokens: [1, 2]}));
        """
        for full, gestures, states in ((False, "const states = []; await say('in Rome'); await say('under Trajan?');", []),
                                       (True, summary, ["reflechit", True, "reflechit"])):
            with self.subTest(a_summary_first=full):
                got = self.go("await say('And then,');" + gestures + "await time(); return {states, sent: last(), more: chats().length};", full)
                self.assertEqual((got["states"], got["sent"]), (states, "And then, in Rome under Trajan?"))
                self.assertEqual(got["more"], 2 if full else 3)                      # the summary and the message; without one, each stops the last

    def test_a_summary_stopped_by_hand_gives_all_the_words_back(self):
        got = self.go("""
            await say("And then,"); await say("in Rome?");
            elements["btn-arreter"].onclick();
            await time();
            return {input: elements.saisie.value, state: state(), asked: chats().length, left: run("a.messages.length")};
        """, True)
        self.assertEqual(got, {"input": "And then, in Rome?", "state": "ecoute", "asked": 1, "left": 10})

    def test_words_said_while_an_answer_is_asked_again_come_back_when_its_summary_is_stopped(self):
        """Regenerate, or "compact and try again", near the end of the context: the words went on in the message, and Stop left them there,
        above the old answer that had not read them; the orb said "Thinking" with nothing under way."""
        for again in ("regenerer()", "compacterEtReessayer()"):
            with self.subTest(again):
                got = self.go("""
                    run("for (const m of a.messages) if (m.role === 'user') m.parle = true; a.messages[9].fin = 'length'");
                    run(`AGAIN`);
                    await say("in Athens?"); await say("or in Sparta?");
                    const waits = run("a.messages.at(-1).texte");
                    elements["btn-arreter"].onclick();
                    await time();
                    return {waits, input: elements.saisie.value, state: state(), asked: chats().length,
                            last: run("a.messages.slice(-2).map((m) => m.texte).join()")};
                """.replace("AGAIN", again), True)
                self.assertEqual(got, {"waits": "q5 in Athens? or in Sparta?", "input": "in Athens? or in Sparta?", "state": "ecoute", "asked": 1,
                                       "last": "q5,a5"})

    def test_what_was_heard_of_an_answer_is_said_in_its_conversation_only(self):
        """The model of the other one read, "I interrupted you: I only heard your answer up to", then words it had not said."""
        note = '[I interrupted you: I only heard your answer up to "Rome was not built".]' + chr(10) * 2
        for touched, elsewhere in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(orb_touched=touched, another_conversation=elsewhere):
                got = self.go("""
                    await say("Tell me about Rome.");
                    chats()[0].ok(answer("Rome was not built in a day. It took a very long time."));
                    await wait();
                    const sound = new ArrayBuffer(8 + 2 * 24000 * 4), speaker = (data) => nodes["lapilli-voix"].port.onmessage({data});
                    new DataView(sound).setUint32(0, 1, true);
                    server({type: "saying", id: 1, text: "Rome was not built in a day."}); server(sound);
                    speaker({debut: 1}); speaker({joue: [[1, 3]]});                  // three seconds of four
                """ + ('elements["voix-orbe"].onclick();' if touched else "") + ('run(`choisirConv("b")`);' if elsewhere else "") + """
                    await say("Hello there.");
                    return {sent: last(), open: run("courante")};
                """, False)
                self.assertEqual(got, {"sent": "Hello there.", "open": "b"} if elsewhere else {"sent": note + "Hello there.", "open": "a"})

    def test_the_rest_of_a_sentence_still_being_made_was_not_heard(self):
        """Beside a busy processor the voice makes its sound no faster than one listens: what had come of a sentence passed for all of it, and
        the model was told that words had been heard which had not been said yet."""
        for made, heard in ((False, "I can prepare the summary"), (True, "meeting, with its three open points, and read it to you just")):
            with self.subTest(all_of_it_had_come=made):
                got = self.go("""
                    await say("What can you do?");
                    const text = "I can prepare the summary of your last meeting, with its three open points, and read it to you just before you leave.";
                    chats()[0].ok(answer(text));
                    await wait();
                    const sound = new ArrayBuffer(8 + 2 * 24000 * 2), speaker = (data) => nodes["lapilli-voix"].port.onmessage({data});
                    new DataView(sound).setUint32(0, 1, true);
                    server({type: "saying", id: 1, text}); server(sound);            // two seconds of it so far
                """ + ('server({type: "sent", id: 1});' if made else "") + """
                    speaker({debut: 1}); speaker({joue: [[1, 1.8]]});
                    await say("Stop.");
                    return {sent: last()};
                """, False)
                self.assertEqual(got["sent"], f'[I interrupted you: I only heard your answer up to "{heard}".]' + chr(10) * 2 + "Stop.")


@unittest.skipUnless(NODE, "node runs the page")
class Leaving(unittest.TestCase):
    def test_a_page_left_during_a_conversation_has_its_keyboard_back(self):
        """A browser that keeps the page for its Back button shows it again as it was left (its microphone and its link are closed): the
        voice's panel stood there, its buttons did nothing, and the text field was hidden until a reload."""
        got = play("""
            Object.assign(ctx, {isSecureContext: true, AudioContext: function () { return stub(); }, AudioWorkletNode: function () { return stub(); }});
            ctx.navigator.mediaDevices = {getUserMedia: () => new Promise(() => {})};        // the browser asks for the microphone
            ctx.VoixMoi.active = () => false;
            const seen = () => ({panel: !elements.voix.hidden, field: !elements["saisie-form"].hidden, open: run("Voix.active()")});
            run("Voix.ouvrir()");
            await wait();
            const during = seen();
            for (const f of listeners.pagehide) f({persisted: true});
            return {during, back: seen()};
        """, scripts=("lapilli-voix.js",))
        self.assertEqual(got["during"], {"panel": True, "field": False, "open": True}, got["broken"])
        self.assertEqual(got["back"], {"panel": False, "field": True, "open": False})

    def test_a_page_left_while_a_voice_is_recorded_offers_to_start_again(self):
        """The same, in About > Voice, "Record your voice": "I am done" stood there, and did nothing."""
        got = play("""
            Object.assign(ctx, {isSecureContext: true, AudioContext: function () { return stub(); }, AudioWorkletNode: function () { return stub(); }});
            ctx.navigator.mediaDevices = {getUserMedia: () => new Promise(() => {})};
            const seen = () => ({start: !elements["vx-moi-go"].hidden, done: !elements["vx-moi-fin"].hidden, on: run("VoixMoi.active()")});
            run("VoixMoi.ouvrir(null, 'Me')");
            elements["vx-moi-go"].onclick();
            await wait();
            const during = seen();
            for (const f of listeners.pagehide) f({persisted: true});
            return {during, back: seen(), note: elements["vx-moi-note"].textContent};
        """, scripts=("lapilli-voix.js", "lapilli-voix-moi.js"))
        self.assertEqual(got["during"], {"start": False, "done": True, "on": True}, got["broken"])
        self.assertEqual((got["back"], got["note"]), ({"start": True, "done": False, "on": False},
                                                      "The recording stopped when you left this page: start again."))


if __name__ == "__main__":
    unittest.main()
