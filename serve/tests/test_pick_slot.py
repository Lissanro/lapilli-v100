"""Which batch slot a request gets: the one that holds its conversation, its session's, an empty one, the least recently used."""
import unittest

from serve.engine.process import ProcessEngine


class PickSlot(unittest.TestCase):
    def engine(self, n):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [0] * n
        e.slot_used = [0.0] * n
        e.slot_epoch = [0] * n
        e.slot_owner = {}
        e.slot_thread = [None] * n
        return e

    def hold(self, e, held):
        """The slots' idle conversations (id lists): what the engine holds, and what it would say each covers of a prompt."""
        self.held = held
        e.slot_held = [len(h) for h in held]

    def pick(self, e, prompt, session=None):
        meet = [len(h) if h and len(h) < len(prompt) and prompt[:len(h)] == h else 0 for h in self.held]
        return e.pick_slot(meet, len(prompt), session)

    def test_the_slot_that_holds_the_conversation(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3], [], [1, 2, 3, 4, 5]])
        e.slot_used = [5.0, 0.0, 9.0]
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5, 6]), 2)       # the longest held start
        self.assertEqual(self.pick(e, [1, 2, 3, 9]), 0)
        self.assertEqual(self.pick(e, [7, 8]), 1)                    # no match: the empty slot first
        e.slot_busy[1] = True
        self.assertEqual(self.pick(e, [7, 8]), 0)                    # then the one used longest ago
        e.slot_busy = [True] * 3
        self.assertIsNone(self.pick(e, [7, 8]))
        e.slot_busy = [False] * 3
        self.assertEqual(self.pick(e, [1, 2, 3]), 1)                 # a held prompt is never the WHOLE prompt

    def test_a_partial_match_does_not_outrank_a_slot_that_holds_nothing(self):
        e = self.engine(2)
        e.slot_held = [4000, 0]                     # slot 0 holds a large idle conversation, slot 1 holds nothing
        e.slot_used = [0.0, 5.0]
        prompt = [1, 2, 3] + [9] * 37
        self.assertEqual(e.pick_slot([3, 0], len(prompt)), 1)        # 3 of its 40 tokens: a shared head, not a continuation
        self.assertEqual(e.pick_slot([4000, 0], 4040), 0)            # all 4000: the conversation's own slot
        self.assertEqual(e.pick_slot([3, 0], len(prompt), "s"), 1)   # and the session's own slot does not change that

    def test_a_long_shared_head_goes_to_the_slot_that_holds_it(self):
        e = self.engine(3)
        e.slot_held = [7000, 0, 6900]               # slots 0 and 2 hold chats that start with the same system prompt
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([6700, 0, 6700], 6750), 2)     # its checkpoint, not the empty slot; the older chat first
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750), 0)
        self.assertEqual(e.pick_slot([1000, 0, 0], 1050), 1)        # below the minimum: the empty slot keeps slot 0's chat
        self.assertEqual(e.pick_slot([7000, 0, 6700], 7050), 0)     # a continuation still outranks a shared head
        # A live session-owned slot holding another conversation is not clobbered by a shared head when an unowned slot is free.
        e.claim_slot(0, "s1")
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750, "s1"), 1)

    def test_a_cancelled_slot_reuses_its_checkpoint(self):
        e = self.engine(3)
        e.slot_held = [400, 0, 400]                 # below SHARED_HEAD_MIN: slot 0 ended cancelled, slot 2 ended normally
        e.slot_cancelled = [True, False, False]
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([350, 0, 0], 380), 0)          # cancelled slot reuses its checkpoint even below 1024
        self.assertEqual(e.pick_slot([0, 0, 350], 380), 1)          # live non-cancelled slot below 1024 is still protected
        # On a tie at >= SHARED_HEAD_MIN, a cancelled slot is reused ahead of a live idle slot.
        e.slot_held = [7000, 0, 7000]
        e.slot_cancelled = [True, False, False]
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([6700, 0, 6700], 6750), 0)
        # Session-owned cancelled slot is reused ahead of an unowned empty slot (both below and above SHARED_HEAD_MIN).
        e.claim_slot(0, "s1")
        e.slot_held = [400, 0, 0]
        e.slot_cancelled = [True, False, False]
        self.assertEqual(e.pick_slot([350, 0, 0], 380, "s1"), 0)
        e.slot_held = [7000, 0, 0]
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750, "s1"), 0)
        # Non-cancelled early BSTOP (e.g. stop string or budget wrap-up) must not flag the slot as cancelled.
        e.slot_cancelled = [False, False, False]
        e._hold(0, 400, cancelled=False)
        self.assertFalse(e.slot_cancelled[0])


class SessionAffinity(PickSlot):
    """A session header keeps a conversation in its own slot, so the next turn continues the K/V already there."""

    def test_a_client_can_omit_the_replys_thinking(self):
        e = self.engine(3)
        e.claim_slot(0, "s")
        e.claim_slot(2, "s")
        e._send = lambda line: None
        # The same length can be the latest turn of one slot and a shared system prompt of another.
        e._drain_control = lambda *a, **kw: "PMATCH 1 1216:1400 0:0 1216:7000:turn"
        meet, turns = e._meet(1, born=1)
        self.assertEqual(e.pick_slot(meet, 1250, "s", turns=turns), 2)
        self.assertEqual(e.slot_held, [1400, 0, 7000])
        self.assertEqual(e.pick_slot(meet, 1250, "other", turns=turns), 1)
        self.assertEqual(e.pick_slot(meet, 1250, turns=turns), 1)
        self.assertEqual(e.pick_slot(meet, 1250, "s"), 1)  # a different prompt with only the shared head
        self.assertEqual(e.pick_slot([1216, 0, 0], 1250, "s", turns=turns), 1)  # the slot changed

    def test_the_slot_a_turn_would_have_taken_counts_as_the_sessions(self):
        """(Lapilli) A session kept in its slot by its latest turn leaves the others unowned: one more counts as its own at each such
        turn, so a request without a session is not confined to the last ones."""
        e = self.engine(4)
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s2")
        e.slot_held, e.slot_used = [1700, 1700, 200, 300], [5.0, 6.0, 8.0, 7.0]
        meet = [1500, 0, 0, 0]
        self.assertEqual(e.pick_slot([0] * 4, 300), 3)                                   # a title: the two unowned slots only
        self.assertEqual(e.pick_slot(meet, 1600, "s1", turns={0}), 0)
        # nothing to count when the session would stay there anyway, and nothing for a request without one
        for held, cancelled, session, pin in ((1500, False, "s1", False), (1700, True, "s1", False), (1700, False, "s1", True),
                                              (1700, False, None, False)):
            e.slot_held[0], e.slot_cancelled = held, [cancelled, False, False, False]
            e.claim_spare(0, meet, 1600, session, pin)
            self.assertEqual(e.slot_owner, {0: "s1", 1: "s2"}, (held, cancelled, session, pin))
        e.slot_held[0], e.slot_cancelled = 1700, [False] * 4
        e.claim_spare(0, meet, 1600, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s2", 3: "s1"})                      # the unowned one used longest ago
        e.claim_spare(0, meet, 1600, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s2", 3: "s1", 2: "s1"})
        self.assertEqual(e.pick_slot([0] * 4, 300), 0)                                   # every slot has an owner: any of them
        e.claim_spare(0, meet, 1600, "s1")                                                  # and no other session loses its own
        self.assertEqual(e.slot_owner[1], "s2")

    def test_a_spare_slot_stands_for_what_the_session_would_have_left_behind(self):
        """(Lapilli) The slot a turn would have taken holds nothing of the session, but had the session moved, its conversation as it
        was then would be left in one of the two: what would be read there goes to the spare slot, not over the conversation."""
        e = self.engine(3)
        e.claim_slot(0, "s1")
        e.slot_held, e.slot_used = [1700, 0, 0], [5.0, 0.0, 1.0]
        e.claim_spare(0, [1500, 0, 0], 1600, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s1"})
        self.assertEqual(e.pick_slot([0] * 3, 300, "s1"), 2)            # another conversation of the session: an unowned slot first
        e.claim_slot(2, "s2")
        e.slot_held, e.slot_used = [6000, 211, 300], [5.0, 6.0, 7.0]
        self.assertEqual(e.pick_slot([0] * 3, 300, "s1"), 1)            # then the spare one, though its conversation is the older
        self.assertEqual(e.pick_slot([1200, 0, 0], 1300, "s1"), 1)      # also when the two share a system prompt
        self.assertEqual(e.pick_slot([5000, 0, 0], 5100, "s1"), 0)      # an edited message of that conversation stays in its slot
        e.claim_slot(1, None)                                           # a request without a session ran there: nothing left behind
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s1", 2: "s2"})
        self.assertEqual(e.pick_slot([1200, 0, 0], 1300, "s1"), 0)

    def test_a_move_off_the_sessions_slot_is_logged(self):
        # #2885: a turn that parts from its own slot inside the slot's last reply, with no turn checkpoint there, goes
        # to an empty slot and reads everything again; the server log says so and why.
        e = self.engine(3)
        e.claim_slot(0, "s")
        e._send = lambda line: None
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600 0:0 0:0"
        meet, turns = e._meet(1, born=1)
        self.assertEqual(e.pick_slot(meet, 587182, "s", turns=turns), 1)
        # the engine marks the slot's turn when the prompt keeps the chain's anchor (the user turn's end): it stays
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600:turn 0:0 0:0"
        meet_t, turns_t = e._meet(1, born=1)
        self.assertEqual(e.pick_slot(meet_t, 587182, "s", turns=turns_t), 0)
        self.assertIsNone(e.slot_choice_note(0, meet_t, 587182, "s", turns_t))
        note = e.slot_choice_note(1, meet, 587182, "s", turns)
        self.assertIn("slot 0 holds 584157 of them (585600 held)", note)
        self.assertIn("no turn checkpoint", note)
        self.assertIsNone(e.slot_choice_note(0, meet, 587182, "s", turns))      # its own slot: nothing to say
        e.slot_busy[0] = True
        self.assertIn("it is busy", e.slot_choice_note(1, meet, 587182, "s", turns))
        e.slot_busy[0] = False
        self.assertIsNone(e.slot_choice_note(1, meet, 587182, "t", turns))      # another session's slot: kept by design
        self.assertIsNone(e.slot_choice_note(1, [1000, 0, 0], 1050, "s"))       # a short shared head: no line
        # Another session owning a longer-matching slot must not hide bypassing this session's own matching slot.
        e2 = self.engine(3); e2.claim_slot(0, "other"); e2.claim_slot(1, "s"); e2.slot_held = [600000, 585600, 0]
        masked = e2.slot_choice_note(2, [600000, 584157, 0], 587182, "s", ())
        self.assertIn("slot 1 holds 584157 of them (585600 held)", masked)
        self.assertIn("no turn checkpoint", masked)
        e3 = self.engine(3); e3.claim_slot(0, "other"); e3.slot_held = [600000, 0, 0]
        self.assertIsNone(e3.slot_choice_note(1, [600000, 0, 0], 605000, "s", ()))
        e4 = self.engine(3); e4.claim_slot(0, "other"); e4.slot_held = [600000, 585600, 0]
        self.assertIn("slot 1 holds 584157 of them (585600 held)", e4.slot_choice_note(2, [600000, 584157, 0], 587182, None, ()))

    def test_a_repeated_session_takes_its_own_slot(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [1, 2], [9, 9]])
        e.slot_used = [0.0, 1.0, 2.0]
        # the longest held prefix would be slot 0; the session owns slot 1 and that wins
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 0)
        e.claim_slot(1, "s1")
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 1)
        self.assertEqual(e.slot_owner, {1: "s1"})

    def test_a_prompt_the_sessions_slots_hold_none_of_takes_an_unowned_slot(self):
        """A second conversation of the session (a subagent's) must not overwrite the one its slot holds: with no
        slot of its own holding the start of the prompt, an unowned one is taken first."""
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [7, 8], []])
        e.claim_slot(0, "s1")
        self.assertEqual(self.pick(e, [5, 6, 7], session="s1"), 2)   # no match anywhere: an empty slot
        e.claim_slot(2, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 2: "s1"})
        e.claim_slot(1, "s2")
        self.hold(e, [[1, 2, 3, 4], [7, 8], [3, 4]])
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(self.pick(e, [5, 6, 7], session="s1"), 2)   # nothing unowned: its own least recently used

    def test_another_sessions_slot_is_taken_only_when_no_unowned_one_is_free(self):
        e = self.engine(3)
        self.hold(e, [[], [], []])
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s2")
        # slot 2 is unowned, so a third session gets it rather than evicting anyone
        self.assertEqual(self.pick(e, [7], session="s3"), 2)
        # with no unowned slot free, a session takes another's - the least recently used of them
        e.slot_busy = [True, True, True]
        self.assertIsNone(self.pick(e, [7], session="s3"))
        e.slot_busy = [False, False, True]
        e.slot_used = [5.0, 1.0, 0.0]
        self.assertEqual(self.pick(e, [7], session="s3"), 1)   # slot 1 is the least recently used of {0, 1}
        e.claim_slot(1, "s3")
        # s2 lost its slot and s3 owns it now; one slot, one owner
        self.assertNotIn("s2", set(e.slot_owner.values()))
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s3"})

    def test_a_session_keeps_every_slot_its_conversations_took(self):
        """A session may run several conversations at once (parallel agents, a retry): each keeps its slot, so the
        second one does not free the first (whose K/V the next turn of that conversation continues)."""
        e = self.engine(3)
        e.claim_slot(0, "s1")
        e.claim_slot(2, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 2: "s1"})

    def test_a_sessions_own_slots_are_picked_by_the_held_prefix(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [1, 2], []])
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s1")
        e.claim_slot(2, "s2")
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 0)   # the slot holding the longer start
        self.assertEqual(self.pick(e, [1, 2, 9], session="s1"), 1)
        e.slot_used = [5.0, 1.0, 0.0]
        self.assertEqual(self.pick(e, [7, 8], session="s1"), 2)            # no match: the empty slot
        self.hold(e, [[1, 2, 3, 4], [1, 2], [9]])
        self.assertEqual(self.pick(e, [7, 8], session="s1"), 1)            # all occupied: its least recently used

    def test_no_session_behaves_exactly_as_before(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3], [], [1, 2, 3, 4, 5]])
        e.slot_used = [5.0, 0.0, 9.0]
        before = [self.pick(e, p) for p in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 9], [7, 8], [1, 2, 3])]
        e.claim_slot(0, None)            # a claim with no session is a no-op
        self.assertEqual(e.slot_owner, {})
        after = [self.pick(e, p, None) for p in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 9], [7, 8], [1, 2, 3])]
        self.assertEqual(before, after)

    def test_empty_owned_slot_is_reused_when_prompt_cache_is_off(self):
        """With prompt-cache=0 (slot_held == 0), a session's free empty slot is reused instead of drifting."""
        e = self.engine(3)
        self.hold(e, [[], [], []])
        e.claim_slot(0, "s1")
        self.assertEqual(self.pick(e, [1, 2, 3], session="s1"), 0)
        self.assertEqual(e.slot_owner, {0: "s1"})
        # When slot 0 holds a non-matching cached conversation, s1 still takes an unowned slot instead of clobbering it.
        self.hold(e, [[9, 8, 7], [], []])
        self.assertEqual(self.pick(e, [1, 2, 3], session="s1"), 1)


class SlotHint(unittest.TestCase):
    """Where a request's next pass goes: the slot its last pass ended in (`pick_slot`'s `prefer`, `slot_hint`)."""
    engine = PickSlot.engine

    def test_a_wrap_up_pass_returns_to_the_slot_its_last_pass_ended_in(self):
        # Four conversations idle in four slots, each holding 117 tokens; the next pass of each keeps only 98 of them
        # (the last pass ran on past what the next prompt keeps), so no slot looks like a continuation of its prompt.
        def run(hinted):
            e = self.engine(4)
            e.gen = 1
            e.slot_held = [117] * 4
            e.slot_used = [1.0, 2.0, 3.0, 4.0]
            stamps = [{} for _ in range(4)]
            for i in range(4):
                e.stamp_slot(stamps[i], i)
            where = {i: i for i in range(4)}            # the slot each conversation's cache sits in
            now, misses = 10.0, 0
            for i in (3, 0, 2, 1):                      # the order the wrap-up passes arrive in
                meet = [98 if where.get(i) == b else 0 for b in range(4)]
                slot = e.pick_slot(meet, 110, prefer=e.slot_hint(stamps[i]) if hinted else None)
                if where.get(i) != slot:                # read again from the start, over whatever the slot held
                    misses += 1
                    for j in [j for j, b in where.items() if b == slot]:
                        del where[j]
                    where[i] = slot
                now += 1.0
                e._hold(slot, 110)
                e.slot_used[slot] = now
            return misses
        self.assertGreaterEqual(run(False), 2)          # each miss wipes a conversation whose pass has not come yet
        self.assertEqual(run(True), 0)

    def test_the_preferred_slot_only_where_it_is_the_requests_to_take(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 5.0, 9.0]
        meet = [0, 0, 90]                               # slot 2 keeps 90 of its 100 tokens: not a continuation
        self.assertEqual(e.pick_slot(meet, 110), 0)     # without the hint the least recently used slot goes
        self.assertEqual(e.pick_slot(meet, 110, prefer=2), 2)
        self.assertEqual(e.pick_slot([0, 0, 0], 110, prefer=2), 0)          # it covers nothing of the prompt
        self.assertEqual(e.pick_slot(meet, 110, prefer=None), 0)
        e.slot_busy[2] = True
        self.assertEqual(e.pick_slot(meet, 110, prefer=2), 0)               # busy: never waited for
        e.slot_busy[2] = False
        # ownership: the session's own or an unowned slot; another session's is not taken, even with no session
        self.assertEqual(e.pick_slot(meet, 110, "s", prefer=2), 2)
        e.claim_slot(2, "s")
        self.assertEqual(e.pick_slot(meet, 110, "s", prefer=2), 2)
        self.assertEqual(e.pick_slot(meet, 110, "t", prefer=2), 0)
        self.assertEqual(e.pick_slot(meet, 110, None, prefer=2), 0)
        e.slot_owner.clear()
        self.assertEqual(e.pick_slot(meet, 110, None, prefer=2), 2)

    def test_the_preferred_slot_does_not_outrank_a_better_prefix(self):
        e = self.engine(3)
        e.slot_held = [100, 117, 100]
        e.slot_used = [5.0, 0.0, 9.0]
        # slot 0's conversation is continued whole (100 of 100 kept); slot 1 is the hint, keeping 98 of its 117
        self.assertEqual(e.pick_slot([100, 98, 0], 150, prefer=1), 0)
        # a long start shared with another slot ranks above the hint too
        e.slot_held = [4000, 117, 0]
        self.assertEqual(e.pick_slot([1500, 98, 0], 1600, prefer=1), 0)
        # the session's own slot with the hint wins over an unowned slot that holds nothing of the prompt
        e.slot_held = [0, 117, 0]
        e.claim_slot(1, "s")
        self.assertEqual(e.pick_slot([0, 98, 0], 110, "s", prefer=1), 1)

    def test_a_short_match_on_the_preferred_own_slot_does_not_outrank_an_unowned_start(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 1.0, 2.0]
        e.claim_slot(0, "s")
        meet = [1, 100, 0]                              # the hint matches one token; unowned slot 1 is continued whole
        self.assertEqual(e.pick_slot(meet, 150, "s"), 1)
        self.assertEqual(e.pick_slot(meet, 150, "s", prefer=0), 1)
        e.slot_held = [100, 4000, 100]                  # a long start shared with an unowned slot ranks above it too
        self.assertEqual(e.pick_slot([1, 1500, 0], 1600, "s", prefer=0), 1)
        e.slot_held = [117, 117, 100]
        self.assertEqual(e.pick_slot([98, 98, 0], 110, "s", prefer=0), 0)   # a tie goes to the hint
        self.assertEqual(e.pick_slot([1, 0, 0], 150, "s", prefer=0), 0)     # no unowned slot holds a start: it stands in
        self.assertEqual(e.pick_slot([0, 0, 0], 150, "s", prefer=0), 1)     # it covers nothing: the least recently used
        e.slot_held = [100, 100, 100]
        self.assertEqual(e.pick_slot([100, 0, 0], 150, "s", prefer=0), 0)   # continued whole: no hint needed

    def test_a_pinned_session_keeps_its_own_slot_whatever_the_hint(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 5.0, 9.0]
        e.claim_slot(0, "s")
        self.assertEqual(e.pick_slot([0, 0, 90], 110, "s", pin_session=True, prefer=2), 0)
        e.slot_busy[0] = True                           # its own slot is busy: waits, whatever the hint
        self.assertIsNone(e.pick_slot([0, 0, 90], 110, "s", pin_session=True, prefer=2))

    def test_a_slot_hint_ends_when_the_slot_is_used_or_the_engine_restarts(self):
        e = self.engine(2)
        e.gen = 1
        stamps = {}
        e.stamp_slot(stamps, 1)
        self.assertEqual(stamps, {"last_slot": (1, 1, 0)})
        self.assertEqual(e.slot_hint(stamps), 1)
        self.assertIsNone(e.slot_hint({}))
        self.assertIsNone(e.slot_hint(None))
        e._hold(1, 5)                               # another request held the slot since
        self.assertIsNone(e.slot_hint(stamps))
        e.stamp_slot(stamps, 1)
        e.slot_busy[1] = True
        self.assertIsNone(e.slot_hint(stamps))
        e.slot_busy[1] = False
        self.assertEqual(e.slot_hint(stamps), 1)
        e.gen = 2                                   # the engine restarted
        self.assertIsNone(e.slot_hint(stamps))
        e.gen = 1
        e.slot_epoch, e.slot_busy = [0], [False]    # and came back with fewer slots: the stamp's index is out of range
        self.assertIsNone(e.slot_hint(stamps))

    def test_a_slot_hint_is_the_requests_own(self):
        e = self.engine(3)
        e.gen = 1
        first, second = {}, {}
        e.stamp_slot(first, 1)
        e.stamp_slot(None, 0)                       # an engine call without stamps records nothing
        self.assertEqual(e.slot_hint(first), 1)
        self.assertIsNone(e.slot_hint(second))      # an unrelated request has no hint
        self.assertEqual(second, {})
        e.slot_held = [100, 100, 100]
        e.slot_used = [9.0, 5.0, 0.0]
        meet = [0, 90, 0]                           # the unrelated prompt shares 90 tokens with slot 1's conversation
        self.assertEqual(e.pick_slot(meet, 110, prefer=e.slot_hint(second)), 2)   # still the least recently used
        self.assertEqual(e.pick_slot(meet, 110, prefer=e.slot_hint(first)), 1)

    def test_another_sessions_empty_slot_before_displacing_an_idle_conversation(self):
        e = self.engine(4)
        for b, owner in enumerate(("old", "old", "live", "live")):
            e.claim_slot(b, owner)
        e.slot_busy[3] = True
        e.slot_held = [0, 0, 200000, 150000]
        e.slot_used = [2, 1, 3, 4]
        meet = [0, 0, 7000, 7000]
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 1)
        self.assertEqual(e.slot_owner[1], "old")
        self.assertEqual(e.pick_slot(meet, 30000, "live", prefer=2), 2)
        self.assertEqual(e.pick_slot([0, 0, 200000, 0], 200100, "live"), 2)
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 0)
        e.slot_held[0] = 16000
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 2)
        e.slot_busy[3] = False
        e.slot_held[0] = e.slot_held[3] = 0
        self.assertEqual(e.pick_slot([0, 0, 7000, 0], 30000, "live"), 3)


if __name__ == "__main__":
    unittest.main()
