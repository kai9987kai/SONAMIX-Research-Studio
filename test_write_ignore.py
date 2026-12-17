import unittest

import torch

from write_ignore import KEYS, Memory, explicit_memory, extend_episodes, make_episodes


class WriteIgnoreTests(unittest.TestCase):
    def test_paired_latest_write_and_matched_stress(self):
        train = make_episodes("train", 12, 7)
        heldout = make_episodes("heldout", 12, 17)
        stress = extend_episodes(heldout, 37)
        self.assertEqual(stress, extend_episodes(heldout, 37))
        self.assertFalse({e.text for row in train for e in row.events}
                         & {e.text for row in stress for e in row.events})
        for i in range(0, len(heldout), 2):
            left, right = heldout[i:i + 2]
            self.assertEqual((left.key, left.query), (right.key, right.query))
            changes = [j for j, events in enumerate(zip(left.events, right.events))
                       if events[0] != events[1]]
            self.assertEqual(len(changes), 1)
            latest = max(j for j, e in enumerate(left.events) if e.key == left.key and e.signed)
            self.assertEqual(changes[0], latest)
            short = len(left.events)
            self.assertEqual(stress[i].events[:short], left.events)
            self.assertEqual(stress[i].events[short:], stress[i + 1].events[short:])
            self.assertTrue(all(e.key != left.key or not e.signed for e in stress[i].events[short:]))
        labels = torch.tensor([row.value for row in stress])
        self.assertTrue(torch.equal(explicit_memory(stress), labels))
        self.assertEqual(int((explicit_memory(stress, ignore_drafts=False) == labels).sum()), len(stress) // 2)

    def test_drafts_and_other_addresses_leave_slot_intact(self):
        model = Memory(6, "selective").eval()
        original = torch.tensor([[1.0, 2.0, 3.0]])
        features = torch.zeros((1, 8))
        middle = torch.tensor([[0.0, 2.0, 0.0]])
        value = torch.tensor([-6.0])
        draft = features, middle, torch.tensor([-1.0]), value
        signed = features, middle, torch.tensor([1.0]), value
        self.assertTrue(torch.equal(model.step(draft, original), original))
        expected = torch.tensor([[1.0, -6.0, 3.0]])
        self.assertTrue(torch.equal(model.step(signed, original), expected))
        self.assertTrue(torch.equal(model.step(draft, original, force_write=True), expected))
        self.assertEqual(original.tolist(), [[1.0, 2.0, 3.0]])

    def test_streaming_parity_and_episode_reset(self):
        gen = torch.Generator().manual_seed(31)
        events = torch.randn((2, 5, 6), generator=gen)
        addresses = torch.tensor([0, len(KEYS) - 1])
        for arm in ("selective", "always_write", "gru"):
            with self.subTest(arm=arm), torch.no_grad():
                model = Memory(6, arm).eval()
                expected, _ = model(events, addresses)
                state = None
                for frame in events.unbind(1):
                    state = model.step(model.decode(frame), state)
                torch.testing.assert_close(model.recall(state, addresses), expected)
                model(events.flip(1), addresses)
                repeated, _ = model(events, addresses)
                self.assertTrue(torch.equal(expected, repeated))


if __name__ == "__main__":
    unittest.main()
