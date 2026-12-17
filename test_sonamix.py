import unittest
import torch
from sonamix import make_split, Plug, ANSWER

class Tests(unittest.TestCase):
    def test_split(self):
        a, b = make_split("train", 96, 12), make_split("test", 96, 12)
        self.assertEqual(a, make_split("train", 96, 12))
        self.assertEqual(len(a), 96)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(sum(y for _, _, y in b), 48)
        for pair in range(0, len(b), 2):
            self.assertEqual(b[pair][1], b[pair+1][1])
            self.assertNotEqual(b[pair][0][0], b[pair+1][0][0])
            self.assertEqual({b[pair][2], b[pair+1][2]}, {0, 1})

    def test_controlled_templates(self):
        tr = make_split("train", 192, 11, True)
        target = make_split("target", 64, 221, True)
        test = make_split("test", 96, 321, True)
        cues = [{events[0] for events, _, _ in rows} for rows in (tr, target, test)]
        self.assertFalse(cues[0] & cues[1] or cues[0] & cues[2] or cues[1] & cues[2])
        for events, _, label in test:
            self.assertTrue(events[0].endswith(ANSWER[label]))
        with self.assertRaises(ValueError):
            make_split("test", 7, 12)

    def test_fresh_state_and_frozen_copy(self):
        torch.manual_seed(1)
        a, b = Plug(32), Plug(47)
        b.transfer_from(a.core.state_dict())
        self.assertTrue(all(not p.requires_grad for p in b.core.parameters()))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.core.parameters(), b.core.parameters())))
        self.assertTrue(b.read.weight.requires_grad and b.write.weight.requires_grad)
        seq = torch.randn(3, 4, 47)
        first = b(seq)
        b(torch.randn_like(seq))
        self.assertTrue(torch.equal(first, b(seq)))
        self.assertEqual(first.shape, (3,47))

if __name__ == "__main__":
    unittest.main()

