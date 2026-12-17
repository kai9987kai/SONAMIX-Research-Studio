import unittest

import torch
from torch.nn import functional as F

from studio import InputError, Studio, memory_frames
from write_ignore import Episode, KEYS, Memory, parse_record, render


class RecordFeatures:
    @staticmethod
    def feature(text):
        key, signed, value = parse_record(text)
        return torch.tensor([key, 2 * int(signed) - 1, 2 * value - 1], dtype=torch.float32)


class KnownDecoder(Memory):
    def decode(self, events):
        key, gate, value = events.unbind(-1)
        return events, F.one_hot(key.long(), len(KEYS)).float(), gate, value


class StudioTests(unittest.TestCase):
    def test_omission_holds_state_and_uses_original_step_index(self):
        host = RecordFeatures()
        model = KnownDecoder(3, "selective").eval()
        events = tuple(render("heldout", 0, 1, signed, value)
                       for signed, value in ((True, 0), (True, 1), (False, 0)))
        episode = Episode(events, 1, "Which way?", 1)
        full, baseline = memory_frames(host, model, episode)
        forced, ablated = memory_frames(host, model, episode, force_write=True)
        skipped, changed = memory_frames(host, model, episode, skip=2)
        self.assertEqual([baseline, ablated, changed], [1, 0, 0])
        self.assertEqual([row["action"] for row in skipped], ["write", "skip", "ignore"])
        self.assertEqual(skipped[1]["slots"], skipped[0]["slots"])
        self.assertEqual(skipped[2]["slots"], skipped[0]["slots"])
        self.assertEqual(full[2]["slots"], full[1]["slots"])
        self.assertNotEqual(forced[2]["slots"], forced[1]["slots"])

    def test_pair_preview_matches_saved_receipt_and_validates_selection(self):
        studio = Studio(None)
        selection = {"host": "smol", "split": "stress", "seed": "7", "pair": "5"}
        info = studio.pair_info(*studio.select_pair(selection))
        self.assertEqual(info["saved"]["selective"], ["left", "right"])
        self.assertEqual(info["saved"]["forced"], ["right", "right"])
        left, right = info["episodes"]
        changed = [i for i, pair in enumerate(zip(left["events"], right["events"]), 1)
                   if pair[0] != pair[1]]
        self.assertEqual(changed, [info["change_step"]])
        for key, value in (("pair", False), ("pair", 49), ("seed", 1), ("host", ["smol"])):
            with self.subTest(key=key, value=value), self.assertRaises(InputError):
                studio.select_pair({**selection, key: value})


if __name__ == "__main__":
    unittest.main()
