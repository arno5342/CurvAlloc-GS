import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from utils.geometry_adaptive import GeometryConfig, GeometryState, update_geometry


class CompactGeometryTests(unittest.TestCase):
    def fixture(self):
        anchors = torch.randn(16, 3)
        state = GeometryState(GeometryConfig(enabled=True), anchors, 10)
        for value in state.data.values():
            if value.dtype == torch.bool:
                value[:] = True
            else:
                value.uniform_()
        state.data['views'][:] = 4
        state.data['bounds'][..., 0] = -.05
        state.data['bounds'][..., 1] = .05
        state.data['normal'][:] = torch.tensor([0., 0., 1.])
        return anchors, state

    def test_exact_generation_and_smaller_file(self):
        anchors, full = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            raw, small = Path(tmp)/'raw.pt', Path(tmp)/'small.pt'
            full.save(raw, anchors)
            torch.save(full.inference_payload(anchors), small)
            compact = GeometryState.load(small, anchors, 10)
            self.assertLess(small.stat().st_size, raw.stat().st_size)
        for _ in range(5):
            visible = torch.rand(16) > .2
            opacity, offsets = torch.randn(int(visible.sum()), 10), torch.randn(int(visible.sum()), 10, 3)
            for a, b in zip(full.generation(opacity, offsets, visible), compact.generation(opacity, offsets, visible)):
                self.assertTrue(torch.equal(a, b))
        self.assertEqual(set(compact.data), set(GeometryState.inference_fields))

    def test_alignment_and_training_are_guarded(self):
        anchors, full = self.fixture()
        payload = full.inference_payload(anchors)
        with self.assertRaises(ValueError):
            GeometryState.from_payload(payload, anchors.flip(0), 10)
        compact = GeometryState.from_payload(payload, anchors, 10)
        for action in (lambda: compact.grow(1), lambda: compact.prune(torch.ones(16, dtype=torch.bool)),
                       lambda: compact.payload(anchors),
                       lambda: update_geometry(SimpleNamespace(gaussians=SimpleNamespace(geometry=compact)), None, None, 1, None, None)):
            with self.assertRaisesRegex(ValueError, 'inference-only|training checkpoint'):
                action()
        self.assertFalse(GeometryState.from_payload(full.payload(anchors), anchors, 10).inference_only)


if __name__ == '__main__':
    unittest.main()
