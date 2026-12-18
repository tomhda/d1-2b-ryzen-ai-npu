"""Host-only checks for Windows benchmark accounting and workload validation."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools.measure_energy import validate_power
from tools import measure_fastflow_energy as energy


class PowerTests(unittest.TestCase):
    def test_idle_can_have_zero_npu_power(self):
        validate_power({"System": 12, "NPU": 0}, active=False)
        with self.assertRaises(RuntimeError):
            validate_power({"System": 12, "NPU": 0}, active=True)

    def test_reject_frozen_and_invalid_readings(self):
        for active in (False, True):
            with self.assertRaises(RuntimeError):
                validate_power({"System": 0, "NPU": 0}, active=active)
            for bad in (-1, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    validate_power({"System": 12, "NPU": bad}, active=active)


class FastFlowEnergyTests(unittest.TestCase):
    def setUp(self):
        self.jobs = dict(energy.cases())
        self.model = SimpleNamespace(
            last_timing={"packed_tokens": [123], "question_counts": [3], "vision_cached": False},
            decide=Mock(return_value={"test": 0.75}),
        )
        self.meter = Mock()
        self.meter.finish.return_value = (10, {"System": 40, "NPU": 1.5})

    def run_text(self):
        return energy.run_case(self.model, self.meter, 123, self.jobs[123], {"test": 0.75}, 200)

    def test_window_energy_per_request_excludes_warmups(self):
        result = self.run_text()
        self.meter.finish.assert_called_once_with(active=True)
        self.assertEqual(self.model.decide.call_count, 248)
        self.assertEqual(len(result["samples_ms"]), 200)
        self.assertEqual(result["joules_per_request"], {"System": 2, "NPU": 0.075})

    def test_wrong_input_cached_image_or_changed_probability(self):
        for key, value in (("packed_tokens", [124]), ("question_counts", [4]),
                           ("vision_cached", True)):
            with patch.dict(self.model.last_timing, {key: value}), self.assertRaises(RuntimeError):
                self.run_text()
        self.model.decide.return_value = {"test": 0.74}
        with self.assertRaises(RuntimeError):
            self.run_text()

    def test_short_only_skips_vision(self):
        jobs, answers, _ = energy.prepare(self.model, short_only=True)
        self.assertEqual(list(jobs), [123])
        self.assertEqual(list(answers), [123])

    def test_reverse_and_check_mode(self):
        prepared = (self.jobs, dict.fromkeys(self.jobs), "digest")
        with (patch.object(energy, "PowerMeter") as ctor, patch.object(energy, "sleep"),
              patch.object(energy, "check_ac"), patch.object(energy, "power_mode") as mode,
              patch.object(energy, "run_case") as run):
            ctor.return_value.__enter__.return_value = self.meter
            mode.return_value = "Default"
            energy.measure(self.model, prepared, reverse=True)
            self.assertEqual([call.args[2] for call in run.call_args_list], [431, 123])
            mode.side_effect = ["Default", "Turbo"]
            with self.assertRaisesRegex(RuntimeError, "mode changed"):
                energy.measure(self.model, prepared)


if __name__ == "__main__":
    unittest.main()
