import unittest
from unittest.mock import patch

from refund_agent.agent import run_agent
from app import compare_runs, create_app


def named(run, name):
    return [span for span in run["spans"] if span["name"] == name]


class ApproveModelStub:
    name = "test-model"

    def __init__(self, _order_id=None):
        pass

    def __call__(self, observations, _trace_fields):
        if "lookup_order" not in observations:
            return "lookup_order", {}
        if "lookup_policy" not in observations:
            return "lookup_policy", {}
        return "recommend", {"recommendation": "approve"}


class AgentScenarios(unittest.TestCase):
    def test_completed_baseline_run_can_fail_evaluation(self):
        run = run_agent("outside-window", "baseline", ApproveModelStub())
        self.assertEqual(run["execution_status"], "completed")
        self.assertEqual(run["task_outcome"], "incorrect")
        self.assertEqual(run["recommendation"], "approve")
        self.assertEqual(run["evaluation"], {"expected": "deny", "passed": False})
        self.assertEqual(named(run, "lookup_order")[0]["attributes"]["age_days"], 45)
        self.assertEqual(named(run, "lookup_policy")[0]["attributes"]["window_days"], 30)
        self.assertEqual(run["spans"][0]["status"], "ok")

    def test_validation_corrects_the_recommendation(self):
        run = run_agent("outside-window", "fixed", ApproveModelStub())
        self.assertEqual(run["model_recommendation"], "approve")
        self.assertEqual(run["recommendation"], "deny")
        self.assertEqual(run["task_outcome"], "correct")
        self.assertTrue(run["evaluation"]["passed"])
        self.assertTrue(named(run, "validate_eligibility")[0]["attributes"]["overrode_proposal"])

    def test_eligible_order_remains_eligible(self):
        for profile in ("baseline", "fixed"):
            with self.subTest(profile=profile):
                run = run_agent("eligible", profile, ApproveModelStub())
                self.assertEqual(run["recommendation"], "approve")
                self.assertTrue(run["evaluation"]["passed"])

    def test_inclusive_cutoff(self):
        for scenario, expected in (("at-cutoff", "approve"), ("just-outside", "deny")):
            with self.subTest(scenario=scenario):
                self.assertEqual(run_agent(scenario, "fixed", ApproveModelStub())["recommendation"], expected)

    def test_transient_timeout_baseline_defers(self):
        run = run_agent("transient-timeout", "baseline", ApproveModelStub())
        self.assertEqual(run["execution_status"], "failed")
        self.assertEqual(run["stop_reason"], "policy_timeout")
        self.assertEqual(run["recommendation"], "review")
        self.assertIsNone(run["model_recommendation"])
        self.assertFalse(run["evaluation"]["passed"])
        self.assertEqual(len(named(run, "lookup_policy")), 1)
        self.assertFalse(named(run, "retry_backoff"))

    def test_transient_timeout_recovers_with_one_retry(self):
        run = run_agent("transient-timeout", "fixed", ApproveModelStub())
        attempts = named(run, "lookup_policy")
        self.assertEqual([span["status"] for span in attempts], ["error", "ok"])
        self.assertEqual([span["attributes"]["attempt"] for span in attempts], [1, 2])
        self.assertEqual(attempts[0]["attributes"]["error_type"], "TimeoutError")
        self.assertEqual(len(named(run, "retry_backoff")), 1)
        self.assertEqual(run["execution_status"], "completed")
        self.assertEqual(run["recommendation"], "approve")
        self.assertTrue(run["evaluation"]["passed"])

    def test_persistent_timeout_stops_at_two_attempts(self):
        run = run_agent("persistent-timeout", "fixed", ApproveModelStub())
        self.assertEqual([span["status"] for span in named(run, "lookup_policy")], ["error", "error"])
        self.assertEqual(run["execution_status"], "failed")
        self.assertEqual(run["stop_reason"], "policy_timeout")
        self.assertEqual(run["task_outcome"], "deferred")
        self.assertEqual(run["recommendation"], "review")
        self.assertTrue(run["evaluation"]["passed"])
        self.assertFalse(named(run, "validate_eligibility"))

    def test_run_reports_policy_version_and_retry_count(self):
        expected = {
            ("transient-timeout", "baseline"): (None, 1, 0),
            ("transient-timeout", "fixed"): ("refund-policy-v1", 2, 1),
            ("persistent-timeout", "fixed"): (None, 2, 1),
            ("eligible", "baseline"): ("refund-policy-v1", 1, 0),
            ("eligible", "fixed"): ("refund-policy-v1", 1, 0),
        }
        for (scenario, profile), (version, attempts, retries) in expected.items():
            with self.subTest(scenario=scenario, profile=profile):
                run = run_agent(scenario, profile, ApproveModelStub())
                self.assertEqual(
                    (run["policy_version"], run["policy_attempts"], run["retry_count"]),
                    (version, attempts, retries),
                )
                root = run["spans"][0]["attributes"]
                self.assertEqual(root["retry_count"], retries)
                self.assertEqual(root["policy_version"], version)

    def test_retry3_recovers_from_two_timeouts_with_doubling_backoff(self):
        run = run_agent("persistent-timeout", "retry3", ApproveModelStub())
        self.assertEqual([s["status"] for s in named(run, "lookup_policy")], ["error", "error", "ok"])
        self.assertEqual([s["attributes"]["delay_ms"] for s in named(run, "retry_backoff")], [25.0, 50.0])
        self.assertEqual((run["retry_count"], run["policy_version"]), (2, "refund-policy-v1"))
        self.assertEqual(run["execution_status"], "completed")
        # The scenario expects "review" (written for 2 attempts), so evaluation flags the change.
        self.assertFalse(run["evaluation"]["passed"])

    def test_retry3_does_not_validate_proposals(self):
        run = run_agent("outside-window", "retry3", ApproveModelStub())
        self.assertEqual(run["recommendation"], "approve")
        self.assertFalse(named(run, "validate_eligibility"))

    def test_retry3_transient_timeout_and_gives_up_after_three(self):
        self.assertTrue(run_agent("transient-timeout", "retry3", ApproveModelStub())["evaluation"]["passed"])
        from refund_agent import agent
        agent.SCENARIOS["_always"] = agent.Scenario(199, 10, 99, "review")
        try:
            run = run_agent("_always", "retry3", ApproveModelStub())
        finally:
            del agent.SCENARIOS["_always"]
        self.assertEqual(len(named(run, "lookup_policy")), 3)
        self.assertEqual((run["stop_reason"], run["recommendation"]), ("policy_timeout", "review"))

    def test_trace_connects_tool_attempts_to_their_parent(self):
        run = run_agent("transient-timeout", "fixed", ApproveModelStub())
        spans = run["spans"]
        self.assertIsNone(spans[0]["parent_id"])
        self.assertEqual(len({span["id"] for span in spans}), len(spans))
        self.assertNotEqual(run["trace_id"], run_agent("transient-timeout", "fixed", ApproveModelStub())["trace_id"])
        for span in spans[1:]:
            self.assertIn(span["parent_id"], {item["id"] for item in spans})
            self.assertGreaterEqual(span["duration_ms"], 0)
        parent = named(run, "policy_lookup")[0]["id"]
        self.assertTrue(all(span["parent_id"] == parent for span in named(run, "lookup_policy")))
        self.assertEqual(named(run, "retry_backoff")[0]["parent_id"], parent)


class GradioWorkshop(unittest.TestCase):
    def test_app_constructs(self):
        app = create_app()
        self.assertEqual(app.title, "Refund Agent Workshop")
        model = next(c["props"] for c in app.config["components"] if c["props"].get("label") == "Model")
        self.assertEqual(model["value"], "ollama")
        self.assertEqual([choice[1] for choice in model["choices"]], ["ollama", "openai"])

    @patch.dict("app.MODELS", {"ollama": ApproveModelStub})
    def test_compare_callback_exposes_both_recommendations(self):
        heading, before_summary, before_spans, before, _mine_summary, _mine_spans, _mine, after_summary, after_spans, after = compare_runs(
            "Can I get a refund for order 104?"
        )
        self.assertIn("Order #104", heading)
        self.assertIn("Evaluation:** Fail", before_summary)
        self.assertIn("Evaluation:** Pass", after_summary)
        self.assertEqual((before["recommendation"], after["recommendation"]), ("approve", "deny"))
        self.assertIn("validate_eligibility", after_spans)
        self.assertNotIn("validate_eligibility", before_spans)

    def test_invalid_request_clears_previous_comparison(self):
        for question in ("", "Order 999", "Compare orders 104 and 105"):
            with self.subTest(question=question):
                message, *outputs = compare_runs(question)
                self.assertIn("Enter one sample order number", message)
                self.assertEqual(outputs, ["", "", None] * 3)


if __name__ == "__main__":
    unittest.main()
