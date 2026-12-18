"""Run from Source Code after ingestion with python -m unittest ai.test_copilot."""
import os
import tempfile
import unittest
from unittest.mock import patch

from flask import Flask

from . import agent


class CopilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        with patch("flask.Flask", lambda name: Flask(name, instance_path=temp.name)):
            import app
        cls.web = app
        app.app.testing = True
        with app.app.app_context():
            assert app.db.engine.url.database.startswith(temp.name + os.sep)
            app.db.create_all()
        cls.client = app.app.test_client()

    def login(self, name):
        credentials = dict(username=name, password="for-tests-only")
        self.client.post("/register", data=dict(**credentials, email=name+"@example.org",
                                                role="employee", full_name=name, department="IT"))
        response = self.client.post("/login", data=credentials)
        self.assertTrue(response.location.endswith("/dashboard"))

    @patch.dict(os.environ, OPENAI_API_KEY="")
    def test_flow(self):
        client = self.client
        payload = dict(prediction_id=1, question="Estimate Breakdown")
        self.assertEqual(client.post("/ask", json=payload).status_code, 302)
        self.login("owner")
        page = client.post("/predict", data=dict(
            project_name="Private name", project_size=834, app_type="AI/ML Platform",
            team_experience="Expert", technology="Go/Angular", complexity="High"))
        self.assertIn(b"AI Copilot", page.data)
        self.assertIn(b"prediction_id: 1", page.data)
        self.assertEqual(client.post("/ask", json={}).status_code, 400)
        summary = client.post("/ask", json=payload).json["answer"]
        self.assertEqual(summary.count("project-"), 3)
        self.assertIn("project-1 ·", summary)
        payload["question"] = "What if I switch to low complexity?"
        with patch.object(self.web.ml_predictor, "predict",
                          wraps=self.web.ml_predictor.predict) as predict:
            self.assertIn("What-if", client.post("/ask", json=payload).json["answer"])
            predict.assert_called_once_with(834, "AI/ML Platform", "Expert", "Go/Angular", "Low")
        payload["question"] = "What if I change the team size to 8?"
        self.assertIn("8 people", client.post("/ask", json=payload).json["answer"])
        with patch.dict(os.environ, OPENAI_API_KEY="mock"), patch("openai.OpenAI") as api:
            create = api.return_value.responses.create
            create.return_value.output_text = "Comparison"
            payload["question"] = "Why is the cost so high?"
            self.assertEqual(client.post("/ask", json=payload).json["answer"], "Comparison")
            sent = create.call_args.kwargs["input"]
            self.assertEqual(sent.count("project-"), 3)
            self.assertNotIn("Private name", sent)
        with self.web.app.app_context():
            self.assertEqual(self.web.ProjectPrediction.query.one().complexity, "High")
        client.get("/logout")
        self.login("other")
        self.assertEqual(client.post("/ask", json=payload).status_code, 404)

    def test_scenario_inputs(self):
        choices = {"Complexity": ["Low", "High", "Very High"]}
        self.assertEqual(agent.scenario_changes("change complexity to very high", choices),
                         {"Complexity": "Very High"})
        self.assertEqual(agent.scenario_changes("what if the cost is high?", choices), {})
        self.assertEqual(agent.scenario_changes("change project size to 500", choices),
                         {"Project Size": 500})

    def test_deadline(self):
        estimates = {"Estimated Time (Mo)": {"Random Forest": "Long (41-60 mo)"}}
        risks = agent.analyze_risks({"Complexity": "High", "Team Experience": "Junior"},
                                    estimates, months=6)
        self.assertIn("Tight deadline", " ".join(risks))
