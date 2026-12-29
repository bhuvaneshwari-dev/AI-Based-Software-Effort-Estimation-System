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
        app.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False, AI_ENABLED=True)
        with app.app.app_context():
            assert app.db.engine.url.database.startswith(temp.name + os.sep)
            app.db.create_all()
        cls.client = app.app.test_client()

    def login(self, name):
        credentials = dict(username=name, password="for-tests-only")
        self.client.post("/register", data=dict(**credentials, email=name+"@example.org",
                                                confirm_password=credentials["password"], role="employee", full_name=name, department="IT"))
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
            self.assertIn("Comparison", client.post("/ask", json=payload).json["answer"])
            sent = create.call_args.kwargs["input"]
            self.assertEqual(sent.count("project-"), 3)
            self.assertNotIn("Private name", sent)
        with self.web.app.app_context():
            self.assertEqual(self.web.ProjectPrediction.query.one().complexity, "High")
        client.get("/logout")
        self.login("other")
        self.assertEqual(client.post("/ask", json=payload).status_code, 404)

    def test_open_month_boundary(self):
        estimates = {"Estimated Time (Mo)": {"Random Forest": "Medium (>20-40 mo)"}}
        project = {"Complexity": "Low", "Team Experience": "Expert"}
        self.assertIn("below", agent.analyze_risks(project, estimates, months=20)[0])
        self.assertIn("within", agent.analyze_risks(project, estimates, months=21)[0])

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

    def test_task_flow(self):
        web = self.web
        manager = web.app.test_cli_runner().invoke(
            args=["create-manager", "lead", "lead@example.org"],
            input="only-for-test-123\nonly-for-test-123\n")
        self.assertEqual(manager.exit_code, 0, manager.output)
        self.client.get("/logout")
        self.login("developer")
        with web.app.app_context():
            employee = web.User.query.filter_by(username="developer").one().id
        self.client.get("/logout")
        self.client.post("/login", data=dict(username="lead", password="only-for-test-123"))
        form = dict(project_name="Private banking", project_size=400, app_type="FinTech",
                    team_experience="Expert", technology="Java/Spring", complexity="High",
                    assigned_to=employee, priority="Medium", deadline="2025-01-01")
        self.assertEqual(self.client.post("/create_task", data=form).status_code, 302)
        for url in ["/tasks", "/ai/assistant", "/dashboard", "/analytics", "/view_reports/1"]:
            self.assertEqual(self.client.get(url).status_code, 200)
        self.client.get("/logout")
        self.client.post("/login", data=dict(username="developer", password="for-tests-only"))
        for url in ["/tasks", "/dashboard", "/profile", "/predict"]:
            self.assertEqual(self.client.get(url).status_code, 200)
        report = dict(progress=45, hours_spent=3, report_text="Not completed", challenges="Testing")
        self.assertEqual(self.client.post("/add_report/1", data=report).status_code, 302)
        review = self.client.get("/view_reports/1").data
        self.assertIn(b"45% complete", review)
        self.assertIn(b"Overdue", review)
        self.client.get("/logout")
        self.login("unrelated")
        self.assertNotIn(b"Private banking", self.client.get("/ai/assistant").data)
        self.assertEqual(self.client.get("/view_reports/1").status_code, 302)
        self.client.get("/logout")

    def test_csrf_and_registration(self):
        import re
        client = self.web.app.test_client()
        with patch.dict(self.web.app.config, WTF_CSRF_ENABLED=True):
            self.assertEqual(client.post("/register", data={}).status_code, 400)
            page = client.get("/register").data
            token = re.search(rb'name="csrf_token" value="([^"]+)"', page)[1].decode()
            client.post("/register", data=dict(username="signup", email="signup@example.org",
                        role="manager", csrf_token=token, password="sample-pass", confirm_password="sample-pass"))
            with self.web.app.app_context():
                self.assertEqual(self.web.User.query.filter_by(username="signup").one().role, "employee")

    def test_features_and_bounds(self):
        from ml_pipeline import load_data
        frame = load_data().head()
        x = self.web.ml_predictor.transform(frame)
        frame[["Estimated Cost", "Estimated Time (Mo)", "Manpower"]] = 0
        self.assertTrue((x == self.web.ml_predictor.transform(frame)).all())
        with self.assertRaises(ValueError):
            self.web.ml_predictor.predict(1, "FinTech", "Junior", "Go/Angular", "Low")

    @patch.dict(os.environ, OPENAI_API_KEY="mock", SHARE_NOTES_WITH_LLM="false")
    def test_documents_and_fallback(self):
        from .llm import explain
        context = {"estimates": {}, "notes": [{"source": "guide.md", "page": 1, "text": "local only"}]}
        with patch("openai.OpenAI") as api:
            create = api.return_value.responses.create
            create.side_effect = TimeoutError()
            reply = explain("budget", context)
            self.assertNotIn("local only", create.call_args.kwargs["input"])
            self.assertIn("guide.md", reply)
            self.assertIn("local only", reply)

    def test_simulation_is_separate(self):
        from simulation import benchmark
        client = self.client
        client.get("/logout")
        self.assertEqual(client.get("/simulation").status_code, 302)
        self.login("simulator")
        self.assertEqual(client.get("/simulation?size=1").status_code, 400)
        with self.web.app.app_context():
            count = self.web.ProjectPrediction.query.count()
            page = client.get("/simulation?size=650")
            self.assertIn(b"Synthetic data only", page.data)
            self.assertIn(b"Simulated bands", page.data)
            self.assertEqual(self.web.ProjectPrediction.query.count(), count)
            model, metrics, _, testing = benchmark()
            self.assertIsNot(model, self.web.ml_predictor)
            self.assertEqual(len(metrics), 6)
            for row in metrics:
                self.assertEqual(sum(row["counts"]), testing)
                self.assertGreater(row["accuracy"], .90)
                self.assertGreater(row["balanced"], .90)
        client.get("/logout")
