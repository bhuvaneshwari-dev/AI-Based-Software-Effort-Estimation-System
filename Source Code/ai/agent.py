"""Rule-based tool selection keeps scenarios reproducible even without an API key."""
import logging
import re

from . import llm
from .rag import FIELDS, search_similar_projects

log = logging.getLogger(__name__)


def run_ml_prediction(predictor, project):
    return predictor.predict(*(project[field] for field in FIELDS))


def analyze_risks(project, estimates, months=None, staff=None):
    risks = []
    complex_work = project["Complexity"] in ("High", "Very High")
    if complex_work and project["Team Experience"] in ("Junior", "Mixed"):
        risks.append("Complex scope with a less experienced team. Pair developers with a senior reviewer.")
    if months and complex_work and months <= 20:
        risks.append("Tight deadline for complex work. Validate the hardest integration in a prototype.")
    for target, proposed, unit in (("Manpower", staff, "people"),
                                   ("Estimated Time (Mo)", months, "months")):
        if not proposed:
            continue
        for model, band in estimates[target].items():
            bounds = [int(n) for n in re.findall(r"\d+", band)]
            low, high = (61, float("inf")) if ">60" in band else (bounds[0], bounds[-1])
            if "<=" in band:
                low = 1
            relation = "below" if proposed < low else "above" if proposed > high else "within"
            risks.append(f"{proposed} {unit} is {relation} the {model} estimate of {band}.")
    if any(len(set(values.values())) > 1 for values in estimates.values()):
        risks.append("The models disagree. Review scope and budget assumptions before committing.")
    return risks


def scenario_changes(question, choices):
    changes = {}
    size = re.search(r"\b(?:project size|scope|size of the project)\s*(?:to|is|=|:|of)?\s*(-?\d+)\b", question)
    if size:
        changes["Project Size"] = int(size[1])
    for key, options in choices.items():
        # Match longer names first so Very High isn't reduced to High.
        names = "|".join(map(re.escape, sorted(options, key=len, reverse=True)))
        if key == "Complexity":
            question_part = re.search(
                rf"\b(?:complexity\W+(?:(?:to|is|becomes)\s+)?({names})|({names})\s+complexity)\b",
                question, re.I)
            value = next(filter(None, question_part.groups())) if question_part else None
        else:
            matches = re.findall(rf"\b(?:{names})\b", question, re.I)
            value = matches[-1] if matches else None
        if value:
            changes[key] = next(option for option in options if option.lower() == value.lower())
    return changes


def answer(question, project, estimates, predictor, choices):
    q = question.lower()
    context = {"project": project, "estimates": estimates}
    scenario = re.search(r"what[ -]if|change|switch|instead|increase|decrease|reduce|rerun|re-run|simulate", q)
    staff = re.search(r"(?:team size|team of|staffing)\D{0,10}(\d+)|\b(\d+)\s*(?:developers|people|members|engineers)", q)
    months = re.search(r"\b(\d+)[ -]*months?\b", q)
    if staff or "team size" in q or "staffing" in q:
        context["staffing"] = ("Team size is an output, not an input. Compare staffing against "
                               "the predicted range. Changing it alone cannot recalculate time or cost.")
    changes = scenario_changes(q, choices)
    if scenario or "Project Size" in changes:
        scenario = True
        if "Project Size" in changes and not 50 <= changes["Project Size"] <= 999:
            return "Please choose a project size between 50 and 999."
        if changes or "rerun" in q or "re-run" in q:
            project = {**project, **changes}
            estimates = run_ml_prediction(predictor, project)
            if not estimates:
                return "The scenario could not be calculated. Your saved estimate is unchanged."
            context["scenario"] = {"changes": changes, "estimates": estimates}
        elif not (staff or months or "staffing" in context):
            context["clarify"] = "Specify a project size, app type, team experience, technology or complexity."
    risk = re.search(r"risk|deadline|schedule|anomal|staff|team size", q)
    compare = re.search(r"similar|past|history|historical|compare|comparison|why|breakdown|cost|explain", q)
    if compare or not (risk or scenario or months or staff):
        try:
            context["projects"] = search_similar_projects(project)
        except Exception:
            log.exception("Project search unavailable")
            context["projects"] = []
    if risk or scenario or months or staff or compare:
        context["risks"] = analyze_risks(
            project, estimates, int(months[1]) if months else None,
            int(staff[1] or staff[2]) if staff else None,
        )
    return llm.explain(question, context)
