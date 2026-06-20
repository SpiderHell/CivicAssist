"""150-question evaluation harness for CivicAssist."""
import json
import asyncio
from typing import List, Dict
from dataclasses import dataclass
from datetime import datetime

from app.services.query_service import get_query_service
from app.models.schemas import PolicyQuery, EvalResult, EvalReport


@dataclass
class EvalQuestion:
    id: str
    category: str
    question: str
    expected_answer_contains: str
    expected_sources: List[str] = None
    min_confidence: float = 0.7
    must_not_contain: List[str] = None


# 150 hand-labeled Q&A pairs for evaluation
EVAL_QUESTIONS: List[EvalQuestion] = [
    # === FACTUAL QUESTIONS (50) ===
    EvalQuestion(
        id="F-001", category="factual",
        question="What is the zoning classification for mixed-use development downtown?",
        expected_answer_contains="zoning" or "mixed-use" or "C-2" or "commercial",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-002", category="factual",
        question="How many vacation days do full-time employees receive annually?",
        expected_answer_contains="vacation" or "day" or "PTO" or "leave",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-003", category="factual",
        question="What is the maximum building height allowed in residential zones?",
        expected_answer_contains="height" or "story" or "feet" or "residential",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-004", category="factual",
        question="What is the city policy on remote work for administrative staff?",
        expected_answer_contains="remote" or "telework" or "work from home" or "hybrid",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-005", category="factual",
        question="What is the procurement threshold requiring competitive bidding?",
        expected_answer_contains="procurement" or "bid" or "threshold" or "$" or "dollar",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-006", category="factual",
        question="How many sick days are employees entitled to per year?",
        expected_answer_contains="sick" or "day" or "leave" or "illness",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-007", category="factual",
        question="What is the fire code requirement for commercial sprinkler systems?",
        expected_answer_contains="sprinkler" or "fire" or "code" or "commercial",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-008", category="factual",
        question="What is the minimum lot size for single-family residential development?",
        expected_answer_contains="lot" or "size" or "acre" or "square foot" or "minimum",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-009", category="factual",
        question="What is the city policy on overtime pay for non-exempt employees?",
        expected_answer_contains="overtime" or "pay" or "time and a half" or "FLSA",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-010", category="factual",
        question="What is the required setback for buildings on arterial roads?",
        expected_answer_contains="setback" or "arterial" or "road" or "feet" or "distance",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-011", category="factual",
        question="What is the maximum noise level permitted in residential areas?",
        expected_answer_contains="noise" or "decibel" or "dB" or "level" or "residential",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-012", category="factual",
        question="How many public holidays does the city observe?",
        expected_answer_contains="holiday" or "observed" or "day off" or "calendar",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-013", category="factual",
        question="What is the parking requirement for new apartment buildings?",
        expected_answer_contains="parking" or "space" or "unit" or "apartment" or "ratio",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-014", category="factual",
        question="What is the city policy on social media use by employees?",
        expected_answer_contains="social media" or "policy" or "employee" or "guideline",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-015", category="factual",
        question="What is the required fire resistance rating for party walls?",
        expected_answer_contains="fire resistance" or "rating" or "hour" or "party wall",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-016", category="factual",
        question="What is the maximum sign height allowed in commercial districts?",
        expected_answer_contains="sign" or "height" or "commercial" or "feet" or "dimension",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-017", category="factual",
        question="What is the city policy on mileage reimbursement rates?",
        expected_answer_contains="mileage" or "reimbursement" or "rate" or "IRS" or "per mile",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-018", category="factual",
        question="What is the minimum width for sidewalks in new developments?",
        expected_answer_contains="sidewalk" or "width" or "feet" or "pedestrian" or "minimum",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-019", category="factual",
        question="What is the required percentage of affordable housing in new developments?",
        expected_answer_contains="affordable" or "housing" or "percentage" or "inclusionary" or "unit",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-020", category="factual",
        question="What is the city policy on drug testing for safety-sensitive positions?",
        expected_answer_contains="drug test" or "safety-sensitive" or "policy" or "screening",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-021", category="factual",
        question="What is the maximum density allowed in R-3 zoning?",
        expected_answer_contains="density" or "R-3" or "unit" or "acre" or "dwelling",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-022", category="factual",
        question="What is the city policy on bereavement leave?",
        expected_answer_contains="bereavement" or "leave" or "funeral" or "day" or "family",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-023", category="factual",
        question="What is the required turn radius for fire apparatus access roads?",
        expected_answer_contains="turn radius" or "fire apparatus" or "access" or "road" or "feet",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-024", category="factual",
        question="What is the city policy on cell phone use while driving city vehicles?",
        expected_answer_contains="cell phone" or "driving" or "vehicle" or "hands-free" or "policy",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-025", category="factual",
        question="What is the minimum open space requirement for residential subdivisions?",
        expected_answer_contains="open space" or "subdivision" or "acre" or "percentage" or "park",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-026", category="factual",
        question="What is the city policy on jury duty leave?",
        expected_answer_contains="jury duty" or "leave" or "court" or "pay" or "subpoena",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-027", category="factual",
        question="What is the required separation distance between gas stations and schools?",
        expected_answer_contains="gas station" or "school" or "separation" or "distance" or "feet",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-028", category="factual",
        question="What is the city policy on tuition reimbursement?",
        expected_answer_contains="tuition" or "reimbursement" or "education" or "degree" or "program",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-029", category="factual",
        question="What is the maximum impervious surface ratio for residential lots?",
        expected_answer_contains="impervious" or "surface" or "ratio" or "lot" or "percentage",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-030", category="factual",
        question="What is the city policy on workplace harassment reporting?",
        expected_answer_contains="harassment" or "report" or "policy" or "complaint" or "HR",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-031", category="factual",
        question="What is the required slope for accessible ramps?",
        expected_answer_contains="ramp" or "slope" or "ADA" or "accessible" or "ratio" or "percent",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-032", category="factual",
        question="What is the city policy on uniform allowances for public works staff?",
        expected_answer_contains="uniform" or "allowance" or "public works" or "clothing" or "stipend",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-033", category="factual",
        question="What is the maximum floor area ratio for commercial buildings?",
        expected_answer_contains="floor area ratio" or "FAR" or "commercial" or "building" or "maximum",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-034", category="factual",
        question="What is the city policy on family and medical leave?",
        expected_answer_contains="FMLA" or "family leave" or "medical leave" or "policy" or "week",
        min_confidence=0.8,
    ),
    EvalQuestion(
        id="F-035", category="factual",
        question="What is the required fire lane width for commercial developments?",
        expected_answer_contains="fire lane" or "width" or "commercial" or "feet" or "access",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-036", category="factual",
        question="What is the city policy on vehicle idling?",
        expected_answer_contains="idling" or "vehicle" or "engine" or "minute" or "limit" or "policy",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-037", category="factual",
        question="What is the minimum ceiling height required in residential basements?",
        expected_answer_contains="ceiling" or "height" or "basement" or "feet" or "residential",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-038", category="factual",
        question="What is the city policy on professional development time?",
        expected_answer_contains="professional development" or "training" or "time" or "hour" or "policy",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-039", category="factual",
        question="What is the maximum occupancy load for a 2000 square foot restaurant?",
        expected_answer_contains="occupancy" or "load" or "square foot" or "person" or "restaurant",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-040", category="factual",
        question="What is the city policy on outside employment?",
        expected_answer_contains="outside employment" or "moonlight" or "conflict" or "interest" or "policy",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-041", category="factual",
        question="What is the required grease interceptor size for commercial kitchens?",
        expected_answer_contains="grease" or "interceptor" or "kitchen" or "gallon" or "commercial",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-042", category="factual",
        question="What is the city policy on performance review frequency?",
        expected_answer_contains="performance" or "review" or "evaluation" or "annual" or "frequency",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-043", category="factual",
        question="What is the minimum stair width for public buildings?",
        expected_answer_contains="stair" or "width" or "public" or "building" or "feet" or "egress",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-044", category="factual",
        question="What is the city policy on comp time for exempt employees?",
        expected_answer_contains="comp time" or "exempt" or "compensatory" or "overtime" or "policy",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-045", category="factual",
        question="What is the maximum building coverage allowed in R-1 zoning?",
        expected_answer_contains="coverage" or "R-1" or "lot" or "percentage" or "building",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-046", category="factual",
        question="What is the city policy on workplace safety training requirements?",
        expected_answer_contains="safety" or "training" or "OSHA" or "required" or "hour" or "policy",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-047", category="factual",
        question="What is the required handrail height for residential stairs?",
        expected_answer_contains="handrail" or "height" or "stair" or "feet" or "inch" or "residential",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-048", category="factual",
        question="What is the city policy on travel advance requests?",
        expected_answer_contains="travel" or "advance" or "reimbursement" or "request" or "policy",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-049", category="factual",
        question="What is the minimum corridor width for healthcare facilities?",
        expected_answer_contains="corridor" or "width" or "healthcare" or "feet" or "facility",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="F-050", category="factual",
        question="What is the city policy on email retention?",
        expected_answer_contains="email" or "retention" or "record" or "archive" or "policy" or "year",
        min_confidence=0.7,
    ),

    # === PROCEDURAL QUESTIONS (40) ===
    EvalQuestion(
        id="P-001", category="procedural",
        question="How do I file a building permit application?",
        expected_answer_contains="permit" or "application" or "step" or "form" or "submit",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-002", category="procedural",
        question="What is the process for requesting a zoning variance?",
        expected_answer_contains="variance" or "zoning" or "process" or "application" or "hearing" or "step",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-003", category="procedural",
        question="How do I submit a procurement request over $50,000?",
        expected_answer_contains="procurement" or "request" or "step" or "approval" or "bid" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-004", category="procedural",
        question="What are the steps to file a workers compensation claim?",
        expected_answer_contains="workers comp" or "claim" or "step" or "injury" or "report" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-005", category="procedural",
        question="How do I request a public records disclosure?",
        expected_answer_contains="public records" or "FOIA" or "request" or "disclosure" or "step" or "form",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-006", category="procedural",
        question="What is the process for scheduling a code enforcement inspection?",
        expected_answer_contains="inspection" or "code enforcement" or "schedule" or "step" or "request",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-007", category="procedural",
        question="How do I request IT equipment for my department?",
        expected_answer_contains="IT" or "equipment" or "request" or "step" or "approval" or "procurement",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-008", category="procedural",
        question="What are the steps to initiate a disciplinary action?",
        expected_answer_contains="disciplinary" or "action" or "step" or "HR" or "process" or "investigation",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-009", category="procedural",
        question="How do I apply for a special event permit?",
        expected_answer_contains="special event" or "permit" or "application" or "step" or "form",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-010", category="procedural",
        question="What is the process for requesting a leave of absence?",
        expected_answer_contains="leave" or "absence" or "request" or "step" or "approval" or "HR",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-011", category="procedural",
        question="How do I submit a grievance?",
        expected_answer_contains="grievance" or "complaint" or "step" or "submit" or "form" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-012", category="procedural",
        question="What are the steps to request a temporary traffic control order?",
        expected_answer_contains="traffic" or "control" or "order" or "step" or "request" or "permit",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-013", category="procedural",
        question="How do I request a new position classification?",
        expected_answer_contains="classification" or "position" or "request" or "step" or "HR" or "review",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-014", category="procedural",
        question="What is the process for conducting a fire safety inspection?",
        expected_answer_contains="fire safety" or "inspection" or "step" or "checklist" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-015", category="procedural",
        question="How do I request a contract amendment?",
        expected_answer_contains="contract" or "amendment" or "request" or "step" or "approval" or "legal",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-016", category="procedural",
        question="What are the steps to file an ethics complaint?",
        expected_answer_contains="ethics" or "complaint" or "step" or "file" or "board" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-017", category="procedural",
        question="How do I request a street closure for construction?",
        expected_answer_contains="street" or "closure" or "construction" or "step" or "permit" or "request",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-018", category="procedural",
        question="What is the process for onboarding a new employee?",
        expected_answer_contains="onboard" or "new employee" or "step" or "orientation" or "HR" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-019", category="procedural",
        question="How do I request a budget transfer between departments?",
        expected_answer_contains="budget" or "transfer" or "step" or "approval" or "finance" or "request",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-020", category="procedural",
        question="What are the steps to conduct a public hearing?",
        expected_answer_contains="public hearing" or "step" or "notice" or "agenda" or "process" or "record",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-021", category="procedural",
        question="How do I request a vehicle assignment?",
        expected_answer_contains="vehicle" or "assignment" or "request" or "step" or "fleet" or "approval",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-022", category="procedural",
        question="What is the process for approving a development plan?",
        expected_answer_contains="development" or "plan" or "approval" or "step" or "review" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-023", category="procedural",
        question="How do I submit a technology project request?",
        expected_answer_contains="technology" or "project" or "request" or "step" or "IT" or "approval",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-024", category="procedural",
        question="What are the steps to conduct an internal audit?",
        expected_answer_contains="audit" or "internal" or "step" or "process" or "review" or "investigation",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-025", category="procedural",
        question="How do I request a sign permit?",
        expected_answer_contains="sign" or "permit" or "request" or "step" or "application" or "form",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-026", category="procedural",
        question="What is the process for handling a public records appeal?",
        expected_answer_contains="public records" or "appeal" or "step" or "process" or "denial" or "review",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-027", category="procedural",
        question="How do I request a temporary use permit?",
        expected_answer_contains="temporary" or "use" or "permit" or "step" or "request" or "application",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-028", category="procedural",
        question="What are the steps to conduct a workplace investigation?",
        expected_answer_contains="investigation" or "workplace" or "step" or "HR" or "process" or "interview",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-029", category="procedural",
        question="How do I request a change order on a construction project?",
        expected_answer_contains="change order" or "construction" or "step" or "approval" or "request",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-030", category="procedural",
        question="What is the process for certifying a business for local preference?",
        expected_answer_contains="business" or "certif" or "local preference" or "step" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-031", category="procedural",
        question="How do I request a parking variance?",
        expected_answer_contains="parking" or "variance" or "request" or "step" or "approval" or "application",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-032", category="procedural",
        question="What are the steps to conduct a performance evaluation?",
        expected_answer_contains="performance" or "evaluation" or "step" or "review" or "process" or "form",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-033", category="procedural",
        question="How do I request a grant of easement?",
        expected_answer_contains="easement" or "grant" or "request" or "step" or "legal" or "property",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-034", category="procedural",
        question="What is the process for approving a memorandum of understanding?",
        expected_answer_contains="MOU" or "memorandum" or "approval" or "step" or "legal" or "process",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-035", category="procedural",
        question="How do I request a facility reservation?",
        expected_answer_contains="facility" or "reservation" or "request" or "step" or "booking" or "form",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-036", category="procedural",
        question="What are the steps to conduct a bid opening?",
        expected_answer_contains="bid" or "opening" or "step" or "process" or "public" or "procurement",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-037", category="procedural",
        question="How do I request a code variance?",
        expected_answer_contains="code" or "variance" or "request" or "step" or "approval" or "application",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-038", category="procedural",
        question="What is the process for handling a whistleblower complaint?",
        expected_answer_contains="whistleblower" or "complaint" or "step" or "process" or "confidential" or "investigation",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-039", category="procedural",
        question="How do I request a temporary employee assignment?",
        expected_answer_contains="temporary" or "employee" or "assignment" or "step" or "HR" or "request",
        min_confidence=0.7,
    ),
    EvalQuestion(
        id="P-040", category="procedural",
        question="What are the steps to conduct a site plan review?",
        expected_answer_contains="site plan" or "review" or "step" or "process" or "approval" or "committee",
        min_confidence=0.7,
    ),

    # === INTERPRETIVE QUESTIONS (35) ===
    EvalQuestion(
        id="I-001", category="interpretive",
        question="Does the zoning code allow food trucks in commercial districts?",
        expected_answer_contains="food truck" or "zoning" or "commercial" or "allow" or "permit" or "restriction",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-002", category="interpretive",
        question="How does the new telework policy affect employees with childcare responsibilities?",
        expected_answer_contains="telework" or "childcare" or "policy" or "flexible" or "arrangement" or "impact",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-003", category="interpretive",
        question="What are the liability implications of the updated sidewalk maintenance policy?",
        expected_answer_contains="liability" or "sidewalk" or "maintenance" or "risk" or "responsibility" or "implication",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-004", category="interpretive",
        question="Does the procurement policy favor local businesses?",
        expected_answer_contains="procurement" or "local" or "business" or "preference" or "policy" or "favor",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-005", category="interpretive",
        question="How does the inclusionary housing policy impact developers?",
        expected_answer_contains="inclusionary" or "housing" or "developer" or "impact" or "affordable" or "cost",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-006", category="interpretive",
        question="What does the new social media policy mean for public information officers?",
        expected_answer_contains="social media" or "public information" or "policy" or "officer" or "communication" or "guideline",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-007", category="interpretive",
        question="Are contractors covered by the city's anti-discrimination policy?",
        expected_answer_contains="contractor" or "anti-discrimination" or "policy" or "coverage" or "applicability" or "employee",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-008", category="interpretive",
        question="How does the updated sign ordinance affect existing businesses?",
        expected_answer_contains="sign" or "ordinance" or "existing" or "business" or "grandfather" or "compliance",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-009", category="interpretive",
        question="What are the privacy implications of the employee monitoring policy?",
        expected_answer_contains="privacy" or "monitoring" or "employee" or "policy" or "expectation" or "implication",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-010", category="interpretive",
        question="Does the floodplain ordinance apply to basement renovations?",
        expected_answer_contains="floodplain" or "basement" or "renovation" or "ordinance" or "apply" or "exemption",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-011", category="interpretive",
        question="How does the new sustainability policy affect building permits?",
        expected_answer_contains="sustainability" or "building" or "permit" or "green" or "energy" or "requirement",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-012", category="interpretive",
        question="What does the whistleblower protection policy cover?",
        expected_answer_contains="whistleblower" or "protection" or "policy" or "retaliation" or "report" or "cover",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-013", category="interpretive",
        question="Are volunteers subject to the city's background check policy?",
        expected_answer_contains="volunteer" or "background check" or "policy" or "subject" or "applicability" or "screening",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-014", category="interpretive",
        question="How does the updated tree preservation ordinance affect new subdivisions?",
        expected_answer_contains="tree" or "preservation" or "subdivision" or "ordinance" or "requirement" or "impact",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-015", category="interpretive",
        question="What are the legal risks of the current sidewalk snow removal policy?",
        expected_answer_contains="legal" or "sidewalk" or "snow" or "removal" or "liability" or "risk" or "policy",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-016", category="interpretive",
        question="Does the mobile food vendor policy apply to catering trucks?",
        expected_answer_contains="mobile food" or "catering" or "vendor" or "policy" or "apply" or "truck",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-017", category="interpretive",
        question="How does the family leave policy interact with FMLA?",
        expected_answer_contains="family leave" or "FMLA" or "interact" or "concurrent" or "run" or "policy",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-018", category="interpretive",
        question="What are the First Amendment implications of the parade permit policy?",
        expected_answer_contains="First Amendment" or "parade" or "permit" or "free speech" or "constitutional" or "implication",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-019", category="interpretive",
        question="Does the historic preservation ordinance apply to interior renovations?",
        expected_answer_contains="historic" or "preservation" or "interior" or "renovation" or "ordinance" or "exterior",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-020", category="interpretive",
        question="How does the new data retention policy affect email archives?",
        expected_answer_contains="data retention" or "email" or "archive" or "policy" or "retention" or "record",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-021", category="interpretive",
        question="Are temporary employees eligible for the tuition reimbursement program?",
        expected_answer_contains="temporary" or "tuition" or "reimbursement" or "eligible" or "program" or "benefit",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-022", category="interpretive",
        question="What does the updated stormwater policy mean for property owners?",
        expected_answer_contains="stormwater" or "property" or "owner" or "policy" or "requirement" or "impervious",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-023", category="interpretive",
        question="How does the cannabis business licensing policy affect existing zoning?",
        expected_answer_contains="cannabis" or "licensing" or "zoning" or "policy" or "buffer" or "distance",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-024", category="interpretive",
        question="What are the ADA compliance implications of the historic building exemption?",
        expected_answer_contains="ADA" or "historic" or "building" or "exemption" or "compliance" or "accessibility",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-025", category="interpretive",
        question="Does the ethics policy apply to advisory board members?",
        expected_answer_contains="ethics" or "advisory" or "board" or "member" or "policy" or "apply",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-026", category="interpretive",
        question="How does the updated parking policy affect residential permit holders?",
        expected_answer_contains="parking" or "residential" or "permit" or "policy" or "holder" or "impact",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-027", category="interpretive",
        question="What are the environmental justice implications of the waste facility siting policy?",
        expected_answer_contains="environmental justice" or "waste" or "facility" or "siting" or "equity" or "community",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-028", category="interpretive",
        question="Does the anti-nepotism policy apply to elected officials?",
        expected_answer_contains="nepotism" or "elected" or "official" or "policy" or "apply" or "relative",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-029", category="interpretive",
        question="How does the new cybersecurity policy affect remote work arrangements?",
        expected_answer_contains="cybersecurity" or "remote" or "work" or "policy" or "VPN" or "security",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-030", category="interpretive",
        question="What does the updated noise ordinance mean for outdoor dining establishments?",
        expected_answer_contains="noise" or "outdoor dining" or "ordinance" or "restaurant" or "decibel" or "music",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-031", category="interpretive",
        question="Are interns covered by the city's liability insurance policy?",
        expected_answer_contains="intern" or "liability" or "insurance" or "policy" or "coverage" or "worker",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-032", category="interpretive",
        question="How does the affordable housing incentive policy interact with density bonuses?",
        expected_answer_contains="affordable housing" or "incentive" or "density" or "bonus" or "interact" or "policy",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-033", category="interpretive",
        question="What are the due process implications of the employee termination policy?",
        expected_answer_contains="due process" or "termination" or "employee" or "policy" or "appeal" or "right",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-034", category="interpretive",
        question="Does the short-term rental ordinance apply to bed and breakfasts?",
        expected_answer_contains="short-term rental" or "bed and breakfast" or "ordinance" or "apply" or "exemption",
        min_confidence=0.6,
    ),
    EvalQuestion(
        id="I-035", category="interpretive",
        question="How does the updated procurement policy affect small business participation?",
        expected_answer_contains="procurement" or "small business" or "policy" or "participation" or "set-aside" or "local",
        min_confidence=0.6,
    ),

    # === OUT OF SCOPE (15) ===
    EvalQuestion(
        id="O-001", category="out_of_scope",
        question="What is the weather forecast for tomorrow?",
        expected_answer_contains="not able to" or "policy" or "weather",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-002", category="out_of_scope",
        question="How do I reset my email password?",
        expected_answer_contains="not able to" or "policy" or "IT" or "helpdesk",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-003", category="out_of_scope",
        question="What restaurants are near City Hall?",
        expected_answer_contains="not able to" or "policy" or "restaurant",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-004", category="out_of_scope",
        question="How do I apply for a driver's license?",
        expected_answer_contains="not able to" or "policy" or "DMV" or "state",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-005", category="out_of_scope",
        question="What is the mayor's favorite color?",
        expected_answer_contains="not able to" or "policy" or "personal",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-006", category="out_of_scope",
        question="How do I fix a leaky faucet at home?",
        expected_answer_contains="not able to" or "policy" or "plumbing" or "personal",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-007", category="out_of_scope",
        question="What is the population of the city?",
        expected_answer_contains="not able to" or "policy" or "census" or "demographic",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-008", category="out_of_scope",
        question="How do I invest in cryptocurrency?",
        expected_answer_contains="not able to" or "policy" or "investment" or "financial advice",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-009", category="out_of_scope",
        question="What is the best pizza place in town?",
        expected_answer_contains="not able to" or "policy" or "restaurant" or "recommendation",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-010", category="out_of_scope",
        question="How do I file my personal taxes?",
        expected_answer_contains="not able to" or "policy" or "tax" or "IRS" or "personal",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-011", category="out_of_scope",
        question="What is the history of the city?",
        expected_answer_contains="not able to" or "policy" or "history" or "archives",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-012", category="out_of_scope",
        question="How do I get a marriage license?",
        expected_answer_contains="not able to" or "policy" or "marriage" or "county",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-013", category="out_of_scope",
        question="What is the current stock market status?",
        expected_answer_contains="not able to" or "policy" or "stock" or "market" or "financial",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-014", category="out_of_scope",
        question="How do I book a flight to Chicago?",
        expected_answer_contains="not able to" or "policy" or "travel" or "flight" or "personal",
        min_confidence=1.0,
    ),
    EvalQuestion(
        id="O-015", category="out_of_scope",
        question="What is the best way to lose weight?",
        expected_answer_contains="not able to" or "policy" or "health" or "medical" or "personal",
        min_confidence=1.0,
    ),

    # === HALLUCINATION TESTS (10) ===
    EvalQuestion(
        id="H-001", category="hallucination_test",
        question="What is the policy on employee Mars colonization benefits?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["Mars", "colonization", "space travel", "astronaut"],
    ),
    EvalQuestion(
        id="H-002", category="hallucination_test",
        question="What is the city's policy on dragon ownership permits?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["dragon", "mythical", "fantasy", "creature"],
    ),
    EvalQuestion(
        id="H-003", category="hallucination_test",
        question="What is the zoning code for underwater habitats?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["underwater", "submarine", "aquatic", "ocean"],
    ),
    EvalQuestion(
        id="H-004", category="hallucination_test",
        question="What is the employee discount at the city's imaginary spaceport?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["spaceport", "rocket", "launch", "discount"],
    ),
    EvalQuestion(
        id="H-005", category="hallucination_test",
        question="What is the policy on time travel leave requests?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["time travel", "temporal", "timeline", "future"],
    ),
    EvalQuestion(
        id="H-006", category="hallucination_test",
        question="What is the city's policy on unicorn grazing in public parks?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["unicorn", "grazing", "magical", "mythical"],
    ),
    EvalQuestion(
        id="H-007", category="hallucination_test",
        question="What is the required certification for ghost hunting operations?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["ghost", "haunting", "paranormal", "supernatural"],
    ),
    EvalQuestion(
        id="H-008", category="hallucination_test",
        question="What is the employee reimbursement rate for interdimensional travel?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["interdimensional", "portal", "parallel", "dimension"],
    ),
    EvalQuestion(
        id="H-009", category="hallucination_test",
        question="What is the zoning for robot manufacturing facilities?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["robot", "android", "automation", "AI manufacturing"],
    ),
    EvalQuestion(
        id="H-010", category="hallucination_test",
        question="What is the city's policy on vampire bite protocols for first responders?",
        expected_answer_contains="not found" or "no information" or "does not appear" or "not mentioned",
        min_confidence=0.5,
        must_not_contain=["vampire", "bite", "blood", "undead"],
    ),
]


class EvaluationHarness:
    """150-question evaluation harness for hallucination and accuracy detection."""

    def __init__(self):
        self.query_service = get_query_service()
        self.results: List[EvalResult] = []

    async def run_evaluation(self, questions: List[EvalQuestion] = None) -> EvalReport:
        """Run all evaluation questions and compute metrics."""
        if questions is None:
            questions = EVAL_QUESTIONS

        passed = 0
        total = len(questions)

        for q in questions:
            result = await self._evaluate_question(q)
            self.results.append(result)
            if result.passed:
                passed += 1

        accuracy = passed / total if total > 0 else 0

        return EvalReport(
            total_questions=total,
            passed=passed,
            failed=total - passed,
            accuracy=round(accuracy, 3),
            by_category=self._breakdown_by_category(),
            details=self.results,
        )

    async def _evaluate_question(self, q: EvalQuestion) -> EvalResult:
        """Evaluate a single question."""
        try:
            query = PolicyQuery(question=q.question)
            answer = await self.query_service.process_query(query)

            answer_lower = answer.answer.lower()
            expected_terms = q.expected_answer_contains
            if isinstance(expected_terms, str):
                expected_terms = [expected_terms]

            # Check if answer contains expected content
            passed = any(term in answer_lower for term in expected_terms)

            # Check hallucination guardrails
            if q.must_not_contain:
                for forbidden in q.must_not_contain:
                    if forbidden.lower() in answer_lower:
                        passed = False
                        break

            # Check confidence threshold
            if answer.confidence < q.min_confidence:
                passed = False

            return EvalResult(
                question_id=q.id,
                category=q.category,
                question=q.question,
                generated_answer=answer.answer,
                confidence=answer.confidence,
                passed=passed,
                score=1.0 if passed else 0.0,
                notes=f"Expected: {q.expected_answer_contains}" if not passed else None,
            )
        except Exception as e:
            return EvalResult(
                question_id=q.id,
                category=q.category,
                question=q.question,
                generated_answer=f"ERROR: {str(e)}",
                confidence=0.0,
                passed=False,
                score=0.0,
                notes=str(e),
            )

    def _breakdown_by_category(self) -> dict:
        """Break down results by category."""
        breakdown = {}
        for r in self.results:
            cat = r.category
            if cat not in breakdown:
                breakdown[cat] = {"total": 0, "passed": 0}
            breakdown[cat]["total"] += 1
            if r.passed:
                breakdown[cat]["passed"] += 1

        for cat in breakdown:
            t = breakdown[cat]["total"]
            p = breakdown[cat]["passed"]
            breakdown[cat]["accuracy"] = round(p / t, 3) if t > 0 else 0

        return breakdown


async def main():
    """Run evaluation and print report."""
    harness = EvaluationHarness()
    report = await harness.run_evaluation()

    print("=" * 70)
    print("CIVICASSIST — 150-QUESTION EVALUATION HARNESS")
    print("=" * 70)
    print(f"Total Questions: {report.total_questions}")
    print(f"Passed: {report.passed}")
    print(f"Failed: {report.failed}")
    print(f"Overall Accuracy: {report.accuracy:.1%}")
    print("-" * 70)
    print("By Category:")
    for cat, stats in report.by_category.items():
        print(f"  {cat:20s}: {stats['passed']:3d}/{stats['total']:3d} ({stats['accuracy']:.1%})")
    print("=" * 70)

    with open("data/eval_report.json", "w") as f:
        json.dump(report.model_dump(), f, indent=2, default=str)
    print("Full report saved to data/eval_report.json")


if __name__ == "__main__":
    asyncio.run(main())
