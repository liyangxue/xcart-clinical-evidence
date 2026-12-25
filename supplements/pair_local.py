"""Select one C-ranked original span through a frozen, pair-local literal gate.

The source prompt and earlier answers never supply lexical anchors. An
otherwise generic paired question may borrow one explicitly identified topic
from the immediately preceding public content question.
"""

import re
import unicodedata
from dataclasses import dataclass

from .spans import _features, _rank_key, prepare_query, span_identity

POLICY_ID = "paired_public_question_literal_c_rank_span_v1"

# Exclude question wording, generic clinical nouns and scope modifiers as
# standalone relevance evidence. They remain untouched in the original span.
_GENERIC = frozenset(
    """
    account action actions additional administered advised affected afterward afterwards again
    all along already also any approach approaches appropriate around assessment assessments
    associated available based became become beforehand best better beyond both cause caused
    causes certain change changed changes chart choose chosen cited clearer clinical compared
    comparison complete conducted considered consistent consult consultation consulting continued
    course currently current decision decisions demonstrated describe described description
    detail detailed details diagnostic did different discharged discharge discuss discussed
    discussion documented documents done earlier effect effects either else encounter established
    evaluation evaluations event events evidence examination examined exact explain explained
    explanation explicitly factors failed final finally findings finding first follow followed
    following followup further general given going had happened helped hospital hospitalization
    identity immediate immediately impact important improve improved improvement include
    included indicate indicated individual information initial instead inpatient intervention
    interventions investigate investigated investigation involved issue issues just key known later
    latest led listed likely main make management managed matter medical medications medication
    mention minimal minutes minutes more most next needed new none noted notable notable
    observations observed occurred offered older once ongoing only option options ordered other
    overall performed placed plan planned plans point points possible possibly potential preceding
    present presented presentation previous previously prior proceeded procedure procedures process
    provided reason reasoning reasons recommendation recommendations recommended record records
    related remains report reported reports relevant request requested requirement resolve response
    result resulted results reviewed role same secondary selected sent separate service services
    several showed shown shows side signed significant since situation specific specifically
    started status stayed step steps stopped strategy studies study subsequent subsequently
    suggested summaries summary support supported symptoms symptom taken task test testing tests
    then things time timeline timing today together told took top total toward treatment treatments
    trying type types updated use used using usual visit visible want was well were whether
    while within would wrote yesterday admission admitted approach cases case patient provider
    change condition conditions clinical course detail information outcome outcomes discharge
    revealing reveal reveals revealed diagnostic studies diagnostic testing assessed continuing
    upon follow-up work-up workup care acute chronic term long short normal abnormal negative
    positive indicated ultimately physician team note notes dates date what should no not
    about above addressed address adjusted affect after alternative another anyone arranged
    arise associated before behind below besides between came complicated complication complications
    concern conclusions conclusion continued continuing crucial definitive despite develop diagnosis diagnosed
    disposition during each end enough except expected explain exam evaluate every evolve first
    found functional gave get got happened he her here him himself his how however identified
    identifying if indicated indication influence influenced initiation initiated instructions into
    issue lab laboratory lead leading learned major made manage managing may means meanwhile
    modified monitoring move much near never now occur occurring one onward others own
    part patient's patients' physical poor present presenting prescribed primary problem problems
    prompted provided readmitted recent recovery regarding respond response second seen she
    should similar signs so some sometimes stay suspected than their them themselves there
    thereafter therefore these they third those though throughout thus under underlying ultimately
    unless until up upon versus via until whether whenever whoever without year years
    january february march april june july august september october november december
    initial first next second third later before after during subsequent prior acute chronic
    long-term short-term initial follow-up longer shorter duration baseline summary previously
    activity admissions complaint complaints disease function home hospitalizations invasive
    multiple post-operative pre-operative postoperative preoperative show single surgical ultimate
""".split()
)

_ROLE_WORDS = {
    "diagnostic": frozenset(
        "assessment assessments evaluation evaluations examination examinations imaging investigation scan scans study studies test tests".split()
    ),
    "intervention": frozenset(
        "intervention interventions operation operations procedure procedures surgery surgeries".split()
    ),
    "therapy": frozenset(
        "drug drugs medication medications regimen regimens therapy therapies treatment treatments".split()
    ),
    "finding": frozenset(
        "abnormality abnormalities finding findings result results symptom symptoms".split()
    ),
    "condition": frozenset("condition conditions diagnosis diagnoses disorder disorders".split()),
}
_ROLE_BY_WORD = {word: role for role, words in _ROLE_WORDS.items() for word in words}
_MODALITIES = frozenset(
    "angiography ct ecg eeg ekg echocardiography emg mri radiograph radiography spirometry ultrasound ultrasonography urinalysis x-ray".split()
)
_REFERENCE = re.compile(
    r"\b(?:this|that|these|those|the\s+same)\s+"
    r"(?P<role>" + "|".join(sorted(_ROLE_BY_WORD)) + r")\b",
    re.I,
)
_MODIFIER_BOUNDARY = re.compile(r"\b(?:and|or|versus|vs)\b|[,;/]", re.I)


def _direct_anchors(question):
    anchors = _features().query_anchors(question)
    return anchors - _GENERIC - _ROLE_BY_WORD.keys()


def _prior_topic(question, role):
    # Coordinated questions need a stronger resolver than this local rule.
    if _MODIFIER_BOUNDARY.search(question):
        return frozenset()
    words = _features().normalized_words(question)
    anchors = _direct_anchors(question)
    named = set(words) & _MODALITIES if role == "diagnostic" else set()
    modifiers = {
        words[index - 1]
        for index, word in enumerate(words)
        if index and _ROLE_BY_WORD.get(word) == role and words[index - 1] in anchors
    }
    topics = named | modifiers
    return frozenset(topics) if len(topics) == 1 else frozenset()


@dataclass(frozen=True)
class PairQuery:
    context: object
    resolution: str


def prepare_pair_query(units, paired_content_question, source_question, prior_content_questions=()):
    """Bind public paired text and a single optional, explicit prior referent."""
    if not all(
        isinstance(q, str) and q.strip() for q in (paired_content_question, source_question)
    ):
        raise ValueError("NONEMPTY_PUBLIC_PAIR_QUESTIONS_REQUIRED")
    if not isinstance(prior_content_questions, (tuple, list)) or not all(
        isinstance(q, str) and q.strip() for q in prior_content_questions
    ):
        raise ValueError("PUBLIC_PRIOR_QUESTIONS_REQUIRED")

    anchors = _direct_anchors(paired_content_question)
    resolution = "DIRECT"
    if not anchors and prior_content_questions:
        references = tuple(_REFERENCE.finditer(paired_content_question))
        if len(references) == 1:
            role = _ROLE_BY_WORD[references[0]["role"].casefold()]
            anchors = _prior_topic(prior_content_questions[-1], role)
            resolution = "EXPLICIT_PRIOR_TOPIC"
    if not anchors:
        resolution = "UNRESOLVED_OR_GENERIC"
    context = prepare_query(units, " ".join(sorted(anchors)))
    if context.anchors != anchors:
        raise ValueError("PUBLIC_ANCHOR_TOKENIZATION_CHANGED")
    return PairQuery(context, resolution)


def _literal_key(text, title):
    if text.startswith(title + ":"):
        text = text[len(title) + 1 :]
    # Preserve punctuation, signs, numerals and case. Those can distinguish
    # clinically different source statements.
    return " ".join(unicodedata.normalize("NFC", text).split())


def build_pair_pool(prepared, baseline_ids, *, candidate_parent_ids):
    """Return only local, nonduplicate literal windows for omitted parents.

    The old span shape is retained for full-render budgeting and C ordering.
    Per parent, keep its best local window and the shortest distinct window.
    """
    context = prepared.context
    baseline_ids = set(baseline_ids)
    candidate_parent_ids = tuple(candidate_parent_ids)
    omitted_ids = set(candidate_parent_ids)
    if not baseline_ids <= context.units.keys():
        raise ValueError("BASELINE_SECTION_OUTSIDE_ORIGINAL_PATIENT")
    if (
        len(omitted_ids) != len(candidate_parent_ids)
        or not omitted_ids <= context.units.keys() - baseline_ids
    ):
        raise ValueError("CANDIDATE_MUST_BE_UNIQUE_OMITTED_ORIGINAL_SECTION")
    if not context.anchors or not omitted_ids:
        return ()

    existing = [
        " " + _literal_key(context.units[uid]["text"], context.units[uid]["header"]) + " "
        for uid in baseline_ids
    ]
    pool = []
    for uid in candidate_parent_ids:
        eligible = []
        for window in context.windows(uid):
            key = _literal_key(window["text"], window["header"])
            if key and not any(" " + key + " " in selected for selected in existing):
                eligible.append({**window, "new_qualifiers": ()})
        if not eligible:
            continue
        rank_window = min(eligible, key=_rank_key)
        shortest = min(eligible, key=lambda window: (len(window["text"]), _rank_key(window)))
        pool.append(rank_window)
        if span_identity(shortest) != span_identity(rank_window):
            pool.append(shortest)
    return tuple(pool)
