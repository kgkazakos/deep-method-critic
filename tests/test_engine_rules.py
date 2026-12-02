from deep_method_critic.engine import critique, registered_rule_ids
from deep_method_critic.models import Severity, StudyDesign


def fired(design):
    return {it.rule_id for it in critique(design)}


def get(design, rid):
    for it in critique(design):
        if it.rule_id == rid:
            return it
    return None


# --- registry --------------------------------------------------------------


def test_registry_nonempty_and_unique():
    ids = registered_rule_ids()
    assert len(ids) >= 15
    assert len(ids) == len(set(ids))


# --- R01 depth question / breadth method ----------------------------------


def test_r01_fires_on_why_survey():
    d = StudyDesign(title="x", research_questions=["Why do users churn?"], method="survey")
    assert "R01" in fired(d)


def test_r01_silent_when_qual_present():
    d = StudyDesign(title="x", research_questions=["Why do users churn?"], method="survey plus interviews")
    assert "R01" not in fired(d)


# --- R02 prevalence question / depth method -------------------------------


def test_r02_fires_on_prevalence_interview():
    d = StudyDesign(title="x", research_questions=["How many users do this?"], method="interview", sample_size=6)
    assert "R02" in fired(d)


def test_r02_silent_with_quant_method():
    d = StudyDesign(title="x", research_questions=["How many users do this?"], method="interview and survey", sample_size=6)
    assert "R02" not in fired(d)


# --- R03 small sample generalization --------------------------------------


def test_r03_fires_small_sample_generalization():
    d = StudyDesign(title="x", sample_size=5, claims=["Most users prefer this"])
    assert "R03" in fired(d)


def test_r03_critical_when_tiny():
    d = StudyDesign(title="x", sample_size=4, claims=["most users prefer this"])
    assert get(d, "R03").severity == Severity.CRITICAL


def test_r03_major_when_moderate_small():
    d = StudyDesign(title="x", sample_size=9, claims=["most users prefer this"])
    assert get(d, "R03").severity == Severity.MAJOR


def test_r03_silent_large_sample():
    d = StudyDesign(title="x", sample_size=400, claims=["most users prefer this"])
    assert "R03" not in fired(d)


# --- R04 sample size missing ----------------------------------------------


def test_r04_fires_when_missing():
    assert "R04" in fired(StudyDesign(title="x"))


def test_r04_silent_when_present():
    assert "R04" not in fired(StudyDesign(title="x", sample_size=10))


# --- R05 convenience + population claim ------------------------------------


def test_r05_fires():
    d = StudyDesign(title="x", sampling_strategy="convenience sample", claims=["representative of the population"])
    assert "R05" in fired(d)


# --- R06 causal from non-experimental -------------------------------------


def test_r06_fires_on_causal_language():
    d = StudyDesign(title="x", method="survey", claims=["the feature causes higher retention"])
    assert "R06" in fired(d)


def test_r06_silent_with_experiment():
    d = StudyDesign(title="x", method="randomised a/b experiment", claims=["the feature causes higher retention"])
    assert "R06" not in fired(d)


# --- R07 comparative claim, no comparison ---------------------------------


def test_r07_fires_without_comparison():
    d = StudyDesign(title="x", method="usability test", claims=["version A is better than version B"])
    assert "R07" in fired(d)


def test_r07_silent_with_comparison():
    d = StudyDesign(title="x", method="usability test", notes="between-subject comparison condition", claims=["A is better than B"])
    assert "R07" not in fired(d)


# --- R08 self-report only --------------------------------------------------


def test_r08_fires_survey_only():
    d = StudyDesign(title="x", method="survey", data_collection="self-report survey")
    assert "R08" in fired(d)


def test_r08_silent_with_behavioral():
    d = StudyDesign(title="x", method="survey", data_collection="survey and analytics logs")
    assert "R08" not in fired(d)


# --- R09 single method carrying claims ------------------------------------


def test_r09_fires_single_method():
    d = StudyDesign(title="x", method="interview", claims=["teams adapt"])
    assert "R09" in fired(d)


def test_r09_silent_mixed_methods():
    d = StudyDesign(title="x", method="interview and survey", claims=["teams adapt"])
    assert "R09" not in fired(d)


# --- R10 leading instruments ----------------------------------------------


def test_r10_fires_on_leading_item():
    d = StudyDesign(title="x", instruments=["Don't you love the new design?"])
    assert "R10" in fired(d)
    assert get(d, "R10").severity == Severity.MAJOR


# --- R11 no saturation (qual) ---------------------------------------------


def test_r11_fires_qual_without_saturation():
    d = StudyDesign(title="x", method="interview study", analysis_approach="thematic analysis")
    assert "R11" in fired(d)


def test_r11_silent_with_saturation():
    d = StudyDesign(title="x", method="interview study", analysis_approach="coding to saturation")
    assert "R11" not in fired(d)


# --- R12 no pilot ----------------------------------------------------------


def test_r12_fires_without_pilot():
    assert "R12" in fired(StudyDesign(title="x", method="survey"))


def test_r12_silent_with_pilot():
    assert "R12" not in fired(StudyDesign(title="x", method="survey", notes="piloted with 2 people"))


# --- R13 analysis missing --------------------------------------------------


def test_r13_fires_without_analysis():
    assert "R13" in fired(StudyDesign(title="x", method="survey"))


def test_r13_silent_with_analysis():
    assert "R13" not in fired(StudyDesign(title="x", method="survey", analysis_approach="regression"))


# --- R14 analysis / method mismatch ---------------------------------------


def test_r14_fires_on_qual_method_quant_analysis():
    d = StudyDesign(title="x", method="interview", analysis_approach="regression and significance testing")
    assert "R14" in fired(d)


def test_r14_silent_when_aligned():
    d = StudyDesign(title="x", method="interview", analysis_approach="thematic coding")
    assert "R14" not in fired(d)


# --- R15 overgeneralized frame --------------------------------------------


def test_r15_fires_narrow_frame_broad_claim():
    d = StudyDesign(title="x", recruitment="existing customers only", claims=["most users generally prefer this"])
    assert "R15" in fired(d)


# --- R16 demand characteristics -------------------------------------------


def test_r16_fires_moderated_evaluative():
    d = StudyDesign(title="x", method="moderated usability test", notes="testing our prototype", claims=["users prefer it"])
    assert "R16" in fired(d)


# --- example spreads -------------------------------------------------------


def test_flawed_example_triggers_many(flawed):
    ids = fired(flawed)
    for rid in ("R01", "R03", "R05", "R06", "R10", "R13"):
        assert rid in ids, f"expected {rid} in {sorted(ids)}"


def test_clean_example_is_quiet(clean):
    ids = fired(clean)
    # a well-formed design should not trip the serious rules
    assert "R03" not in ids
    assert "R05" not in ids
    assert "R10" not in ids
    assert "R13" not in ids


# --- R16 whole-word matching (regression: "moderated" inside "unmoderated") --


def test_r16_silent_for_unmoderated_survey():
    d = StudyDesign(title="x", method="Unmoderated survey with a satisfaction rating",
                    claims=["Most users prefer the new checkout."], notes="Evaluating our own prototype before launch.")
    assert "R16" not in fired(d)


def test_r16_fires_for_moderated_usability_with_evaluative_claim():
    d = StudyDesign(title="x", method="Moderated usability test", claims=["Users preferred the new flow."])
    assert "R16" in fired(d)


def test_r16_lab_cue_needs_the_whole_word():
    d = StudyDesign(title="x", method="collaborative survey", notes="our prototype")
    assert "R16" not in fired(d)
    d = StudyDesign(title="x", method="lab session", notes="our prototype")
    assert "R16" in fired(d)
