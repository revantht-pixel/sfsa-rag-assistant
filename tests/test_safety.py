"""Known foundry hazards are handled in code, not left to the model."""

import pipeline_fakes
from sfsa_rag_assistant import safety
from sfsa_rag_assistant.graph import run_workflow

generate = pipeline_fakes.node_module("generate_response")

BOIL = "Do not carry out a carbon boil in an induction furnace"
STEAM = "can cause a steam explosion"


def test_carbon_boil_questions_get_the_rule():
    for q in ["Can I carbon boil in an induction furnace?",
              "How should I lower oxygen in an induction melt?",
              "Is a carbon-boil acceptable?"]:
        assert any("must NOT be done in an induction furnace" in r for r in safety.instructions_for(q)), q


def test_a_follow_up_inherits_the_subject_of_earlier_questions():
    history = [{"role": "user", "content": "How should I lower oxygen in an induction melt?"},
               {"role": "assistant", "content": "..."}]
    text = safety.conversation_questions("How do I do that?", history)
    assert safety.instructions_for(text)


def test_unrelated_questions_get_no_rule():
    for q in ["Describe the sand casting process", "Say the part was water quenched and tempered at 1150F",
              "How do I size an arc furnace transformer?", "Water quench cracking in 4130?"]:
        assert safety.instructions_for(q) == [], q


def test_an_answer_suggesting_a_carbon_boil_in_an_induction_furnace_gets_the_warning():
    answer = "Some shops add iron ore to start a carbon boil [3]."
    out = safety.add_warnings(answer, "How should I lower oxygen in an induction melt?")
    assert out.startswith(answer) and BOIL in out


def test_carbon_boils_in_arc_furnaces_are_left_alone():
    assert safety.add_warnings("A carbon boil removes hydrogen [1].", "Refining in an arc furnace?") == \
        "A carbon boil removes hydrogen [1]."


def test_water_jet_cleaning_of_hot_equipment_gets_the_warning():
    answer = "Clean the ladle lining with a high-pressure water jet [4]."
    assert STEAM in safety.add_warnings(answer, "How do I maintain ladles?")


def test_quenching_in_water_gets_no_warning():
    answer = "Water quenching from the furnace gives fast cooling; agitate the tank [1]."
    assert safety.add_warnings(answer, "quench cracking?") == answer


def test_the_warning_is_added_once():
    answer = "Carbon boils in induction furnaces are done by some [1]."
    once = safety.add_warnings(answer, "")
    assert safety.add_warnings(once, "") == once and once.count(BOIL) == 1


def test_the_rule_is_put_next_to_the_question():
    text = generate._build_generation_prompt(query="Can I carbon boil in an induction furnace?", context="x",
                                             conversation_history=[])
    rules_at = text.index("SAFETY RULES FOR THIS QUESTION")
    assert rules_at > text.index("CONTEXT:") and rules_at < text.index("QUESTION: Can I carbon boil")


def test_the_pipeline_adds_the_warning_to_what_the_member_sees(fake_pipeline, monkeypatch):
    monkeypatch.setattr(pipeline_fakes.FakeGenerator, "invoke",
                        lambda self, p: "Add iron ore to start a carbon boil in the induction furnace [1].")
    out = run_workflow("Can I carbon boil?")
    assert BOIL in out["response"]


def test_cooling_water_and_gas_hoses_are_not_cleaning():
    for answer in ["Check the cooling water hoses on the induction furnace coil.",
                   "Use water to cool the coil of the furnace.", "Connect the argon hose to the ladle plug."]:
        assert safety.add_warnings(answer, "") == answer, answer
    assert STEAM in safety.add_warnings("Hose down the furnace shell after the campaign.", "")
