"""What the answer step is told, and what reaches the member."""

from pathlib import Path

from langchain_core.documents import Document

import pipeline_fakes
from sfsa_rag_assistant.app_config import Settings
from sfsa_rag_assistant.graph import run_workflow

generate = pipeline_fakes.node_module("generate_response")
validate = pipeline_fakes.node_module("validate_response")
retrieve = pipeline_fakes.node_module("retrieve_context")
final = pipeline_fakes.node_module("format_final_output")
WEB = Path(retrieve.__file__).parents[1] / "web"


def prompt(**overrides):
    args = dict(query="How do I reduce porosity in a steel casting?", context="Wiki text.", conversation_history=[])
    args.update(overrides)
    return generate._build_generation_prompt(**args)


# A -- safety
def test_the_answer_step_is_told_to_put_safety_first():
    text = prompt()
    assert "SAFETY - THIS OVERRIDES EVERYTHING ELSE" in text
    assert "carbon boil in an induction furnace" in text
    assert "precipitation-hardening stainless steel is not treated like low-alloy steel" in text


def test_the_validator_sends_back_an_answer_that_lacks_warnings():
    assert "hazardous practice without clear warnings" in validate._build_validation_prompt("q", "a", 1)


def test_the_chat_footer_warns_against_relying_on_it_for_safety():
    assert "Do not rely on them for safety decisions" in (WEB / "widget.html").read_text()


# B -- topics the wiki does not cover
def test_a_question_the_wiki_does_not_cover_is_answered_as_such():
    assert "does not appear to cover it" in prompt(wiki_covers_it=False)
    assert "does not appear to cover it" not in prompt()


def test_the_pipeline_passes_on_that_the_wiki_does_not_cover_it(fake_pipeline, monkeypatch):
    prompts = []
    monkeypatch.setattr(pipeline_fakes.FakeGenerator, "invoke", lambda self, p: prompts.append(p) or "An answer.")
    run_workflow("An uncovered topic?")             # the fake sufficiency check says "insufficient"
    assert prompts and all("does not appear to cover it" in p for p in prompts)


# C -- nothing the member cannot see or use
def test_the_model_is_not_given_links_or_told_to_cite_figures():
    state = {"sources": [{"source": "wikidocs/example.pdf", "page": 3, "content_preview": "x"}]}
    assert "url=" not in generate.build_source_catalog(state)
    assert 'Never refer to figures, tables' in prompt()


def test_links_and_figure_references_are_removed_from_the_answer():
    text = ("Hardness rises [3] (see Figure 4). Values (Table 2) vary. Details: [the paper](https://example.org/x.pdf) "
            "and https://example.com/a. Keep (about 3 s) and [1, 2].")
    assert final.clean_answer_text(text) == "Hardness rises [3]. Values vary. Details: the paper and. Keep (about 3 s) and [1, 2]."


def test_the_chat_never_parses_server_text_as_html():
    script = (WEB / "widget.js").read_text()
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script


# D -- consistency
def test_answers_use_low_randomness_by_default():
    assert Settings(_env_file=None).ollama_temperature == 0.1


def test_a_second_attempt_still_answers_the_members_question(fake_pipeline, monkeypatch):
    prompts = []
    monkeypatch.setattr(pipeline_fakes.FakeGenerator, "invoke", lambda self, p: prompts.append(p) or "An answer.")
    run_workflow(pipeline_fakes.QUESTION)            # the fake validator asks for one refinement

    assert len(prompts) == 2
    question_line = prompts[1].rsplit("QUESTION:", 1)[1]
    assert question_line.strip().startswith(pipeline_fakes.QUESTION)
    assert f"What the previous answer missed: More detail on {pipeline_fakes.QUESTION}?" in prompts[1]


# E -- follow-ups
def test_a_follow_up_is_told_to_build_on_the_previous_answer():
    history = [{"role": "user", "content": f"Q{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"A{i}"} for i in range(6)]
    text = prompt(conversation_history=history)
    assert "build on your previous answer" in text
    assert "User: Q2" in text and "Assistant: A5" in text and "Q0" not in text
    assert "build on your previous answer" not in prompt()


# F -- duplicates
def test_duplicate_pages_are_dropped_and_the_count_kept(monkeypatch):
    texts = ["Same page.", "same   PAGE.", "Other.", "Third.", "Fourth.", "Fifth.", "Sixth.", "Seventh."]

    class Retriever:
        def __init__(self, *a, **k):
            pass

        def get_retriever(self, search_type, search_kwargs):
            self.k = search_kwargs["k"]
            return self

        def invoke(self, query):
            return [Document(page_content=t, metadata={"source": f"{i}.pdf", "page": 1}) for i, t in enumerate(texts)][: self.k]

    retrieve.clear_retriever_cache()
    monkeypatch.setattr(retrieve, "DocumentRetriever", Retriever)
    try:
        docs = retrieve.retrieve_context({"user_query": "q"})["retrieved_docs"]
    finally:
        retrieve.clear_retriever_cache()
    assert [d.page_content for d in docs] == ["Same page.", "Other.", "Third.", "Fourth.", "Fifth."]


# Names the retrieved text never mentions
def test_names_the_wiki_never_mentions_are_flagged():
    context = "WC6 castings ... ASTM A216 grade WCC ... 4130 tempered at 1150F ... creep of cast steels"
    assert generate.unmatched_names("How do I avoid quench cracking in ZX-417?", context) == ["ZX-417"]
    assert generate.unmatched_names("What should I add to reduce Harwick creep?", context) == ["Harwick"]
    assert generate.unmatched_names("Low elongation per ASTM A216 WCC in 4130, tempered at 1150F?", context) == []
    assert generate.unmatched_names("Does WC6 hot tear? What about 4130?", context) == []


def test_a_flagged_name_is_put_to_the_model():
    text = prompt(query="How do I avoid quench cracking in ZX-417?", context="Quench cracking of 4130 steel.")
    assert "never mentions ZX-417" in text and "ask the user to clarify" in text


def test_the_model_is_told_not_to_explain_unsafe_practices_or_add_boilerplate():
    text = prompt()
    assert "Never explain how to carry out a practice that is known to be unsafe" in text
    assert "Do NOT add a general safety section" in text


def test_the_catalog_gives_bare_file_names():
    state = {"sources": [{"source": "data\\raw\\wikidocs\\images\\c\\c3\\example.pdf", "page": 3, "content_preview": "x"}]}
    catalog = generate.build_source_catalog(state)
    assert catalog.startswith("[1] example.pdf, page 3") and "wikidocs" not in catalog


def test_a_copied_source_list_is_removed():
    text = ("Answer [1].\n\n**SAFETY NOTE:** Keep water away.\n\n---\n**SOURCES:**\n\n"
            "[1] SFSA Wiki | file=data\\raw\\a.pdf | page=12\n[2] example.pdf, page 1\n")
    assert final.clean_answer_text(text) == "Answer [1].\n\n**SAFETY NOTE:** Keep water away."


def test_answers_use_a_fixed_seed():
    from sfsa_rag_assistant.generation import TextGenerator
    assert Settings(_env_file=None).ollama_seed == 42
    assert TextGenerator(model_name="m").seed == 42
    assert TextGenerator(model_name="m", seed=7).seed == 7


# What the name check should not flag
def test_spec_numbers_conditions_plurals_and_bracketed_words_are_not_flagged():
    context = "elongation of low alloy steel castings; CA15 aging; inspection of steel"
    assert generate.unmatched_names("Low elongation per ASTM A216 in a low alloy steel?", context) == []
    assert generate.unmatched_names("Ductility in CA15 castings in the H1025 condition?", context) == []
    assert generate.unmatched_names("How do Inclusions show in MT (Magnetic Testing) inspection?", context) == []


def test_a_flagged_name_that_is_only_a_detail_still_gets_the_rest_answered():
    text = prompt(query="How do I avoid quench cracking in ZX-417?", context="Quench cracking of 4130 steel.")
    assert "If it is only one detail of a broader question, answer the rest" in text


def test_figure_clauses_are_removed_and_the_sentence_recapitalised():
    text = "As shown in Figure 3, hardness drops [2]. Yield is higher, as illustrated in Table 2, for thin sections."
    assert final.clean_answer_text(text) == "Hardness drops [2]. Yield is higher, for thin sections."
    assert final.clean_answer_text("Use e.g. the 3 in. thick plate.") == "Use e.g. the 3 in. thick plate."


def test_the_chat_script_avoids_regex_lookbehind():
    # Older Safari cannot parse (?<= / (?<! and would refuse to run the whole script
    script = (WEB / "widget.js").read_text()
    assert "(?<=" not in script and "(?<!" not in script
