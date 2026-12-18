"""A follow-up question is rewritten with the earlier conversation, not searched for on its own."""

import pytest

import pipeline_fakes
from sfsa_rag_assistant.graph import run_workflow

contextualize = pipeline_fakes.node_module("contextualize_query")

HISTORY = [
    {"role": "user", "content": "How are HSLA steels made?"},
    {"role": "assistant", "content": "HSLA steels are made by microalloying."},
]


def history_section(prompt):
    return prompt.split("CONVERSATION HISTORY:")[1].split("CURRENT USER QUESTION:")[0]


def test_the_rewrite_prompt_holds_the_earlier_question_and_answer():
    section = history_section(contextualize._build_contextualization_prompt("Only electric arc melting?", HISTORY))

    assert "User: How are HSLA steels made?" in section
    assert "Assistant: HSLA steels are made by microalloying." in section


def test_messages_stay_in_order_and_long_answers_are_shortened():
    history = HISTORY + [{"role": "user", "content": "And cast ones?"}, {"role": "assistant", "content": "x" * 5000}]
    section = history_section(contextualize._build_contextualization_prompt("Why?", history))

    assert section.index("HSLA steels made") < section.index("And cast ones?") < section.index("xxx")
    assert section.count("x") == 300


def test_history_cut_in_the_middle_of_an_exchange_is_accepted():
    section = history_section(contextualize._build_contextualization_prompt("Why?", HISTORY[1:]))

    assert "microalloying" in section


def test_the_whole_pipeline_gives_the_rewriter_the_real_history(fake_pipeline, monkeypatch):
    prompts = []
    real_invoke = pipeline_fakes._Structured.invoke

    def recording_invoke(self, prompt):
        if self.schema.__name__ == "ContextualizedQuery":
            prompts.append(prompt)
        return real_invoke(self, prompt)

    monkeypatch.setattr(pipeline_fakes._Structured, "invoke", recording_invoke)
    run_workflow("Only electric arc melting?", conversation_history=HISTORY)

    assert len(prompts) == 1
    assert "How are HSLA steels made?" in history_section(prompts[0])


@pytest.mark.parametrize("names_its_subject, searched", [(False, "rewritten"), (True, "Best wash for sand molds?")])
def test_a_new_topic_is_searched_for_exactly_as_asked(fake_pipeline, monkeypatch, names_its_subject, searched):
    prompts = []

    def invoke(self, prompt):
        prompts.append(prompt)
        if self.schema.__name__ == "StandaloneCheck":
            return self.schema(names_its_subject=names_its_subject)
        return self.schema(contextualized_query="rewritten")

    monkeypatch.setattr(pipeline_fakes._Structured, "invoke", invoke)
    state = {"user_query": "Best wash for sand molds?", "conversation_history": HISTORY}

    assert contextualize.contextualize_query(state)["contextualized_query"] == searched
    assert "HSLA" not in prompts[0]         # decided without the earlier topic in view
