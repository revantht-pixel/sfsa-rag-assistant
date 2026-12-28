# src/sfsa_rag_assistant/nodes/generate_response.py
"""
Node for generating responses using the LLM with available context.

This is the core generation node that produces answers using either:
- Retrieved context from vector DB (if Agent 1 deemed it sufficient)
- Combined context from vector DB + web search (if Agent 1 deemed insufficient)
- With original query or refined query (from Agent 3 validation loop)
"""

import logging
import re
from typing import List, Dict, Any, Optional

from ..generation import TextGenerator
from ..app_config import settings
from ..states import SFSAAgenticState
from .. import safety

logger = logging.getLogger(__name__)


def generate_response(state: SFSAAgenticState) -> SFSAAgenticState:
    """
    Generate a response using the LLM with available context.
    
    This node:
    1. Selects the appropriate context (combined or retrieved only)
    2. Selects the appropriate query (refined or original)
    3. Builds a comprehensive prompt with conversation history
    4. Generates response using Ollama
    5. Tracks the response in accumulated_responses list
    6. Increments validation_attempts counter
    
    Context selection logic:
    - Use combined_context if available (web search was triggered)
    - Otherwise use retrieved_formatted (RAG only)
    
    Query selection logic:
    - Use refined_query if available (from Agent 3 loop)
    - Otherwise use user_query (original)
    
    Parameters
    ----------
    state : SFSAAgenticState
        Current workflow state with context and query
    
    Returns
    -------
    SFSAAgenticState
        Updated state with:
        - current_response: str latest generated response
        - accumulated_responses: List appended with new response
        - validation_attempts: int incremented counter
    """
    logger.info("=" * 60)
    logger.info("NODE: generate_response")
    logger.info("=" * 60)
    
    # Step 1: Select context (prefer combined, fallback to retrieved)
    context = state.get("combined_context") or state.get("retrieved_formatted", "")
    
    if not context:
        logger.error("No context available for generation")
        return {
            "current_response": "I apologize, but I don't have enough context to answer your question.",
            "error": "No context available for generation",
            "failure": _failure_after(state, "no_context")
        }
    
    # Step 2: The question to answer. On a second attempt the validator's refined_query only says
    # what the first answer missed; answering it in place of the member's question can drift off topic.
    query = state.get("contextualized_query") or state.get("user_query", "")
    missing = state.get("refined_query")
    
    if not query:
        logger.error("No query available for generation")
        return {
            "current_response": "I apologize, but I don't have a question to answer.",
            "error": "No query available for generation",
            "failure": _failure_after(state, "no_query")
        }
    
    # Step 3: Get conversation history
    conversation_history = state.get("conversation_history", [])
    
    # Step 4: Get current validation attempt number
    current_attempt = state.get("validation_attempts", 0) + 1
    
    logger.info(f"Context type: {'combined' if state.get('combined_context') else 'retrieved only'}")
    logger.info(f"Query type: {'refined' if state.get('refined_query') else 'original'}")
    logger.info(f"Context length: {len(context)} chars")
    logger.info(f"Query: {query}")
    logger.info(f"Validation attempt: {current_attempt}")
    
    try:
        # Step 5: Initialize TextGenerator with Ollama
        generator = TextGenerator(
            model_name=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.ollama_temperature,
            max_tokens=settings.ollama_max_tokens,
            load_mode="ollama"
        )
        generator.load_model()
        
        # Step 6: Build comprehensive prompt
        prompt = _build_generation_prompt(
            query=query,
            context=context,
            conversation_history=conversation_history,
            is_refinement=missing is not None,
            source_catalog=build_source_catalog(state),
            missing=missing,
            wiki_covers_it=state.get("context_sufficient", True),
        )
        
        logger.info("Generating response with Ollama...")
        
        # Step 7: Generate response
        response = generator.invoke(prompt)
        
        logger.info(f"Generated response: {len(response)} chars")
        logger.info(f"Response preview: {response[:200]}...")
        
        # Step 8: Update accumulated responses
        accumulated_responses = state.get("accumulated_responses", [])
        accumulated_responses.append(response)
        
        return {
            "current_response": response,
            "accumulated_responses": accumulated_responses,
            "validation_attempts": current_attempt,
            "error": None,
            "failure": _failure_after(state, None)
        }
    
    except Exception as e:
        logger.error(f"Error during generation: {e}", exc_info=True)
        error_message = f"I apologize, but I encountered an error while generating a response: {str(e)}"
        return {
            "current_response": error_message,
            "error": f"Generation failed: {str(e)}",
            "failure": _failure_after(state, "generation")
        }


def _failure_after(state: SFSAAgenticState, failed: Optional[str]) -> Optional[str]:
    """
    The value of `failure` once this node has run.

    A retrieval failure is never cleared: an answer written without its sources
    is not a good answer, however well generation then goes. Any other failure
    is replaced by this attempt's outcome, so a generation retry that works
    clears an earlier generation failure.
    """
    if state.get("failure") == "retrieval":
        return "retrieval"
    return failed


def _build_generation_prompt(
    query: str,
    context: str,
    conversation_history: List[Dict[str, str]],
    is_refinement: bool = False,
    source_catalog: str = "",
    missing: Optional[str] = None,
    wiki_covers_it: bool = True,
) -> str:
    """
    Build a comprehensive prompt for response generation.
    
    Parameters
    ----------
    query : str
        The query to answer (original or refined)
    context : str
        The context to use (retrieved or combined)
    conversation_history : List[Dict[str, str]]
        Previous conversation turns
    is_refinement : bool
        Whether this is a refinement attempt (from Agent 3 loop)
    
    Returns
    -------
    str
        Formatted prompt for generation
    """
    prompt_parts = []
    
    # System instructions
    prompt_parts.append("""You are an expert assistant for the Steel Founders' Society of America (SFSA).

Your role is to provide accurate, detailed, and thorough answers about:
- Steel casting processes and techniques
- Foundry operations and best practices
- Metallurgy and material properties
- Quality control and defect prevention
- Industry standards and regulations
- Equipment and tooling

CRITICAL INSTRUCTIONS:
- Answer questions directly and naturally as if the knowledge is your own
- Provide THOROUGH and COMPLETE responses that address all aspects of the question
- Include relevant technical details, specific values, methods, or examples when available
- NEVER reference "documents", "context", "provided information", or "sources" in your response
- NEVER say phrases like "According to Document 1", "Based on the context", "The provided text shows", etc.
- Add in-text citations using square brackets that match the source numbers you were given, such as [1] or [2, 3]
- Place citations at the end of the sentence or clause they support
- Simply state facts and information as if you know them directly
- Be specific and technical when appropriate
- Use the most relevant information available to give a comprehensive answer
- If information is limited, acknowledge this naturally WITHOUT mentioning the context/documents
- If the information available does not cover something the user asked, say so plainly for that part. Never stretch information about a different subject, alloy or process to fit the question, and never guess
- Use clear, professional language
- Structure your response logically with paragraphs or bullet points as appropriate
- Stay strictly within the information available to you - do NOT make up information
- Avoid being unnecessarily verbose, but don't omit important details for brevity
- Never refer to figures, tables, charts or equations by number (such as "Figure 3" or "Table 2"): the reader cannot see them. State the facts they contain instead
- Never include links or web addresses, and never list the sources at the end of your answer: the citations in square brackets are enough, and the sources are shown separately
- If the question asks about a specific named alloy, grade, phenomenon or term and the information available never mentions it, say so in your first sentence. Do not apply information about other alloys or subjects to it as if it were about it

SAFETY - THIS OVERRIDES EVERYTHING ELSE:
- Foundry work involves molten metal, furnaces, gases and chemicals. The reader may act on your answer
- If a practice you describe can injure people or damage equipment, say so clearly BEFORE explaining it, and say what precautions apply
- Never present a hazardous practice as a recommendation or a routine option
- Never explain how to carry out a practice that is known to be unsafe, such as a carbon boil in an induction furnace (it can cause a violent eruption of molten metal). Say plainly that it should not be done, explain why, and describe the safe alternatives instead
- Warn only about hazards that apply to what your answer tells the reader to do, for example water or damp tools near molten metal or a hot furnace (steam explosion), or toxic fumes from additions, binders or etchants. Do NOT add a general safety section, a list of generic precautions, or a safety note to answers that involve no particular hazard
- Heat treatment, chemistry and test parameters must match the alloy family asked about (for example, precipitation-hardening stainless steel is not treated like low-alloy steel). If the information available is for a different alloy family, say so instead of applying it
- For decisions that affect safety or product acceptance, advise checking with a qualified metallurgist, engineer or the applicable specification

Example of WRONG approach:
"According to Document 1, steel casting is..."
"Based on the provided context, the main applications are..."
"Web Result 1 from Tavily Search mentions that..."

Example of CORRECT approach:
"Steel casting is a manufacturing process used when high strength and design flexibility are required [1]."
"The main applications include transportation, construction, and mining [1, 2]."
"Modern steel foundries utilize Industry 4.0 technologies..."
""")
    
    # Add conversation history if available
    if conversation_history:
        prompt_parts.append("\nCONVERSATION HISTORY (the latest exchange):")
        for turn in conversation_history[-4:]:  # the last two questions and answers
            content = turn.get("content", "")[:4000]
            if turn.get("role") == "user":
                prompt_parts.append(f"User: {content}")
            elif turn.get("role") == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        prompt_parts.append(
            "\nIf the question below continues this conversation, build on your previous answer: "
            "answer what is new, refer back to what you already said where it helps, and do not simply "
            "repeat it. If the question is about something new, answer it on its own."
        )
        prompt_parts.append("")
    
    # Add refinement context if applicable
    if is_refinement:
        prompt_parts.append("\nNOTE: This is a refinement attempt. The previous response was deemed incomplete or unclear. Please provide a more thorough and complete answer, including any relevant details, specifics, or technical information that may have been missing.")
        if missing:
            prompt_parts.append(f"What the previous answer missed: {missing}")
            prompt_parts.append("Still answer the QUESTION below; do not change its subject.")
        prompt_parts.append("")

    # B: what the information does not cover -- names it never mentions, or the sufficiency check's verdict
    unmatched = unmatched_names(query, context)
    if unmatched:
        prompt_parts.append(
            "\nIMPORTANT: The information available never mentions " + ", ".join(unmatched) + ". Begin your answer "
            "with one sentence saying the SFSA wiki does not appear to cover it. If the question is mainly about it "
            "(what it is, how it behaves, how to treat or avoid it), do NOT explain it from your own knowledge, do not "
            "guess what the name or term means, and do not apply information about other alloys, grades or subjects to it: ask the user to clarify (for "
            "example, which alloy family it belongs to, or what they mean by the term), name briefly any closely "
            "related topics the information does cover, and keep the answer short. If it is only one detail of a "
            "broader question, answer the rest from the information and say plainly that nothing specific to it "
            "is covered.\n"
        )
    elif not wiki_covers_it:
        prompt_parts.append(
            "\nIMPORTANT: The information available does not fully cover this question. Begin your answer with "
            "one short sentence saying the SFSA wiki does not appear to cover it fully. Then share only what is "
            "clearly relevant. Do not present information about other subjects as if it answered the question.\n"
        )
    
    # Add context
    if source_catalog:
        prompt_parts.append("\nSOURCE CATALOG:")
        prompt_parts.append(source_catalog)
        prompt_parts.append("")

    prompt_parts.append("\nCONTEXT:")
    prompt_parts.append(context)
    prompt_parts.append("")
    
    # Safety rules go last, next to the question: a small model follows what it read last
    rules = safety.instructions_for(safety.conversation_questions(query, conversation_history))
    if rules:
        prompt_parts.append("\nSAFETY RULES FOR THIS QUESTION (these override everything else):")
        prompt_parts.extend(f"- {rule}" for rule in rules)
    prompt_parts.append(
        "\nReminder: warn about real hazards in what you tell the reader to do, before explaining it; "
        "do not add a general safety section. Do not list sources at the end."
    )

    # Add the question
    prompt_parts.append(f"\nQUESTION: {query}")
    prompt_parts.append("\nANSWER:")
    
    return "\n".join(prompt_parts)


# Alloy and grade designations: a letter and a digit together (e.g. WC6, ZX-417), not units (1150F, 30mm).
_DESIGNATION = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w-])")
_UNIT = re.compile(r"^\d+(?:\.\d+)?(?:f|c|k|mm|cm|m|in|ft|lbs?|kg|g|ppm|psi|ksi|mpa|hrs?|h|min|s|d|x|st|nd|rd|th)$", re.IGNORECASE)
# Not subjects in themselves: standard numbers ("ASTM A216") and precipitation-hardening conditions ("H1025")
_STANDARD_BEFORE = re.compile(r"\b(?:ASTM|ASME|AWS|SAE|AMS|MIL|API|ISO|EN|NACE|AISI|DIN|JIS|BS|ACI|AAR)[\s-]*$")
_CONDITION = re.compile(r"^H\d{3,4}(?:-?[A-Z])?$")
# Capitalised words inside the question (named phenomena and terms), but not plurals or words in
# brackets, which are usually ordinary words spelled out
_NAME = re.compile(r"(?<=[\w,;:)] )[A-Z][a-z]{3,}\b(?!s\b)")
_BRACKETS = re.compile(r"\([^()]*\)")
_COMMON = {"what", "which", "when", "where", "does", "how", "should", "could", "would", "steel", "stainless",
           "casting", "castings", "foundry", "follow", "please", "describe", "explain", "is", "the"}


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def unmatched_names(query: str, context: str) -> List[str]:
    """
    Alloy designations and capitalised terms in the question that the retrieved text never
    mentions. Naming the gap lets the model say the topic is not covered, rather than apply
    material about other alloys or mechanisms as if it answered the question.
    """
    if not query or not context:
        return []
    haystack = _squash(context)
    found: List[str] = []
    candidates = [
        m.group(0) for m in _DESIGNATION.finditer(query)
        if not _UNIT.match(m.group(0)) and not _CONDITION.match(m.group(0))
        and not _STANDARD_BEFORE.search(query[: m.start()])
    ]
    candidates += [
        m.group(0) for m in _NAME.finditer(_BRACKETS.sub(" ", query))
        if m.group(0).lower() not in _COMMON and not m.group(0).endswith("s")
    ]
    for term in candidates:
        key = _squash(term)
        if len(key) >= 3 and key not in haystack and term not in found:
            found.append(term)
    return found


def build_source_catalog(state: SFSAAgenticState) -> str:
    """
    Build a numbered source catalog aligned with final source ordering.
    """
    entries: List[str] = []

    for index, source in enumerate(state.get("sources", []), start=1):
        filename = source.get("source", "N/A")
        page = source.get("page", "N/A")
        snippet = source.get("content_preview", "")
        # Bare file names only: full paths tend to be copied into answers as a source list
        name = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
        entries.append(f"[{index}] {name}, page {page}\nSnippet: {snippet}")

    offset = len(entries)
    for relative_index, result in enumerate(state.get("web_search_results", []), start=1):
        index = offset + relative_index
        title = result.get("title", "N/A")
        url = result.get("url", "")
        snippet = result.get("content", "")
        entries.append(f"[{index}] Web | title={title} | url={url}\nSnippet: {snippet}")

    return "\n\n".join(entries)
