"""Neutral, entity-bound detail requests that cannot replace a base question."""

import json
import re


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


PROMPTS = {
    "noun": 'Extract up to eight positive entity noun phrases explicitly present in the description, in their original order. Copy exact text spans; omit negated, hypothetical, or uncertain entities. Return only JSON: {"phrases":[...]}.',
    "question": "Ask one short question (under 20 words) about an unknown visible detail that would best distinguish the target image. Use the caption and answered dialogue; do not repeat known details. Return only the question.",
    "rewrite": "Write one complete visual sentence using the initial caption and answered dialogue. Preserve confirmed details, negations, counts, relationships, and corrections. Questions are not evidence; unknown or not-visible answers do not confirm suggested attributes. Do not invent facts. Return only the sentence.",
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def validate_base_question(question):
    if not isinstance(question, str) or not question or question != question.strip():
        raise ValueError("A nonempty, unmodified base question is required")
    if not question.isprintable() or not question.endswith("?") or question.count("?") != 1:
        raise ValueError("The base must be one printable question; do not repair it")
    if len(question.split()) > 20:
        raise ValueError("The base exceeds the fixed total word budget")


def noun_phrases(raw, description):
    try:
        payload = json.loads(raw, object_pairs_hook=unique_object)
        if not isinstance(payload, dict) or set(payload) != {"phrases"}:
            raise ValueError("Invalid noun schema")
        phrases = payload["phrases"]
        if not isinstance(phrases, list) or len(phrases) > 8:
            raise ValueError("Invalid noun count")
        if not all(
            isinstance(phrase, str)
            and phrase == phrase.strip()
            and phrase
            and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", description, re.IGNORECASE)
            for phrase in phrases
        ):
            raise ValueError("Non-exact noun span")
        return list(dict.fromkeys(phrase.lower() for phrase in phrases)), None
    except (ValueError, TypeError, RecursionError):
        return [], "invalid_noun_response_empty_evidence_no_retry"


def question_messages(caption, description, history):
    context = {
        "initial_caption": caption,
        "current_description": description,
        "answered_dialogue": history,
    }
    return [
        {"role": "system", "content": PROMPTS["question"]},
        {"role": "user", "content": canonical(context)},
    ]


def rewrite_messages(caption, history):
    return [
        {"role": "system", "content": PROMPTS["rewrite"]},
        {
            "role": "user",
            "content": canonical({"initial_caption": caption, "answered_dialogue": history}),
        },
    ]


ASPECTS = (
    "overall appearance",
    "clothing and accessories",
    "color and pattern",
    "shape and markings",
    "pose and action",
    "nearby objects",
    "spatial arrangement",
    "background setting",
)
APPEND_PROMPT = (
    "Keep the base question and its subject. Suggest one complementary visible aspect, not a replacement or an answer. "
    "Avoid already known or requested details. Candidate attributes are uncertain hints only. "
    "Copy the entity from the current description. Choose an allowed aspect. "
    'Return JSON {"entity":"...","aspect":"..."}; use two empty strings if unnecessary.'
)
ANSWER_PROMPT = (
    "Answer the main question first, then the extra detail if present, using only visible evidence, in under 30 words. "
    "Do not guess. Say 'not visible' for indeterminate details. Return only the answer."
)


def append_messages(caption, description, history, base_question, evidence):
    context = {
        "initial_caption": caption,
        "current_description": description,
        "answered_dialogue": history,
        "base_question": base_question,
        "allowed_aspects": list(ASPECTS),
        "maximum_entity_words": 4,
        "maximum_total_question_words": 20,
        "remaining_detail_words": max(0, 20 - len(base_question.split()) - 2),
    }
    if evidence:
        context["candidate_attributes"] = evidence
    return [
        {"role": "system", "content": APPEND_PROMPT},
        {"role": "user", "content": canonical(context)},
    ]


def assemble_question(base_question, description, raw):
    result = {
        "question": base_question,
        "base_question": base_question,
        "accepted_append": False,
        "entity": None,
        "aspect": None,
        "reason": "invalid_json",
        "semantic_scope_guaranteed": False,
    }
    try:
        validate_base_question(base_question)
    except ValueError:
        return {**result, "reason": "invalid_base_preserved_without_repair"}
    try:
        payload = json.loads(raw, object_pairs_hook=unique_object)
    except (ValueError, TypeError, RecursionError):
        return result
    if not isinstance(payload, dict) or set(payload) != {"entity", "aspect"}:
        return {**result, "reason": "invalid_schema"}
    entity, aspect = payload["entity"], payload["aspect"]
    if not isinstance(entity, str) or not isinstance(aspect, str):
        return {**result, "reason": "invalid_schema"}
    result.update(entity=entity, aspect=aspect)
    if entity == aspect == "":
        return {**result, "reason": "no_addition_requested"}
    if aspect not in ASPECTS:
        return {**result, "reason": "unknown_aspect"}
    if (
        entity != entity.strip()
        or not re.fullmatch(r"[A-Za-z][A-Za-z '\-]*", entity)
        or len(entity.split()) > 4
    ):
        return {**result, "reason": "invalid_entity_format"}
    if not re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", description, re.IGNORECASE):
        return {**result, "reason": "entity_not_in_current_description"}
    possessive = entity + ("'" if entity.lower().endswith("s") else "'s")
    question = base_question + " Also describe " + possessive + " " + aspect + "."
    if len(question.split()) > 20:
        return {**result, "reason": "total_word_limit"}
    return {
        **result,
        "question": question,
        "accepted_append": True,
        "reason": "appended_structurally",
    }


def answer_messages(image_url, question, history):
    return [
        {"role": "system", "content": ANSWER_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
                {
                    "type": "text",
                    "text": canonical({"question": question, "answered_dialogue": history}),
                },
            ],
        },
    ]


def generate(caption, image_url, complete, retrieve):
    """Generate ten turns and record selection rows separately from the visible QA history."""
    history, turns = [], []
    description = caption
    for _ in range(10):
        base = complete(question_messages(caption, description, history)).strip()
        raw = complete(
            [
                {"role": "system", "content": PROMPTS["noun"]},
                {"role": "user", "content": description},
            ]
        )
        nouns, _ = noun_phrases(raw, description)
        selection = retrieve(nouns, description)
        extra = complete(append_messages(caption, description, history, base, selection.evidence))
        question = assemble_question(base, description, extra)["question"]

        # Only the answering role sees the target. Gallery indices are never
        # passed into any model prompt, including those in subsequent rounds.
        answer = complete(answer_messages(image_url, question, history)).strip()
        history.append({"question": question, "answer": answer})
        description = complete(rewrite_messages(caption, history)).strip()
        turns.append(
            {
                **history[-1],
                "description": description,
                "top50": selection.top50,
                "top4": selection.top4,
            }
        )
    return turns
