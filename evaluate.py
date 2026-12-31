"""Evaluation runner for StudyBuddy AI's RAG retrieval and grounded answering pipeline."""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from guardrails import sanitize_error
from study_service import (
    DEFAULT_MODEL,
    DEFAULT_SCORE_THRESHOLD,
    answer_from_notes,
    create_genai_client,
    get_api_key,
)

EVAL_FILE = Path("eval_questions.json")


def load_eval_questions(path: Path = EVAL_FILE) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError("eval_questions.json must contain a non-empty JSON list.")
    return data


def check_keywords(answer_text: str, expected_keywords: list[str]) -> tuple[list[str], list[str]]:
    lower_answer = (answer_text or "").lower()
    matched = []
    missing = []
    for kw in expected_keywords:
        if kw.lower() in lower_answer:
            matched.append(kw)
        else:
            missing.append(kw)
    return matched, missing


def run_evaluation() -> int:
    api_key = get_api_key()
    if not api_key:
        print("ERROR: GEMINI_API_KEY is missing. Please configure it in your .env file.")
        return 1

    try:
        questions = load_eval_questions()
    except Exception as error:
        print(f"ERROR loading {EVAL_FILE}: {sanitize_error(error, api_key=api_key)}")
        return 1

    try:
        client = create_genai_client(api_key=api_key)
    except Exception as error:
        print(f"ERROR initializing Gemini client: {sanitize_error(error, api_key=api_key)}")
        return 1

    print("=" * 68)
    print("StudyBuddy AI — RAG Evaluation Report")
    print(f"Questions: {len(questions)} | Model: {DEFAULT_MODEL} | Threshold: {DEFAULT_SCORE_THRESHOLD}")
    print("=" * 68)

    passed_count = 0
    topic_stats = defaultdict(lambda: [0, 0])  # [passed, total]
    source_hits = 0
    source_checks = 0

    for idx, item in enumerate(questions, start=1):
        qid = item.get("id", f"q-{idx:02d}")
        topic = item.get("topic", "General")
        question = item["question"]
        expected_keywords = item.get("expected_keywords", [])
        expected_source = item.get("expected_source")
        expect_fallback = bool(item.get("expect_fallback", False))

        topic_stats[topic][1] += 1

        try:
            result = answer_from_notes(
                client,
                question,
                model=DEFAULT_MODEL,
                top_k=3,
                score_threshold=DEFAULT_SCORE_THRESHOLD,
            )
        except Exception as error:
            safe_msg = sanitize_error(error, api_key=api_key)
            print(f"[{qid}] FAIL | {topic} | {question}")
            print(f"       Error: {safe_msg}")
            continue

        answer = result["answer"]
        sources = result["sources"]
        top_score = result["top_score"]

        matched, missing = check_keywords(answer, expected_keywords)
        keywords_ok = len(missing) == 0

        source_ok = True
        if expected_source:
            source_checks += 1
            source_ok = expected_source in sources
            if source_ok:
                source_hits += 1

        fallback_ok = True
        if expect_fallback:
            fallback_ok = not result["covered"]

        test_passed = keywords_ok and source_ok and fallback_ok
        if test_passed:
            passed_count += 1
            topic_stats[topic][0] += 1
            status = "PASS"
        else:
            status = "FAIL"

        print(f"[{qid}] {status} | {topic} | top_score={top_score:.3f} | {question}")
        if not keywords_ok:
            print(f"       Missing keywords: {missing}")
        if expected_source and not source_ok:
            print(f"       Expected source '{expected_source}', got: {sources}")
        if expect_fallback and not fallback_ok:
            print(f"       Expected fallback (not covered), got covered=True with sources={sources}")
        if status == "FAIL":
            preview = answer.replace("\n", " ").strip()[:180]
            print(f"       Answer preview: {preview}")
        elif sources:
            print(f"       Sources: {', '.join(sources)} | Matched: {matched}")
        else:
            print(f"       Fallback matched: {matched}")

    total = len(questions)
    pct = (passed_count / total * 100) if total else 0.0

    print("\n" + "=" * 68)
    print(f"SUMMARY: {passed_count}/{total} passed ({pct:.1f}%)")
    if source_checks:
        print(f"Source attribution accuracy: {source_hits}/{source_checks}")
    print("By topic:")
    for topic, (p, t) in topic_stats.items():
        print(f"  - {topic}: {p}/{t}")
    print("=" * 68)

    return 0 if passed_count == total else 1


if __name__ == "__main__":
    sys.exit(run_evaluation())
