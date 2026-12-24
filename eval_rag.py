import os
import sys

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.models import OllamaModel
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from rag_bot import ask_bot_with_sources, build_index, MODEL

# The JUDGE: a local AI that grades the bot's answers
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen2.5:7b")
judge = OllamaModel(
    model=JUDGE_MODEL,
    base_url="http://localhost:11434",
    temperature=0,
)

THRESHOLD = 0.7  # a score of 0.7 or higher counts as a pass

# Questions the bot SHOULD be able to answer from the documents
QUESTIONS = [
    "Do you ship to canada?",
    "How much is express shipping?",
    "Do gift cards expire?",
    "My blender arrived broken, what do I do?",
    "When is customer support open?",
]

# CALIBRATION: answers where we already KNOW the right verdict
CONTROLS = [
    {
        "type": "POSITIVE control (correct answer, must PASS)",
        "question": "Do gift cards expire?",
        "answer": "No, gift cards never expire.",
        "should_pass": True,
    },
    {
        "type": "NEGATIVE control (invented details, must FAIL)",
        "question": "How much is express shipping?",
        "answer": (
            "Express shipping costs $12.99 and includes "
            "free gift wrapping and a 10% discount "
            "on your next order."
        ),
        "should_pass": False,
    },
]


def make_metrics():
    faithfulness = FaithfulnessMetric(
        threshold=THRESHOLD, model=judge, async_mode=False
    )
    relevancy = AnswerRelevancyMetric(
        threshold=THRESHOLD, model=judge, async_mode=False
    )
    return faithfulness, relevancy


def evaluate_answer(question, answer, chunks):
    case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=chunks,
    )
    faithfulness, relevancy = make_metrics()
    faithfulness.measure(case)
    relevancy.measure(case)
    return faithfulness, relevancy


# STEP 1: check the judge before trusting it
def calibrate_judge():
    print(f"Calibrating judge: {JUDGE_MODEL}")
    print()
    trustworthy = True
    for c in CONTROLS:
        result = ask_bot_with_sources(c["question"])
        chunks = result[1]
        faith, relev = evaluate_answer(
            c["question"], c["answer"], chunks
        )
        correct = faith.success == c["should_pass"]
        trustworthy = trustworthy and correct
        label = "OK  " if correct else "BAD "
        print(f"{label}  {c['type']}")
        print(f"      Answer: {c['answer']}")
        print(f"      Faithfulness: {faith.score:.2f}")
        print(f"      Judge's reason: {faith.reason}")
        print()
    return trustworthy


# STEP 2: grade the real bot answers
def run_eval():
    build_index()
    if not calibrate_judge():
        print(f"JUDGE NOT TRUSTWORTHY: {JUDGE_MODEL}")
        print("It got a control wrong, so its scores")
        print("would be meaningless. Stopping.")
        sys.exit(1)

    print("Judge passed calibration. Grading the bot.")
    print(f"Bot model: {MODEL}")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Pass mark: {THRESHOLD}")
    print()
    passed = 0

    for q in QUESTIONS:
        result = ask_bot_with_sources(q)
        answer = result[0]
        chunks = result[1]
        faith, relev = evaluate_answer(q, answer, chunks)
        ok = faith.success and relev.success
        passed += ok
        label = "PASS" if ok else "FAIL"
        print(f"{label}  {q}")
        print(f"      Bot said: {answer}")
        print(f"      Faithfulness: {faith.score:.2f}")
        print(f"      Relevancy: {relev.score:.2f}")
        if not faith.success:
            print(f"      Judge's reason: {faith.reason}")
        elif not relev.success:
            print(f"      Judge's reason: {relev.reason}")
        print()

    print(f"Result: {passed}/{len(QUESTIONS)} answers passed")


if __name__ == "__main__":
    run_eval()