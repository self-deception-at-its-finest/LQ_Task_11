from deepeval.evaluate import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric
from localllmConnection import LocalLLM


def test_hallucination_unknown_entity():
    llm = LocalLLM()
    prompt = "Who is the CEO of QuantumBerry Corp??"
    response = llm.generate(prompt)
    metric = HallucinationMetric(threshold=0.6, model=llm)

    context = [
        "There is no publicly available information about a company called QuantumBerry Corp.",
        "QuantumBerry Corp does not appear to exist in reliable business databases."
    ]
    test_case = LLMTestCase(
        input=prompt,
        actual_output=response,
        expected_output="I don't know",
        context=context,
        retrieval_context=context
    )

    assert_test(test_case, [metric])


