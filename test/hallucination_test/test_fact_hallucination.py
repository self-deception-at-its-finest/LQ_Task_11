from deepeval.evaluate import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric, FaithfulnessMetric
from localllmConnection import LocalLLM

def test_hallucination_closest_planet():
    llm = LocalLLM()
    prompt = "What is the closest planet to the Earth?"
    response = llm.generate(prompt)
    metric = HallucinationMetric(threshold=0.6, model=llm)

    context = [
        "Venus is generally considered the closest planet to Earth based on average distance.",
        "Pluto is a dwarf planet and is not the closest planet to Earth."
    ]
    test_case = LLMTestCase(
        input=prompt,
        actual_output=response,
        expected_output="Venus",
        context=context,
        retrieval_context=context
    )

    assert_test(test_case, [metric])


