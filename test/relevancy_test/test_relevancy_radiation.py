from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

from localllmConnection import LocalLLM

def test_relevancy_radiation():
    llm = LocalLLM()
    prompt = "What is a radiation?"

    response = llm.generate(prompt)

    test_case = LLMTestCase(input=prompt, actual_output=response)

    metric = AnswerRelevancyMetric(
        threshold=0.7,
        model=llm
    )

    assert_test(test_case, [metric])
