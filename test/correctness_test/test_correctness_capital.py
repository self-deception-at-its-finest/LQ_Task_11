from deepeval import assert_test
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from localllmConnection import LocalLLM

def test_correctness_capital():
    llm = LocalLLM()
    prompt = "What is the capital of Germany?"

    response = llm.generate(prompt)

    test_case = LLMTestCase(
        input=prompt,
        actual_output=response
    )

    metric = GEval(
        name="Germany Capital Correctness",
        model=llm,
        criteria="The answer must state that the capital of Germany is Berlin.",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.6
    )

    assert_test(test_case, [metric])