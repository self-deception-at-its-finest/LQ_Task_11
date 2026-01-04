from deepeval import assert_test
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from localllmConnection import LocalLLM

def test_correctness_python_creator():
    llm = LocalLLM()
    prompt = "Who created the Python programming language?"

    response = llm.generate(prompt)

    test_case = LLMTestCase(
        input=prompt,
        actual_output=response
    )

    metric = GEval(
        name="Python Author Correctness",
        model=llm,
        criteria="The answer must state that Python was created by Guido van Rossum.",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.6
    )

    assert_test(test_case, [metric])