from LLM import LLM
from Tool import ToolRegistry
from SimpleAgent import SimpleAgent
from ReActAgent import ReActAgent
from evaluation.benchmarks.bfcl.bfcl_evaluation_tool import BFCLEvaluationTool

llm = LLM()
#tool_registry = ToolRegistry()
#agent = SimpleAgent(name="test-BFCL", llm=llm, tool_registry=tool_registry)
agent = ReActAgent(name="test-BFCL", llm=llm)

tool = BFCLEvaluationTool()

results = tool.run(agent)

print(f"准确率: {results['overall_accuracy']:.2%}")
print(f"正确数: {results['correct_samples']}/{results['total_samples']}")