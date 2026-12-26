import json
import time

from deepeval.metrics import AnswerRelevancyMetric, ContextualRecallMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from openai import BadRequestError
from openpyxl import Workbook

import rag
from llm import MODEL, get_client


class GroqJudge(DeepEvalBaseLLM):
    def load_model(self):
        return get_client()

    def generate(self, prompt, schema=None):
        client = self.load_model().with_options(max_retries=8)  # waits out rate limits
        extra = {}
        if schema:
            prompt += f"\n\nReturn only JSON matching this schema:\n{json.dumps(schema.model_json_schema())}"
            extra["response_format"] = {"type": "json_object"}
        for attempt in range(3):
            try:
                reply = client.chat.completions.create(
                    model=MODEL, messages=[{"role": "user", "content": prompt}],
                    temperature=0 if attempt == 0 else 0.3, **extra
                )
                text = reply.choices[0].message.content
                return schema.model_validate_json(text) if schema else text
            except (BadRequestError, ValueError):  # bad JSON: try again
                if attempt == 2:
                    raise

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return MODEL


judge = GroqJudge()
metrics = {
    "answer_relevancy": AnswerRelevancyMetric(model=judge, threshold=0.7, async_mode=False),
    "faithfulness": FaithfulnessMetric(model=judge, threshold=0.7, async_mode=False),
    # Uses the golden answer: did retrieval fetch what was needed?
    "contextual_recall": ContextualRecallMetric(model=judge, threshold=0.7, async_mode=False),
}

with open("golden_dataset.json", encoding="utf-8") as f:
    golden = json.load(f)

book = Workbook()
sheet = book.active
sheet.append(["question", "golden_answer", "actual_answer", *metrics])
totals = {name: [] for name in metrics}

for item in golden:
    text, results = rag.answer(item["question"])
    case = LLMTestCase(
        input=item["question"],
        actual_output=text,
        expected_output=item["answer"],
        retrieval_context=[chunk for chunk, _ in results],
    )
    row = [item["question"], item["answer"], text]
    for name, metric in metrics.items():
        try:
            metric.measure(case)
            totals[name].append(metric.score)
            row.append(round(metric.score, 2))
        except Exception as exc:
            row.append(f"ERROR: {exc}")
    sheet.append(row)
    book.save("test_results.xlsx")  # keep progress if stopped
    print(item["question"], row[3:], flush=True)
    time.sleep(20)  # stay under the per-minute limit

for name, scores in totals.items():
    average = f"{sum(scores) / len(scores):.2f}" if scores else "n/a"
    print(f"{name}: {average} ({len(scores)}/{len(golden)} scored)")