
import asyncio

from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from ragas.metrics.collections import (
    ContextRelevance,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy,
    AnswerCorrectness,
)

from app.config import (
    OPENAI_API_KEY,
    CHAT_MODEL,
    EMBEDDING_MODEL,
)


class RAGASEvaluator:

    def __init__(self):

        # 1. Initialize asynchronous OpenAI client
        self.client = AsyncOpenAI(
            api_key=OPENAI_API_KEY
        )

        # 2. Initialize RAGAS evaluation LLM
        self.llm = llm_factory(
            CHAT_MODEL,
            client=self.client
        )

        # 3. Initialize RAGAS embeddings
        self.embeddings = embedding_factory(
            "openai",
            model=EMBEDDING_MODEL,
            client=self.client
        )

        # 4. Initialize evaluation metrics
        self.metrics = {

            "context_relevance": ContextRelevance(
                llm=self.llm
            ),

            "context_precision": ContextPrecision(
                llm=self.llm
            ),

            "context_recall": ContextRecall(
                llm=self.llm
            ),

            "faithfulness": Faithfulness(
                llm=self.llm
            ),

            "answer_relevance": AnswerRelevancy(
                llm=self.llm,
                embeddings=self.embeddings
            ),

            "answer_correctness": AnswerCorrectness(
                llm=self.llm,
                embeddings=self.embeddings
            )
        }

    async def evaluate_answer(
        self,
        question,
        answer,
        retrieved_contexts,
        reference
    ):

        # 5. Metric-specific input mapping
        metric_inputs = {

            "context_relevance": {
                "user_input": question,
                "retrieved_contexts": retrieved_contexts
            },

            "context_precision": {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": retrieved_contexts
            },

            "context_recall": {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": retrieved_contexts
            },

            "faithfulness": {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": retrieved_contexts
            },

            "answer_relevance": {
                "user_input": question,
                "response": answer
            },

            "answer_correctness": {
                "user_input": question,
                "response": answer,
                "reference": reference
            }
        }

        # 6. Execute evaluation
        scores = {}

        print("\nStarting RAGAS Evaluation...\n")

        for metric_name, metric in self.metrics.items():

            try:

                result = await metric.ascore(
                    **metric_inputs[metric_name]
                )

                score = round(result.value, 4)

                scores[metric_name] = score

                print(f"{metric_name}: {score}")

            except Exception as error:

                print(f"Error evaluating {metric_name}: {error}")

                scores[metric_name] = None

        return scores


# 7. Standalone execution for testing
async def main():

    evaluator = RAGASEvaluator()

    test_contexts = [
        """
        Health insurance policies have an initial waiting period
        of 30 days from the policy start date.

        During this period, hospitalization claims are generally
        not covered, except for accidental injuries.
        """
    ]

    question = "What is the initial waiting period?"

    answer = "The initial waiting period is 30 days."

    reference = (
        "The initial waiting period is 30 days "
        "from the policy start date."
    )

    scores = await evaluator.evaluate_answer(
        question=question,
        answer=answer,
        retrieved_contexts=test_contexts,
        reference=reference
    )

    print("\n========== FINAL RAGAS REPORT ==========")

    for metric, score in scores.items():

        print(f"{metric:<25}: {score}")

    print("========================================")


if __name__ == "__main__":

    asyncio.run(main())
