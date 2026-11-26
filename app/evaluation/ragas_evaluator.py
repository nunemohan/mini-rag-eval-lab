
import asyncio

from openai import AsyncOpenAI, OpenAI

from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory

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

        # LLM client for RAGAS evaluation
        self.llm_client = AsyncOpenAI(
            api_key=OPENAI_API_KEY
        )

        self.llm = llm_factory(
            CHAT_MODEL,
            client=self.llm_client
        )

        # Embedding client for embedding-based metrics
        self.embedding_client = OpenAI(
            api_key=OPENAI_API_KEY
        )

        self.embeddings = embedding_factory(
            "openai",
            model=EMBEDDING_MODEL,
            client=self.embedding_client,
            interface="modern"
        )

        # Initialize evaluation metrics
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

        inputs = {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": retrieved_contexts,
            "reference": reference
        }

        scores = {}

        for metric_name, metric in self.metrics.items():

            try:
                result = await metric.ascore(**inputs)

                scores[metric_name] = round(
                    result.value, 4
                )

                print(
                    f"{metric_name}: {scores[metric_name]}"
                )

            except Exception as error:
                print(f"Error evaluating {metric_name}: {error}")
                scores[metric_name] = None

        return scores


if __name__ == "__main__":

    evaluator = RAGASEvaluator()

    test_contexts = [
        "Health insurance policies have an initial waiting period "
        "of 30 days from the policy start date."
    ]

    result = asyncio.run(
        evaluator.evaluate_answer(
            question="What is the initial waiting period?",
            answer="The initial waiting period is 30 days.",
            retrieved_contexts=test_contexts,
            reference="The initial waiting period is 30 days "
                      "from the policy start date."
        )
    )

    print("\nFinal Evaluation Scores:")
    print(result)
