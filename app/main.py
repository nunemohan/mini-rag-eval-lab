
import asyncio

from app.data.evaluation_dataset import EVALUATION_DATASET
from app.rag.retriever import Retriever
from app.rag.generator import Generator

from app.evaluation.retrieval_metrics import evaluate_retrieval
from app.evaluation.ragas_evaluator import RAGASEvaluator
from app.evaluation.report import generate_report


async def run_evaluation():

    print("\n======================================")
    print("       MINI RAG EVALUATION LAB")
    print("======================================")

    # Initialize components once
    retriever = Retriever()
    generator = Generator()
    evaluator = RAGASEvaluator()

    all_results = []

    # Evaluate each test question
    for index, test_case in enumerate(EVALUATION_DATASET, start=1):

        question = test_case["question"]
        reference = test_case["ground_truth"]
        relevant_doc_ids = test_case["relevant_doc_ids"]

        print(f"\n\n========== TEST CASE {index} ==========")
        print("Question:", question)

        # 1. Retrieve documents
        retrieved_documents = retriever.retrieve(question)

        retrieved_doc_ids = [
            doc["id"] for doc in retrieved_documents
        ]

        print("Retrieved Documents:", retrieved_doc_ids)

        # 2. Generate answer
        answer = generator.generate_answer(
            question,
            retrieved_documents
        )

        print("Generated Answer:", answer)

        # 3. Calculate manual retrieval metrics
        retrieval_scores = evaluate_retrieval(
            retrieved_documents,
            relevant_doc_ids
        )

        print("\nRetrieval Metrics:", retrieval_scores)

        # 4. Prepare retrieved contexts
        retrieved_contexts = [
            doc["content"] for doc in retrieved_documents
        ]

        # 5. Execute RAGAS evaluation
        ragas_scores = await evaluator.evaluate_answer(
            question=question,
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            reference=reference
        )

        # 6. Combine results
        result = {
            "test_case_id": test_case["id"],
            "question": question,
            "answer": answer,
            "retrieved_doc_ids": ", ".join(retrieved_doc_ids),
            **retrieval_scores,
            **ragas_scores
        }

        all_results.append(result)

    # 7. Generate final report
    print("\n\nGenerating Evaluation Report...")

    report = generate_report(all_results)

    print("\n========== FINAL REPORT ==========")

    print(
        report[
            [
                "test_case_id",
                "precision_at_k",
                "recall_at_k",
                "faithfulness",
                "answer_correctness",
                "overall_quality"
            ]
        ].to_string(index=False)
    )

    print("\nRAG Evaluation Completed Successfully!")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
