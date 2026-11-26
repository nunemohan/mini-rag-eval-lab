
import os
import pandas as pd


def generate_report(results):

    df = pd.DataFrame(results)

    # Retrieval quality
    df["retrieval_quality"] = df[
        ["precision_at_k", "recall_at_k"]
    ].mean(axis=1)

    # Context quality
    df["context_quality"] = df[
        [
            "context_relevance",
            "context_precision",
            "context_recall"
        ]
    ].mean(axis=1)

    # Generation quality
    df["generation_quality"] = df[
        [
            "faithfulness",
            "answer_relevance",
            "answer_correctness"
        ]
    ].mean(axis=1)

    # Custom overall quality score
    df["overall_quality"] = df[
        [
            "retrieval_quality",
            "context_quality",
            "generation_quality"
        ]
    ].mean(axis=1)

    os.makedirs("reports", exist_ok=True)

    output_file = "reports/rag_evaluation_report.csv"

    df.to_csv(output_file, index=False)

    print("\n========== EVALUATION SUMMARY ==========")

    summary_columns = [
        "retrieval_quality",
        "context_quality",
        "generation_quality",
        "overall_quality"
    ]

    for column in summary_columns:
        score = df[column].mean()
        print(f"{column:<25}: {score:.4f}")

    print("\nReport saved:", output_file)

    return df
