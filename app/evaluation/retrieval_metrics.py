
def calculate_precision_at_k(retrieved_doc_ids, relevant_doc_ids):

    if not retrieved_doc_ids:
        return 0.0

    relevant_retrieved = set(retrieved_doc_ids) & set(relevant_doc_ids)

    precision = len(relevant_retrieved) / len(retrieved_doc_ids)

    return precision


def calculate_recall_at_k(retrieved_doc_ids, relevant_doc_ids):

    if not relevant_doc_ids:
        return 0.0

    relevant_retrieved = set(retrieved_doc_ids) & set(relevant_doc_ids)

    recall = len(relevant_retrieved) / len(relevant_doc_ids)

    return recall


def evaluate_retrieval(retrieved_documents, relevant_doc_ids):

    retrieved_doc_ids = [
        document["id"] for document in retrieved_documents
    ]

    precision = calculate_precision_at_k(
        retrieved_doc_ids, relevant_doc_ids
    )

    recall = calculate_recall_at_k(
        retrieved_doc_ids, relevant_doc_ids
    )

    return {
        "precision_at_k": precision,
        "recall_at_k": recall
    }
