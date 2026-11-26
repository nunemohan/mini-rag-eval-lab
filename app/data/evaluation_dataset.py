from app.data.knowledge_base import KNOWLEDGE_BASE

EVALUATION_DATASET = [
    {
        "id": "Q1",
        "question": "What is the initial waiting period?",
        "ground_truth": "The initial waiting period is 30 days from the policy start date.",
        "relevant_doc_ids": ["DOC001"],
        "reference_contexts": [
            KNOWLEDGE_BASE_CONTEXT := """
            Health insurance policies have an initial waiting period of 30 days
            from the policy start date. During this period, hospitalization
            claims are generally not covered, except for accidental injuries.
            """
        ]
    },
    {
        "id": "Q2",
        "question": "What is the waiting period for pre-existing diseases?",
        "ground_truth": "The waiting period for pre-existing diseases is 36 months.",
        "relevant_doc_ids": ["DOC002"],
        "reference_contexts": [
            """
            Pre-existing diseases have a waiting period of 36 months.
            Coverage starts after completing this period, subject to policy terms.
            """
        ]
    },
    {
        "id": "Q3",
        "question": "How does cashless hospitalization work?",
        "ground_truth": "At network hospitals, the hospital coordinates directly with the insurer for claim approval and settlement.",
        "relevant_doc_ids": ["DOC003"],
        "reference_contexts": [
            """
            Policyholders can claim cashless hospitalization at network
            hospitals. The hospital coordinates directly with the insurance
            company for claim approval and settlement, subject to authorization.
            """
        ]
    },
    {
        "id": "Q4",
        "question": "What are the available sum insured options?",
        "ground_truth": "The available options are Rs. 5 lakh, Rs. 10 lakh and Rs. 20 lakh.",
        "relevant_doc_ids": ["DOC004"],
        "reference_contexts": [
            """
            Health insurance policies offer an annual sum insured of
            Rs. 5 lakh, Rs. 10 lakh, or Rs. 20 lakh depending on the plan.
            """
        ]
    },
    {
        "id": "Q5",
        "question": "What is the policy renewal grace period?",
        "ground_truth": "The renewal grace period is 30 days.",
        "relevant_doc_ids": ["DOC005"],
        "reference_contexts": [
            """
            A grace period of 30 days is provided for renewal.
            Coverage during the grace period is subject to applicable terms.
            """
        ]
    }
]
