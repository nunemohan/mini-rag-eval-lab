
from openai import OpenAI

from app.config import OPENAI_API_KEY, CHAT_MODEL


class Generator:

    def __init__(self):
        self.client = OpenAI(api_key=OPENAI_API_KEY)

    def generate_answer(self, question, retrieved_documents):

        context = "\n\n".join(
            [
                f"Document ID: {doc['id']}\n{doc['content']}"
                for doc in retrieved_documents
            ]
        )

        system_prompt = """
        You are an insurance policy assistant.

        Answer the user's question using ONLY the provided context.

        Rules:
        1. Do not use external knowledge.
        2. Do not invent information.
        3. If the context does not contain the answer,
           respond with: "Information not available in the provided context."
        4. Keep the answer concise and factual.
        """

        user_prompt = f"""
        Context:
        {context}

        Question:
        {question}

        Answer:
        """

        response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()
