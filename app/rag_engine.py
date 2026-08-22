import os
import time
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from vector_engine import VectorEngine
from dotenv import load_dotenv

from config import CHROMA_DB_PATH, LLM_MODEL, LLM_TEMPERATURE, RAG_CONTEXT_TOP_K

load_dotenv()

LLM_MAX_RETRIES = 3
LLM_RETRY_BACKOFF_SECONDS = 2  # doubled on each retry

class RAGEngine:
    def __init__(self):
        self.v_engine = VectorEngine(db_path=CHROMA_DB_PATH)

        # I am using llama-3.3-70b-versatile model, which is a powerful model
        self.llm = ChatGroq(
            temperature=LLM_TEMPERATURE, # 0: For more deterministic answers
            model_name=LLM_MODEL,
            groq_api_key=os.getenv("GROQ_API_KEY")
        )

    def generate_report(self, query):
        # 1st step: Retrieve relevant reviews using hybrid retrieval (BM25 + dense
        # fusion + cross-encoder reranking) so the LLM's context is built from the
        # most precise evidence available, not just raw cosine similarity.
        search_results = self.v_engine.hybrid_search(query, n_results=RAG_CONTEXT_TOP_K)
        context = "\n".join(search_results['documents'][0]) # It will join the retrieved reviews into a single string to provide as context to the LLM.
        
        # 2nd step: Prompt Engineering (Giving a role to the LLM)
        prompt = ChatPromptTemplate.from_messages([
            ("system", """
            You are a Principal Product Analytics Lead at a global fashion e-commerce company (Zara / H&M scale).
            Your responsibility is to analyze real customer feedback and convert it into actionable product, UX, and supply-chain insights.
            You NEVER guess. You ONLY use the provided reviews as evidence.
            If evidence is insufficient, explicitly say "INSUFFICIENT DATA".
            You think like a mix of:
            - Product Manager
            - Data Scientist
            - Customer Experience Lead
            """),
            ("user", """
            You are given real customer reviews retrieved from a vector database.
            Your task is to produce a structured business intelligence report.
            ### RULES:
            - Only use information from Customer Reviews
            - Always support insights with direct evidence (quotes)
            - Do NOT be generic
            - Focus on root causes, not symptoms
            - Prioritize issues by impact frequency

            ---
             
            ### OUTPUT FORMAT (STRICT):

            ## 1. Executive Summary
            (2-3 sentences max, high-level insight)

            ## 2. Core Problems (Ranked)
            For each problem:
            - Problem Name:
            - Evidence (quotes from reviews):
            - Frequency signal (low/medium/high):
            - Impact explanation:

            ## 3. Root Cause Analysis
            - What is causing these issues internally? (fit, sizing system, fabric, design, etc.)

            ## 4. Action Plan
            Split into:
            - Product changes:
            - Design improvements:
            - Operational / supply chain fixes:

            ## 5. Customer Sentiment Overview
            - Positive / Negative / Neutral trend
            - Key emotional signals (frustration, excitement, disappointment)

            ---
            Based on the following customer reviews, please:
            1. Identify the core problem.
            2. Suggest a concrete action for the production team.
            3. Summarize the general sentiment.

            Customer Reviews:
            {context}

            Question: {query}
            """)
        ])

        # 3rd step: Create and Run the Chain
        chain = prompt | self.llm
        # invoke means to run the chain with the given input: pass context and query to the
        # prompt, which passes it to the LLM, and get the response back.
        # Retried with backoff since Groq calls can hit transient rate-limit/network errors -
        # without this, a single blip would fail the whole report generation.
        last_error = None
        for attempt in range(LLM_MAX_RETRIES):
            try:
                response = chain.invoke({"context": context, "query": query})
                return response.content
            except Exception as e:
                last_error = e
                if attempt < LLM_MAX_RETRIES - 1:
                    time.sleep(LLM_RETRY_BACKOFF_SECONDS * (2 ** attempt))
        raise last_error

if __name__ == "__main__":
    rag = RAGEngine()

    question = "What are the main complaints about dress sizes?"
    print(f"\nAsking question: {question}")

    report = rag.generate_report(question)

    print("\n" + "="*50)
    print("LLM ANALYSIS REPORT")
    print("="*50)
    print(report)