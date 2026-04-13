from dotenv import load_dotenv
from pathlib import Path
import os
import asyncio

dotenv_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=dotenv_path)

import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.dataset_schema import SingleTurnSample

# Configure LlamaIndex
Settings.llm = Anthropic(
    model="claude-haiku-4-5-20251001",
    api_key=os.getenv("ANTHROPIC_API_KEY")
)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = chroma_client.get_collection("campaign_docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
index = VectorStoreIndex.from_vector_store(vector_store)
query_engine = index.as_query_engine(similarity_top_k=5)

# Test questions
questions = [
    "What era is the campaign set in?",
    "What are the three major locations of the campaign?",
    "What is the name of the major human antagonist of the campaign?",
    "What are the rules related to possession by the djinn Panna?",
    "What are the rules for radiation poisoning?",
    "What are the main mythos gods involved in the campaign?",
    "What involvement do the Mi-Go have if any?",
    "What rifles do the Indian Army use at the time of the campaign?",
    "Are military player-characters advised for this campaign?",
    "What edition of Call of Cthulhu is this campaign written for?",
]

# Ground truth answers
ground_truths = [
    "The campaign is set in the Victorian era, specifically the late 19th century.",
    "The three major locations are England, India, and Syria.",
    "The major human antagonist is Assadin.",
    (
        "Possession by Panna the djinn occurs through spirit combat — repeated opposed POW rolls "
        "where each success causes the opponent to lose 1D6 Magic Points. If the investigator is "
        "reduced to zero MPs they lose consciousness until they recover 1MP. If Panna initiated "
        "combat out of amorous intent rather than obligation, she visits the investigator every "
        "night while they sleep, draining all MPs and causing 0/1D4 SAN loss each morning. The "
        "investigator may attempt nightly POW rolls to resist."
    ),
    (
        "Radiation exposure is determined by a CON roll within the radiation radius. A regular "
        "success causes mild exposure — nausea and vomiting after 1d6 hours, a penalty die on "
        "physical rolls, heals after 1d6 days. Failure causes acute exposure — nausea, fever, "
        "hair loss, loss of 1D6 APP, CON checks every 24 hours with failure meaning permanent "
        "loss of 1 HP and 1 CON. A fumble causes severe exposure — immediate collapse, loss of "
        "1D3 HP per day, loss of 1 CON per day, death in 1d6 days unless a Hard CON roll is made."
    ),
    "The main mythos gods are Azathoth the Daemon Sultan and Nyarlathotep.",
    "The Mi-Go are involved as servants and allies of the cult.",
    "The Indian Army uses the Martini-Henry rifle at the time of the campaign.",
    "Military player-characters are not specifically advised against but the campaign suits civilian investigators.",
    "The campaign is written for Call of Cthulhu 7th edition.",
]

# Run queries and collect results
answers = []
contexts = []

for question in questions:
    response = query_engine.query(question)
    answers.append(str(response))
    contexts.append([node.text for node in response.source_nodes])

# Configure RAGAS
ragas_llm = LangchainLLMWrapper(ChatAnthropic(model="claude-haiku-4-5-20251001"))
ragas_embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5"))

metrics = [
    Faithfulness(llm=ragas_llm),
    AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
    ContextPrecision(llm=ragas_llm),
    ContextRecall(llm=ragas_llm),
]

async def run_evaluation():
    results = {m.name: [] for m in metrics}

    for i in range(len(questions)):
        print(f"Evaluating question {i+1}/{len(questions)}...")
        sample = SingleTurnSample(
            user_input=questions[i],
            response=answers[i],
            retrieved_contexts=contexts[i],
            reference=ground_truths[i]
        )
        for m in metrics:
            score = await m.single_turn_ascore(sample)
            results[m.name].append(score)

    return {k: round(sum(v)/len(v), 4) for k, v in results.items()}

result = asyncio.run(run_evaluation())
print(result)