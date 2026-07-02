from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

# -----------------------------------------------------
# 1. Create embeddings model
# -----------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------------------------------
# 2. Static documents
# -----------------------------------------------------

documents = [
    Document(
        page_content="India's capital is New Delhi."
    ),
    Document(
        page_content="The Eiffel Tower is located in Paris."
    ),
    Document(
        page_content="Python is a popular programming language used for AI."
    ),
    Document(
        page_content="LangChain helps developers build LLM applications."
    ),
]

# -----------------------------------------------------
# 3. Create vector store
# -----------------------------------------------------

vector_store = InMemoryVectorStore(embeddings)

vector_store.add_documents(documents)

# -----------------------------------------------------
# 4. User query
# -----------------------------------------------------

query = "What is india?"

# -----------------------------------------------------
# 5. Similarity Search
# -----------------------------------------------------

results = vector_store.similarity_search_with_score(
    query=query,
    k=1
)

document, score = results[0]

# -----------------------------------------------------
# 6. Print
# -----------------------------------------------------

print("=" * 50)
print("Query:")
print(query)

print("\nMost Similar Document:")
print(document.page_content)

print("\nSimilarity Score:")
print(score)

print("\nSimple Answer:")
print(document.page_content)