from rag import retrieve

question = "What is supervised learning?"

results = retrieve(question, top_k=3)

print("\nRetrieved notes:")

for item in results:
    print("\nSource:", item["source"])
    print("Similarity:", round(item["score"], 3))
    print("Text:", item["text"])