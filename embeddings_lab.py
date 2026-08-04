from dotenv import load_dotenv
from openai import OpenAI
import os
import math
documents = ["fastapi is a modern python framework.",
             "cooking makes life easier.",
             "programming calms my mind and gives joy.",
             "async is used for asyncrnous programming.",
             "genai is in huge demand.",
             "i love to ride motorcycles.",
             "repetion beats mastery"]
embedded_documents = []
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
response = client.embeddings.create(model="text-embedding-3-small",input=documents)
embedding = [item.embedding for item in response.data]
embedded_documents.append(embedding)
print(embedded_documents[0])
top_k = 3
while True:
    choice = input("enter ur choice:")
    if choice == "search":
        search = input("input ur query")
    if choice == "add":
        new_document = input("enter the document")
        response = client.embeddings.create(model="text-embedding-3-small",input=new_document)
        new_embedding = response.data[0].embedding
        documents.append(new_document)
        embedded_documents.append(new_embedding)
    if choice == "list":
        for document,embedding in zip(documents,embedded_documents):
            print(document,embedding)
    if choice == "stats":
        print(f"documents : {len(documents)}" )
        print(f" embeddings: {len(embedded_documents)}")
        print(top_k)
    if choice == "exit":
        print("goodbye")
        break
    response = client.embeddings.create(model="text-embedding-3-small",input=search)
    search_embedding = response.data[0].embedding
    def dot_product(vector1,vector2):
        dot = sum(x*y for x,y in zip(vector1,vector2))
        return dot
    def magnitude(vector):
        mag = sum(value**2 for value in vector)
        return mag
    def cosine_similarity(vector1,vector2):
        dot_val = dot_product(vector1,vector2)
        mag_val = magnitude((vector1,vector2))
        return dot_val / mag_val
    results = []
    for document,embedding in zip(documents,embedded_documents):
        score = cosine_similarity(search_embedding,embedding)
        results.append((document,score))
        results.sort(reverse=True)
        top_document,top_score = results[0]
        print("top documents and vectors")
        for top_document,top_score in results[:top_k]:
            print(top_document,top_score)
        
