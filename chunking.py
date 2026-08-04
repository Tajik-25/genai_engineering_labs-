from dotenv import load_dotenv
from openai import OpenAI
import os
import math
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
documents = """
fastapi is a modern python web framework

fastapi supports asynchronous programming

jwt is used for authentication

jwt consists of header,payload and signature

embedding converts text into vectors

cosinse similarity compares vector direction

rag retrives relevant chunks before generation

sqlalchemy is a python orm

alembic handles database migration

streaming returns token one by one
"""
chunks = documents.split("\n\n")
chunks_embedded = []
response = client.embeddings.create(model="text-embedding-3-small",input=chunks)
chunks_embedded = [item.embedding for item in response.data]
def dot_product(vector1,vector2):
    dot = sum(x*y for x,y in zip(vector1,vector2))
    return dot
def magnitude(vector):
    mag =math.sqrt( sum(value ** 2 for value in vector))
    return mag
def cosine_similarity(vector1,vector2):
    dot_val = dot_product(vector1,vector2)
    mag_val = magnitude(vector1) * magnitude(vector2)
    return dot_val / mag_val
query = input("enter a question:")
response = client.embeddings.create(model="text-embedding-3-small",input=query)
query_embedding = response.data[0].embedding
results = []
for chunk,embedding in zip(chunks,chunks_embedded):
    score = cosine_similarity(query_embedding,embedding)
    results.append((score,chunk))
results.sort(reverse=True)
Top_k = 3
print(" Top results \n")
for score,chunk in results[:Top_k]:
    print(f"score : {score:.4f}")
    print(chunk)
    print("-"*40)
if results[0][0] < 0.5:
        print("no relevant chunk found")
else:
        for score,chunk in results[:Top_k]:
            print(score)
            print(chunk)