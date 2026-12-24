import math
import ollama

# Turn a sentence into a list of numbers that represents its meaning
def embed(text):
    return ollama.embed(model="nomic-embed-text", input=text)["embeddings"][0]

# Compare two lists of numbers: closer to 1.0 = more similar meaning
def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    size_a = math.sqrt(sum(x * x for x in a))
    size_b = math.sqrt(sum(x * x for x in b))
    return dot / (size_a * size_b)

sentences = [
    "Items can be returned within 30 days with a receipt.",
    "Standard shipping takes 5-7 business days.",
    "Support is open Monday to Friday, 9am to 5pm.",
    "The World Cup final was played in Qatar.",
]

question = "Can I send back a shirt I bought last week?"

q_vec = embed(question)
print("Question:", question)
print("Numbers per sentence:", len(q_vec))
print()

for s in sentences:
    score = similarity(q_vec, embed(s))
    print(f"{score:.3f}  {s}")