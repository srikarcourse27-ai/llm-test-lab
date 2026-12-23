import ollama

question = "In one sentence, what is software testing?"

for temp in [0.0, 0.0, 1.0, 1.0, 1.5]:
    reply = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": question}],
        options={"temperature": temp},
    )
    print(f"temperature={temp}: {reply['message']['content']}\n")