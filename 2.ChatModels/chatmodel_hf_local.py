from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline(
    model_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=1000,
    temperature=0.5,
)

chat = ChatHuggingFace(llm=llm)

response = chat.invoke("Hello! Who are you?")

print(response.content)

