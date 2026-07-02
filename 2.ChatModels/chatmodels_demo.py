# from langchain_openai import ChatOpenAI
# from langchain_anthropic import ChatAnthropic
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

# chat = ChatGoogleGenerativeAI(model='gemini-2.5-flash')
# chat = ChatAnthropic(model='claude-sonnet-5')
# chat = ChatOpenAI(model='gpt-5')

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    # max_new_tokens=256,
    # temperature=0.7,
)

chat = ChatHuggingFace(llm=llm)

response = chat.invoke("Hello! Who are you?")

print(response.content)