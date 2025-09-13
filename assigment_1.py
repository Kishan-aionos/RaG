from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
load_dotenv()

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

history = []
while True:
    x = input("user: ")
    if x.lower() == "exit":
        break
    history.append(HumanMessage(content=x))
    response = llm.invoke(history)
    print(response.content)
    history.append(AIMessage(content=response.content))
