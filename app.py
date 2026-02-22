import os
from fastapi import FastAPI
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mongodb import MongoDBChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

# Load environment variables from the .env file
load_dotenv()

# Initialize the FastAPI application
app = FastAPI(
    title="Study Bot API",
    description="An AI-powered chatbot API that helps with study topics and remembers context."
)

# 1. Initialize the LLM (Groq)
llm = ChatGroq(
    model="openai/gpt-oss-20b", 
    api_key=os.getenv("GROQ_API_KEY")
)

# 2. Define the System Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful and knowledgeable academic Study Bot. Answer study-related questions clearly and concisely. If a question is not related to academics or learning, politely steer the conversation back to study topics."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

# Create the basic chain
chain = prompt | llm

# 3. Setup MongoDB Memory
def get_message_history(session_id: str):
    """
    Connects to MongoDB and retrieves the chat history for a specific session.
    """
    return MongoDBChatMessageHistory(
        connection_string=os.getenv("MONGO_URI"),
        session_id=session_id,
        database_name="study_bot_db",
        collection_name="chat_histories"
    )

# 4. Wrap the chain with the history logic
bot_with_history = RunnableWithMessageHistory(
    chain,
    get_message_history,
    input_messages_key="question",
    history_messages_key="history",
)

# 5. Define the API Endpoint
@app.get("/chat")
async def chat_endpoint(session_id: str, question: str):
    """
    Accepts a session ID and a user question, processes it through the LLM with context, 
    and returns the response.
    """
    config = {"configurable": {"session_id": session_id}}
    
    # Invoke the bot; this automatically reads from and writes to MongoDB
    response = bot_with_history.invoke(
        {"question": question}, 
        config=config
    )
    
    return {
        "session_id": session_id,
        "bot_response": response.content
    }
