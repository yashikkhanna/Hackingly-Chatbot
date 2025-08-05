from flask import Flask, render_template, request
from src.helper import download_hugging_face_embeddings
from src.prompt import SYSTEM_PROMPT  
from langchain_pinecone import PineconeVectorStore
import google.generativeai as genai
from dotenv import load_dotenv
import os
import logging

# Initialize Flask app and environment
app = Flask(__name__)
load_dotenv()

logging.basicConfig(level=logging.INFO)

# API keys
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
genai.configure(api_key=GOOGLE_API_KEY)

# Embedding + Retriever setup
embeddings = download_hugging_face_embeddings()
index_name = "llmapp"
docsearch = PineconeVectorStore.from_existing_index(index_name=index_name, embedding=embeddings)
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# Unified intent detection
def identifyIntent(query):
    """
    Determines if the query is greeting, assistant, exit, or other.
    """
    try:
        model = genai.GenerativeModel("gemini-1.5-pro-latest")
        prompt = (
            "Classify the user's message into one of the following categories:\n"
            "- 'greeting' (e.g., hello, hi)\n"
            "- 'assistant' (user is asking a medical question or requesting health help)\n"
            "- 'exit' (e.g., thank you, bye, talk later)\n"
            "- 'other' (anything unrelated to the above)\n\n"
            "Respond with only one of: greeting, assistant, exit, other.\n\n"
            f"User message: {query}"
        )
        response = model.generate_content(prompt)
        intent = response.text.strip().lower()
        if intent in ['greeting', 'assistant', 'exit', 'other']:
            return intent
        return 'assistant'  # fallback
    except Exception as e:
        logging.error("Intent detection failed: %s", str(e))
        return 'assistant'

# Gemini content generator
def generate_gemini_response(prompt):
    try:
        model = genai.GenerativeModel("gemini-1.5-pro-latest")
        response = model.generate_content(prompt)
        if response and response.candidates:
            return response.candidates[0].content.parts[0].text.strip()
        else:
            return "⚠️ I'm sorry, I couldn't generate a response."
    except Exception as e:
        logging.error("Gemini API Error: %s", str(e))
        return "⚠️ There was an issue generating a response."

# Routes
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form.get("msg", "").strip()

    if not msg:
        return "⚠️ Please enter a valid query."

    if len(msg) > 500:
        return "⚠️ Query too long. Please keep it under 500 characters."

    logging.info("User Input: %s", msg)

    intent = identifyIntent(msg)
    logging.info("Identified Intent: %s", intent)

    if intent == "greeting":
        return "👋 Hello! I am your medical assistant. How can I help you today?"

    elif intent == "exit":
        return "😊 Feel free to ask me about medical assistance anytime. Thank you for choosing me!"

    elif intent == "other":
        return "⚠️ MediBot assists only with medical or health-related queries. Please rephrase accordingly."

    # Proceed for medical assistant
    retrieved_docs = retriever.get_relevant_documents(msg)
    context = "\n".join([doc.page_content for doc in retrieved_docs]) if retrieved_docs else "No relevant medical information found."

    full_prompt = SYSTEM_PROMPT.format(context=context, query=msg)
    response = generate_gemini_response(full_prompt)

    logging.info("Gemini Response: %s", response)
    return response

# Run server
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
