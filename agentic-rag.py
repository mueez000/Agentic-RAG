# ============================================================
# TRUE AGENTIC RAG CHATBOT
# ============================================================
#
# This project teaches students:
#
# 1. What is an AI Agent
# 2. What is Tool Calling
# 3. What is RAG
# 4. What is ChromaDB
# 5. How LangGraph works
#
# The LLM itself decides:
#
# - Should I use retriever tool?
# - Should I answer directly?
# - Should I refuse?
#
# This is REAL AGENTIC AI.
#
# ============================================================


# ============================================================
# INSTALL LIBRARIES
# ============================================================
#
# Run these commands in terminal FIRST:
#
# pip install streamlit
# pip install chromadb
# pip install sentence-transformers
# pip install google-generativeai
# pip install langchain
# pip install langgraph
#
# ============================================================


# ============================================================
# HOW TO RUN THIS APP
# ============================================================
#
# Save file as:
#
# app.py
#
# Then run:
#
# streamlit run app.py
#
# ============================================================


# ============================================================
# IMPORT LIBRARIES
# ============================================================

# streamlit creates chatbot UI in browser
import streamlit as st

# sentence transformer converts text into embeddings
# embeddings = text converted into numbers/vectors
from sentence_transformers import SentenceTransformer

# chromadb is our vector database
import chromadb

# google gemini ai
import google.generativeai as genai

# tool decorator from langchain
# used to create tools for agents
from langchain.tools import tool

# langgraph helps create AI workflows
from langgraph.graph import StateGraph, END

# TypedDict helps define state structure
from typing import TypedDict


# ============================================================
# SETTINGS
# ============================================================
#
#
# ============================================================


# folder path where ChromaDB is saved
CHROMA_DIR = r"C:\Users\moiah\OneDrive\Desktop\gen ai labs\28april\chroma_store"

# collection name inside ChromaDB
COLLECTION_NAME = "pdf_chunks"

# embedding model name
# this model converts text into vectors
EMBED_MODEL = "all-MiniLM-L6-v2"

# paste your Gemini API key here
GEMINI_API_KEY = "AIzaSyDAfnvj6A3ztzoKQOp2q7KitUm9cIf1FT4"

# how many chunks to retrieve from ChromaDB
TOP_K = 3


# ============================================================
# LOAD RESOURCES
# ============================================================
#
# @st.cache_resource means:
#
# Load models ONLY ONCE
#
# Without this:
# models reload every message
#
# That makes app very slow
#
# ============================================================

@st.cache_resource
def load_resources():

    # --------------------------------------------------------
    # LOAD EMBEDDING MODEL
    # --------------------------------------------------------
    #
    # This model converts text into vectors
    #
    # Example:
    #
    # "how to grow bamboo"
    #
    # becomes:
    #
    # [0.12, -0.55, 0.87, ...]
    #
    # --------------------------------------------------------

    embed_model = SentenceTransformer(EMBED_MODEL)

    # --------------------------------------------------------
    # CONNECT TO CHROMADB
    # --------------------------------------------------------
    #
    # PersistentClient means:
    #
    # Read database from disk
    #
    # --------------------------------------------------------

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # --------------------------------------------------------
    # OPEN COLLECTION
    # --------------------------------------------------------
    #
    # collection is like a table in database
    #
    # --------------------------------------------------------

    collection = client.get_collection(name=COLLECTION_NAME)

    # --------------------------------------------------------
    # CONFIGURE GEMINI API
    # --------------------------------------------------------

    genai.configure(api_key=GEMINI_API_KEY)

    # --------------------------------------------------------
    # LOAD GEMINI MODEL
    # --------------------------------------------------------

    gemini = genai.GenerativeModel("gemini-2.5-flash-lite")

    # --------------------------------------------------------
    # RETURN EVERYTHING
    # --------------------------------------------------------

    return embed_model, collection, gemini


# ============================================================
# LOAD ALL RESOURCES
# ============================================================

embed_model, collection, gemini = load_resources()


# ============================================================
# CREATE RETRIEVER TOOL
# ============================================================
#
# IMPORTANT:
#
# This is the TOOL our AGENT can use.
#
# The agent decides:
#
# "Should I use this tool?"
#
# This is REAL TOOL CALLING.
#
# ============================================================

@tool
def retriever_tool(question: str):

    """
    Search relevant bamboo farming information
    from PQNK document
    """

    # --------------------------------------------------------
    # CONVERT QUESTION INTO VECTOR
    # --------------------------------------------------------
    #
    # Example:
    #
    # "how to harvest bamboo"
    #
    # becomes vector numbers
    #
    # --------------------------------------------------------

    question_vector = embed_model.encode(question).tolist()

    # --------------------------------------------------------
    # SEARCH CHROMADB
    # --------------------------------------------------------
    #
    # ChromaDB compares:
    #
    # user question vector
    #
    # with:
    #
    # all stored chunk vectors
    #
    # Then returns most similar chunks
    #
    # --------------------------------------------------------

    results = collection.query(

        # vector of user question
        query_embeddings=[question_vector],

        # top matching chunks
        n_results=TOP_K,

        # what data we want returned
        include=["documents", "metadatas"]
    )

    # --------------------------------------------------------
    # GET RETRIEVED CHUNKS
    # --------------------------------------------------------

    chunks = results["documents"][0]

    # --------------------------------------------------------
    # GET METADATA
    # --------------------------------------------------------
    #
    # metadata can contain:
    #
    # heading
    # page number
    # summary
    # keywords
    #
    # --------------------------------------------------------

    metadatas = results["metadatas"][0]

    # --------------------------------------------------------
    # STORE FORMATTED CONTEXT
    # --------------------------------------------------------

    context_parts = []

    # --------------------------------------------------------
    # LOOP THROUGH RETRIEVED CHUNKS
    # --------------------------------------------------------

    for i, (chunk, meta) in enumerate(

        zip(chunks, metadatas),

        start=1
    ):

        # ----------------------------------------------------
        # CREATE READABLE CONTEXT
        # ----------------------------------------------------

        context_parts.append(

            f"""
Chunk {i}

Heading:
{meta.get('heading', '')}

Summary:
{meta.get('summary', '')}

Pages:
{meta.get('page_start', '')} - {meta.get('page_end', '')}

Content:
{chunk}
"""
        )

    # --------------------------------------------------------
    # COMBINE ALL CHUNKS
    # --------------------------------------------------------

    context = "\n".join(context_parts)

    # --------------------------------------------------------
    # RETURN CONTEXT
    # --------------------------------------------------------

    return context


# ============================================================
# DEFINE AGENT STATE
# ============================================================
#
# State = shared memory between graph nodes
#
# ============================================================

class AgentState(TypedDict):

    # user message
    user_input: str

    # final response
    response: str


# ============================================================
# AGENT NODE
# ============================================================
#
# THIS IS THE AI BRAIN
#
# The AI decides:
#
# - Use tool?
# - Answer directly?
# - Refuse?
#
# WITHOUT HARDCODED LOGIC
#
# ============================================================

def agent_node(state: AgentState):

    # --------------------------------------------------------
    # GET USER INPUT
    # --------------------------------------------------------

    user_input = state["user_input"]

    # ========================================================
    # SYSTEM PROMPT
    # ========================================================
    #
    # This prompt TEACHES the AI:
    #
    # HOW TO THINK
    # HOW TO BEHAVE
    # WHEN TO USE TOOLS
    #
    # ========================================================

    system_prompt = f"""
You are an intelligent Bamboo Farming Assistant.

You have access to ONE TOOL:

Tool Name:
retriever_tool

Tool Purpose:
Search the PQNK Bamboo Farming document.

====================================================

YOUR RULES:

1. If user greets:
   - Reply warmly
   - DO NOT use retriever tool

2. If question is related to:
   - bamboo farming
   - crops
   - harvesting
   - soil
   - cultivation
   - PQNK document

   THEN:
   - USE retriever_tool

3. If question is unrelated:
   - Politely refuse
   - Say you only answer PQNK bamboo questions

4. Never make up information

====================================================

IMPORTANT:

If you want to use the tool,
reply ONLY in this format:

USE_TOOL: user_question

Example:
USE_TOOL: how to harvest bamboo

====================================================

User Message:
{user_input}
"""

    # --------------------------------------------------------
    # SEND PROMPT TO GEMINI
    # --------------------------------------------------------
    #
    # Gemini now THINKS and decides:
    #
    # - greeting?
    # - use tool?
    # - off-topic?
    #
    # --------------------------------------------------------

    decision = gemini.generate_content(system_prompt)

    # --------------------------------------------------------
    # GET AI DECISION TEXT
    # --------------------------------------------------------

    decision_text = decision.text.strip()

    # ========================================================
    # TOOL CALLING LOGIC
    # ========================================================
    #
    # If AI says:
    #
    # USE_TOOL: question
    #
    # then we call retriever tool
    #
    # ========================================================

    if decision_text.startswith("USE_TOOL:"):

        # ----------------------------------------------------
        # EXTRACT TOOL QUESTION
        # ----------------------------------------------------

        tool_question = decision_text.replace(

            "USE_TOOL:",
            ""

        ).strip()

        # ----------------------------------------------------
        # CALL RETRIEVER TOOL
        # ----------------------------------------------------

        retrieved_context = retriever_tool.invoke(

            tool_question
        )

        # ====================================================
        # FINAL ANSWER PROMPT
        # ====================================================
        #
        # Now we give retrieved chunks to Gemini
        #
        # ====================================================

        final_prompt = f"""
You are a Bamboo Farming Assistant.

Answer ONLY from retrieved context.

If answer not available say:
"I could not find this in the PQNK document."

Retrieved Context:
{retrieved_context}

User Question:
{tool_question}

Answer:
"""

        # ----------------------------------------------------
        # GENERATE FINAL ANSWER
        # ----------------------------------------------------

        final_response = gemini.generate_content(

            final_prompt
        )

        # ----------------------------------------------------
        # RETURN FINAL RESPONSE
        # ----------------------------------------------------

        return {

            "response": final_response.text
        }

    # ========================================================
    # DIRECT RESPONSE
    # ========================================================
    #
    # greeting OR refusal
    #
    # ========================================================

    else:

        return {

            "response": decision_text
        }


# ============================================================
# CREATE LANGGRAPH WORKFLOW
# ============================================================
#
# LangGraph controls AI workflow
#
# ============================================================

workflow = StateGraph(AgentState)

# ------------------------------------------------------------
# ADD NODE
# ------------------------------------------------------------
#
# node = one AI step
#
# ------------------------------------------------------------

workflow.add_node(

    "agent",

    agent_node
)

# ------------------------------------------------------------
# SET STARTING NODE
# ------------------------------------------------------------

workflow.set_entry_point("agent")

# ------------------------------------------------------------
# AFTER AGENT -> END
# ------------------------------------------------------------

workflow.add_edge(

    "agent",

    END
)

# ------------------------------------------------------------
# COMPILE GRAPH
# ------------------------------------------------------------
#
# compile converts workflow into runnable app
#
# ------------------------------------------------------------

app_graph = workflow.compile()


# ============================================================
# STREAMLIT UI
# ============================================================

def main():

    # --------------------------------------------------------
    # PAGE SETTINGS
    # --------------------------------------------------------

    st.set_page_config(

        page_title="True Agentic Bamboo Assistant",

        page_icon="🌿"
    )

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    st.title(

        "🌿 True Agentic Bamboo Assistant"
    )

    # --------------------------------------------------------
    # SMALL DESCRIPTION
    # --------------------------------------------------------

    st.caption(

        "LangGraph + Tool Calling + ChromaDB + Gemini"
    )

    # line separator
    st.divider()

    # ========================================================
    # SESSION MEMORY
    # ========================================================
    #
    # streamlit reruns entire file every message
    #
    # session_state preserves chat history
    #
    # ========================================================

    if "messages" not in st.session_state:

        # create empty list
        st.session_state.messages = []

        # add first assistant message
        st.session_state.messages.append({

            "role": "assistant",

            "content":
            "Assalam o Alaikum! "
            "I am your Agentic Bamboo Farming Assistant."
        })

    # ========================================================
    # DISPLAY OLD MESSAGES
    # ========================================================

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.write(msg["content"])

    # ========================================================
    # USER INPUT BOX
    # ========================================================

    user_input = st.chat_input(

        "Ask something..."
    )

    # ========================================================
    # RUN ONLY WHEN USER SENDS MESSAGE
    # ========================================================

    if user_input:

        # ----------------------------------------------------
        # SAVE USER MESSAGE
        # ----------------------------------------------------

        st.session_state.messages.append({

            "role": "user",

            "content": user_input
        })

        # ----------------------------------------------------
        # SHOW USER MESSAGE
        # ----------------------------------------------------

        with st.chat_message("user"):

            st.write(user_input)

        # ----------------------------------------------------
        # ASSISTANT RESPONSE AREA
        # ----------------------------------------------------

        with st.chat_message("assistant"):

            # loading spinner
            with st.spinner("Thinking..."):

                # ------------------------------------------------
                # RUN LANGGRAPH AGENT
                # ------------------------------------------------

                result = app_graph.invoke({

                    "user_input": user_input
                })

                # ------------------------------------------------
                # GET FINAL ANSWER
                # ------------------------------------------------

                answer = result["response"]

                # ------------------------------------------------
                # DISPLAY ANSWER
                # ------------------------------------------------

                st.write(answer)

        # ----------------------------------------------------
        # SAVE ASSISTANT RESPONSE
        # ----------------------------------------------------

        st.session_state.messages.append({

            "role": "assistant",

            "content": answer
        })


# ============================================================
# RUN APPLICATION
# ============================================================

main()