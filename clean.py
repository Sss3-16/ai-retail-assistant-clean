from langchain_community.document_loaders import JSONLoader
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda,RunnablePassthrough,RunnableParallel,RunnableBranch
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from pydantic import BaseModel,Field
from typing import Literal
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from dotenv import load_dotenv
import os
load_dotenv()

loader=JSONLoader(
    file_path="products_100.json",
    jq_schema=".[]",
    text_content=False
)

docs=loader.load()


os.environ["GOOGLE_API_KEY"]

# embeddings=GoogleGenerativeAIEmbeddings(
#     model="models/gemini-embedding-001"
# )

# For using the hugging face  
embeddings = HuggingFaceEndpointEmbeddings(
    # repo_id="BAAI/bge-base-en-v1.5",
    repo_id="google/embeddinggemma-300m",
    task="feature-extraction"
)

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# vector_store = Chroma(
#     collection_name="input_embedings",
#     embedding_function=embeddings,
#     persist_directory="sample2"
# )

vector_store = FAISS.from_documents(
        documents=docs,
        embedding=embeddings
    )
# if len(vector_store.get()["ids"]) == 0:  # only add if empty
#     vector_store.add_documents(docs)
#     vector_store.persist()


reteriver=vector_store.as_retriever(search_kwargs={"k": 2})


class Classifiy(BaseModel):
    intent : Literal['location','general']=Field(description="classify into the location or general")

parser_classifier=PydanticOutputParser(pydantic_object=Classifiy)


# def top_k_matchings(query):
#     # query = inputs["query"]
#     result=reteriver.invoke(query)
#     matching_store=[]
#     for res in result:
#         matching_store.append(res.page_content)
#     # return matching_store
#     return "\n".join(matching_store)

def dynamic_k_retrieval(query):
    # Keywords that indicate user wants multiple recommendations
    recommendation_keywords = ['recommend', 'suggest', 'best', 'top', 'all', 'any', 'mobile', 'phone', 'smartphone']
    
    if any(keyword in query.lower() for keyword in recommendation_keywords):
        k_value = 10  # Get more results for recommendations
    else:
        k_value = 10   # Keep original for specific queries
    
    dynamic_retriever = vector_store.as_retriever(search_kwargs={"k": k_value})
    result = dynamic_retriever.invoke(query)
    
    matching_store = []
    for res in result:
        matching_store.append(res.page_content)
    return "\n".join(matching_store)




intent_prompt = PromptTemplate(
    template=(
        "Classify the user query:\n\n"
        "Query: {query}\n\n"
        "Output exactly one word: 'location' if the user is asking where a product is, "
        "otherwise 'general' format as {format_type}."
    ),
    input_variables=["query"],
    partial_variables={"format_type":parser_classifier.get_format_instructions()}

)



location_prompt = PromptTemplate(
    template=(
        "User query: {query}\n"
        "Relevant product info: {document}\n\n"
        "If product found, ONLY output in this format:\n"
        "Location: <tray>, Row: <row>, Col: <col>\n\n"
        "If not found, say exactly: sorry product not found. then recommend similar product with name or type"
    ),
    input_variables=["query","document"]
)

general_prompt = PromptTemplate(
    template=(
        "User query: {query}\n"
        "Relevant product info: {document}\n\n"
        "Answer naturally and suggest products. Do not output tray/row/col.\n"
        "if the question is not about the retail query specific then return sorry i can't have information about this topic and if about greating you then greet him again"
    ),
    input_variables=["query","document"]
)


parser=StrOutputParser()

# runnable_tok_k=RunnableLambda(top_k_matchings)

# Replace your existing function
runnable_tok_k = RunnableLambda(dynamic_k_retrieval)


classifier_chain= intent_prompt | model | parser_classifier

def format_for_prompt(x):
    return {
        "query": x["query"],
        "document": x["document"]
    }

branch_chain = RunnableBranch(
    (
        lambda x: x["intent"].intent == "location",
        RunnableLambda(format_for_prompt) | location_prompt 
    ),
    RunnableLambda(format_for_prompt) | general_prompt 
)

parallel_chain=RunnableParallel({
    'query':RunnablePassthrough(),
    'document':runnable_tok_k,
    "intent": classifier_chain

})

# query="whats the location of the Pepsi Bottle"
# query=input("enter your query:-")

final_chain = parallel_chain | branch_chain | model | parser
# result=final_chain.invoke(query)
# print(result)

def history_to_string(chat_history):
    """Convert list of messages into a single formatted string."""
    formatted = []
    for msg in chat_history:
        if isinstance(msg, SystemMessage):
            role = "System"
        elif isinstance(msg, HumanMessage):
            role = "Human"
        elif isinstance(msg, AIMessage):
            role = "AI"
        else:
            role = "Unknown"
        formatted.append(f"{role}: {msg.content}")
    return "\n".join(formatted)


chat_history=[
    SystemMessage(content="you are a helpful Ai assistant")
]

print(chat_history)

print("Chat started! Type 'exit' to quit.")

while True:
    query = input("\nYou: ")
    chat_history.append(HumanMessage(content=query))
    if(query=='quit'):
        break
    
    history_str = history_to_string(chat_history)
    result = final_chain.invoke(history_str)
    chat_history.append(AIMessage(content=result))
    print("AI: ",result)

print(chat_history)



# Problem with this is if we asks like who is the president of USA it gives the answer i want that it should say sorry i can't help you with that

