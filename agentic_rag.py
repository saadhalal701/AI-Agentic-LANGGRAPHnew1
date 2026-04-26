from langgraph.prebuilt import create_react_agent  
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv                       
from langchain_core.tools import tool                
from langchain_core.messages import HumanMessage    
from langchain_openai.embeddings import OpenAIEmbeddings 
from langchain_chroma import Chroma
from langchain_core.tools import create_retriever_tool

load_dotenv(override=True)



chunks = [
    "Je m'appelle Saad, je suis un étudiant ingénieur en 4ème année en Informatique et Réseaux",
    "Je me spécialise actuellement en Intelligence Artificielle et Data Science à l'EMSI",
    "Je suis passionné par l'ingénierie des données et le développement de systèmes distribués",
    "Je travaille sur des architectures Medallion utilisant Spark, Airflow, Kafka et MinIO",
    "En plus de mes études, je suis un membre actif du club informatique de mon école",
    "Je développe également des applications full-stack avec ASP.NET Core et React",
    "Je m'intéresse particulièrement au Retrieval-Augmented Generation (RAG) et aux agents IA",
    "Actuellement basé au Maroc, je prépare des certifications en Data Science pour approfondir mes compétences"
]

embedding_model = OpenAIEmbeddings()

vector_store = Chroma.from_texts(
    texts=chunks, 
    embedding=embedding_model, 
    collection_name="cv_formation")

retriever=vector_store.as_retriever()
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="retriever_tool",
    description="Use this tool to retrieve information from the candidate's CV."
)

@tool                                                
def get_employee_info(name: str):
    """
    Get information about a given employee (name, salary, seniority)
    """
    print("get_employee_info tool invoked")
    return {"name": name, "salary": 12000, "seniority": 5}

@tool                                                
def send_email(email: str, subject: str, content: str):
    """
    Send email with subject and content
    """
    print(f"Sending email to {email}, subject {subject}, content {content}")
    return f"Email sent successfully to {email}, subject {subject}, content {content}"  

llm = ChatOpenAI(model="gpt-4o", temperature=0)

agent = create_react_agent(
    model=llm,                      
    tools=[get_employee_info, retriever_tool, send_email],
    prompt="Answer to user query using provided tools"  
)

resp = agent.invoke(input={"messages": [HumanMessage(content="Quel est le salaire de Saad?")]})
print(resp['messages'][-1].content)