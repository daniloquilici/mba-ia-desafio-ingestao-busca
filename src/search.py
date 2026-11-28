import os
from dotenv import load_dotenv

from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

for k in ("OPENAI_API_KEY", "PGVECTOR_URL","PGVECTOR_COLLECTION"):
  if not os.getenv(k):
    raise RuntimeError(f"Environment variable {k} is not set")

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def search_prompt(question=None):

  embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL","text-embedding-3-small"))

  store = PGVector(
    embeddings=embeddings,
    collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
    connection=os.getenv("PGVECTOR_URL"),
    use_jsonb=True,
  )

  results = store.similarity_search_with_score(question, k=10)

  # for i, (doc, score) in enumerate(results, start=1):
  #   print("="*50)
  #   print(f"Resultado {i} (score: {score:.2f}):")
  #   print("="*50)

  #   print("\nTexto:\n")
  #   print(doc.page_content.strip())

  #   print("\nMetadados:\n")
  #   for k, v in doc.metadata.items():
  #     print(f"{k}: {v}")

  chat_prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
  messages = chat_prompt.format_messages(contexto=results, pergunta=question)

  # for msg in messages:
  #   print(f"{msg.type}: {msg.content}")

  model = ChatOpenAI(model="gpt-5-mini", temperature=0.5)
  result = model.invoke(messages)
  # print(result.content)
  return result.content