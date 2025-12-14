from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def summarize_documents(docs):
    text = "\n\n".join(d.page_content for d in docs)

    prompt = f"""
Summarize the following document content concisely:

{text}
"""

    return llm.invoke(prompt).content
