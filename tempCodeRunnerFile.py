def ask_question(query, persist_dir="./rag_faiss_store", output_lang="en"):
    # Load vector store
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.environ.get("OPENAI_API_KEY")
    )
    vector_store = FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)

    prompt = PromptTemplate(
        input_variables=[" context","question"],
        template=(
            "Answer the question based on the provided documents.\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n"
            "After answering, append: 'Answer based on provided documents.'"
        )
    )

    llm = ChatOpenAI(
        temperature=0,
        model_name="gpt-4o-mini",
        openai_api_key=os.environ.get("OPENAI_API_KEY")
    )

    qa = RetrievalQA.from_chain_type(
        llm,
        retriever=vector_store.as_retriever(),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    result = qa({"query":query})
    answer = result["result"]
    
    # Print the sources used
    print("\nSources:")
    for doc in result["source_documents"]:
        print(f" - {doc.metadata.get('source')}")


    if output_lang == "hi":
        answer = GoogleTranslator(source='en', target='hi').translate(answer)
    elif output_lang == "hinglish":
        hindi_answer = GoogleTranslator(source='en', target='hi').translate(answer)
        answer = hindi_to_hinglish(hindi_answer)

    print("\nFinal Answer:\n", answer)
    return answer


