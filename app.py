import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

load_dotenv()
os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

nltk.download('vader_lexicon')

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
    Context:\n {context}?\n
    Question: \n{question}\n
    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

def user_input(user_question, file_word_count):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)
    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    print(response)
    st.write("Reply: ", response["output_text"])
    return response["output_text"], file_word_count

def analyze_responses(responses):
    # Perform analysis on the responses
    word_counts = []
    file_word_counts = []
    sentiment_scores = []
    unique_word_counts = []

    sia = SentimentIntensityAnalyzer()

    for response in responses:
        words = response[0].split()
        word_counts.append(len(words))
        file_word_counts.append(response[1])
        sentiment_scores.append(sia.polarity_scores(response[0])['compound'])
        unique_word_counts.append(len(set(words)))

    avg_word_count = sum(word_counts) / len(word_counts)
    avg_sentiment_score = sum(sentiment_scores) / len(sentiment_scores)
    avg_unique_word_count = sum(unique_word_counts) / len(unique_word_counts)

    # Create a DataFrame for tabular representation
    df = pd.DataFrame({
        "Response": [response[0] for response in responses],
        "Word Count": word_counts,
        "File Word Count": file_word_counts,
        "Sentiment Score": sentiment_scores,
        "Unique Word Count": unique_word_counts
    })

    return avg_word_count, avg_sentiment_score, avg_unique_word_count, df

def visualize_data(df):
    # Bar chart of word count per response
    fig1, ax1 = plt.subplots()
    ax1.bar(df.index, df["Word Count"])
    ax1.set_xlabel("Response")
    ax1.set_ylabel("Word Count")
    ax1.set_title("Word Count per Response")

    # Pie chart of word count distribution
    fig2, ax2 = plt.subplots()
    ax2.pie(df["Word Count"], labels=df.index, autopct="%1.1f%%")
    ax2.set_title("Word Count Distribution")

    # Line plot of word count trend
    fig3, ax3 = plt.subplots()
    ax3.plot(df.index, df["Word Count"])
    ax3.set_xlabel("Response")
    ax3.set_ylabel("Word Count")
    ax3.set_title("Word Count Trend")

    # Bar chart of sentiment scores
    fig4, ax4 = plt.subplots()
    ax4.bar(df.index, df["Sentiment Score"])
    ax4.set_xlabel("Response")
    ax4.set_ylabel("Sentiment Score")
    ax4.set_title("Sentiment Score per Response")

    # Bar chart of unique word counts
    fig5, ax5 = plt.subplots()
    ax5.bar(df.index, df["Unique Word Count"])
    ax5.set_xlabel("Response")
    ax5.set_ylabel("Unique Word Count")
    ax5.set_title("Unique Word Count per Response")

    return fig1, fig2, fig3, fig4, fig5

def main():
    st.set_page_config("AskPDF")
    st.header("AskPDF - LLM-driven PDF Question Answering System💁")

    st.session_state.setdefault("all_responses", [])

    file_word_count = 0  # Initialize file_word_count with a default value

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)

        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                file_word_count = len(raw_text.split())
            st.success("Done")

    user_question = st.text_input("Ask a Question from the PDF Files")
    if user_question:
        response, file_word_count = user_input(user_question, file_word_count)
        st.session_state.all_responses.append((response, file_word_count))

    if st.session_state.all_responses:
        avg_word_count, avg_sentiment_score, avg_unique_word_count, df = analyze_responses(st.session_state.all_responses)
        st.subheader("Analysis")
        st.write(f"Average Word Count per Response: {avg_word_count:.2f}")
        st.write(f"Average Sentiment Score: {avg_sentiment_score:.2f}")
        st.write(f"Average Unique Word Count: {avg_unique_word_count:.2f}")
        st.write(df)

        fig1, fig2, fig3, fig4, fig5 = visualize_data(df)
        st.subheader("Visualization")
        st.pyplot(fig1)
        st.pyplot(fig2)
        st.pyplot(fig3)
        st.pyplot(fig4)
        st.pyplot(fig5)

if __name__ == "__main__":
    main()
