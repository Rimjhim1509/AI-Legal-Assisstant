import fitz
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import pdfplumber
from deep_translator import GoogleTranslator    # Add translator
from krutidev_utils import KrutiDev_to_Unicode
import time
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langdetect import detect
from langchain.prompts import PromptTemplate
from indic_transliteration.sanscript import transliterate, DEVANAGARI, HK


load_dotenv()

#--------1.Generate unique translation file path for this PDF-------
def get_translation_filename(pdf_path: str, output_folder: str = "translations") -> str:
    """
    Generate a unique file path for storing translations for each PDF.
    Example: "docs/display_pdf(14)(16).pdf" → "translations/display_pdf_14_16_translated.txt"
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)  # Create folder if not exists

    base_name = os.path.basename(pdf_path)  # Get file name only
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', base_name)  # Replace special characters with underscores
    return os.path.join(output_folder, f"{safe_name}_translated.txt")
  
# ------------------- 2. Detect KrutiDev -------------------

def is_krutidev_text(text):
    # If there are many English letters but very few Devanagari Unicode chars
    hindi_chars = re.findall(r'[\u0900-\u097F]', text)
    english_chars = re.findall(r'[A-Za-z]', text)
    
    return len(english_chars) > len(hindi_chars) * 2

def is_hinglish(text):
    """Detect Hinglish (mostly English letters but contextually Hindi)."""
    hindi_chars = re.findall(r'[\u0900-\u097F]', text)
    english_chars = re.findall(r'[A-Za-z]', text)
    return len(hindi_chars) == 0 and len(english_chars) > 0

# ------------------- 3. Extract Text from PDF -------------------
def extract_text_from_pdf(pdf_path:str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text


# -------------------  Clean Text -------------------

def clean_text_for_translation(text: str) -> str:
    """
    Cleans OCR junk and unwanted characters to make text more translatable.
    """
    # Remove weird characters like ,Q-,l-,y-, etc.
    cleaned = re.sub(r"[^a-zA-Z0-9\u0900-\u097F\s.,()/:;-]", " ", text)

    cleaned = re.sub(r"[,@\-\[\]:;!~^_]","",cleaned).strip()
    return cleaned

# ------------------- Preprocess: convert Krutidev to Unicode if needed -------------------
def preprocess_text(raw_text: str) -> str:
    """
    Detects whether text is Krutidev or already Unicode.
    Converts Krutidev to Unicode if necessary.
    """
    # Basic heuristic: Krutidev text often has dots and junk like M0Pr0 or weird symbols
    if is_krutidev_text(raw_text):
        
        print("DetectedKrutidev text. Converting to Unicode")
        unicode_text = KrutiDev_to_Unicode(raw_text)
    else:
        print("Detected Unicode Hindi Text")
        unicode_text = raw_text
    return unicode_text

# ------------------- 4. Split Text -------------------
def split_text_into_chunks(text, max_size=300):
    return [text[i:i+max_size] for i in range(0, len(text), max_size)]


#---------------6.Process a single PDF (in parallel)-----------------------------
 
def process_single_pdf(pdf_path: str) -> str:
    """
    Extracts text from a single PDF and translates it to English.
    Saves the translated text to a separate .txt file.
    """
    base_name = os.path.basename(pdf_path).replace(".pdf", "")
    output_file = os.path.join("translations", f"{base_name}_translated.txt")

    # Skip if already translated
    if os.path.exists(output_file):
        print(f"Skipping already translated PDF: {base_name}")
        return output_file

    print(f"Processing PDF: {pdf_path}")
    
    text = extract_text_from_pdf(pdf_path)
    text = preprocess_text(text)  # Converts KrutiDev -> Unicode if needed
    text = clean_text_for_translation(text)  # Removes junk characters
    
    # Step 3: Translate to English
    translated_text = translate_text_to_english(text)

    # Step 3: Save translated text
    os.makedirs("translations", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(translated_text)

    print(f"Saved translated text: {output_file}")
    return output_file


# ------------------- Hinglish Handling -------------------
def hindi_to_hinglish(text):
    """
    Convert Hindi text to Hinglish using simple mapping.
    For production, you can use an advanced transliteration library like `indic-transliteration`.
    """
        # Step 1: Convert to Harvard-Kyoto style first
    raw_output = transliterate(text, DEVANAGARI, HK)

    # Step 2: Define cleaning rules
    replacements = {
        # Vowel simplification
        "aa": "a", "ii": "i", "uu": "u",
        "ee": "i", "oo": "u",

        # Nasals and aspirates
        "M": "n", "N": "n", "G": "g", "z": "j",

        # Misc. cleanup
        ".": "", "3": "",

        # Common consonant mappings
        "sh": "sh", "ch": "ch", "th": "th", "dh": "dh",
        "ph": "ph", "bh": "bh",
    }

    clean_text = raw_output
    for old, new in replacements.items():
        clean_text = clean_text.replace(old,new)
        
    clean_text = " ".join(clean_text.split())  # remove extra spaces
    clean_text = clean_text.capitalize()  
    return clean_text    

# 2. Simulated translation (replace with local model or API)

def translate_text_to_english(text, max_retries=3, delay=5):
    """
    Translates the given text to English using GoogleTranslator.
    Retries if a request fails and splits text into smaller chunks for reliability.
    
    Args:
        text (str): The text to translate.
        max_retries (int): Number of times to retry on failure.
        delay (int): Seconds to wait between retries.
        
    Returns:
        str: Translated English text.
    """
    translator = GoogleTranslator(source='auto', target='en')
    translated_text = ""
     
    # Split text into smaller chunks (e.g., paragraphs) for reliability
    chunks = split_text_into_chunks(text)
    
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        cleaned_chunk = clean_text_for_translation(chunk)

        if not cleaned_chunk:
            print("skip invalid data: '{chunk[:30]}'")
            continue
        
        success = False
        for attempt in range(1, max_retries + 1):
            try:
                translated_chunk = translator.translate(cleaned_chunk)
                
                if translated_chunk is None:
                    raise ValueError("Translation returned None")
                translated_text += translated_chunk + "\n"
                break  # success, exit retry loop
            except Exception as e:
                print(f"Translation failed (attempt {attempt}/{max_retries}) for chunk: {chunk[:50]}... Error: {e}")
                if attempt < max_retries:
                    time.sleep(delay)
                else:
                    print("Skipping this chunk and continuing.")
                    translated_text += chunk + "\n"  # fallback: keep original text
                    
    return translated_text.strip()


def build_index_from_multiple_pdfs(pdf_folder: str, persist_dir: str = "./rag_faiss_store"):
    # 1. Get all PDF
    pdf_files = [
        os.path.join(pdf_folder,f)
        for f in os.listdir(pdf_folder)
        if f.lower().endswith(".pdf")
    ]
    print(f"Found {len(pdf_files)} PDFs in folder '{pdf_folder}'")
    
    # 2. Translate PDF all in parallel
    translation_files =[]
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process_single_pdf, pdf) for pdf in pdf_files]

        for future in as_completed(futures):
            result = future.result()
            if result:
                translation_files.append(result)

    print(f"\nCompleted translations for {len(translation_files)} PDFs.")

# 3. Index translated text files
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.environ.get("OPENAI_API_KEY")
    )

    all_documents = []
    
    for translation_file in translation_files:
        print(f"Indexing {translation_file}")
        with open(translation_file,"r", encoding="utf-8") as f:
            english_text = f.read()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = text_splitter.split_text(english_text)
        
        #Attach source PDF info
        original_pdf = os.path.basename(translation_file).replace("_translated.txt", "")
        documents = [Document(page_content= chunk, metadata={"source":original_pdf}) for chunk in chunks]
        
        all_documents.extend(documents)
    print(f"\nTotal documents to index: {len(all_documents)}")
    vector_store = FAISS.from_documents(all_documents, embeddings)
    vector_store.save_local(persist_dir)
    print(f"FAISS index saved successfully at {persist_dir}")
    
        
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



if __name__ == "__main__":
    pdf_folder = "D:\RAG-HL TECH\Rag-AIAgent\\docs"  # folder containing 200-300 PDFs
    build_index_from_multiple_pdfs(pdf_folder)

    # Example query
    ask_question("what is ipc 576 ?")
