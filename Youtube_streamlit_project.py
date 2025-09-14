import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from googletrans import Translator
import nltk, re, time

nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.tokenize import sent_tokenize

# Functions (same as your existing code)...
def extract_video_id(url_or_id: str) -> str:
    if "youtube.com" in url_or_id or "youtu.be" in url_or_id:
        match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url_or_id)
        return match.group(1) if match else url_or_id
    return url_or_id

def get_youtube_transcript(video_id: str, language_code: str) -> str:
    transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=[language_code])
    return " ".join([entry['text'] for entry in transcript])

def extractive_summary(text: str, num_sentences: int = 5) -> str:
    sentences = sent_tokenize(text)
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(sentences)
    scores = tfidf_matrix.sum(axis=1).A1
    top_ids = scores.argsort()[-num_sentences:]
    top_ids.sort()
    return " ".join([sentences[i] for i in top_ids])

def chunk_text_words(text, chunk_size=800):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])

def chunk_text_chars(text, max_chars=4500):
    chunks = []
    for i in range(0, len(text), max_chars):
        chunks.append(text[i:i+max_chars])
    return chunks

def abstractive_summary(text: str) -> str:
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

    summary_parts = []
    for chunk in chunk_text_words(text, chunk_size=800):
        part_summary = summarizer(
            chunk, max_length=200, min_length=100, do_sample=False
        )[0]['summary_text']
        summary_parts.append(part_summary)
    return " ".join(summary_parts)

# ==================== Streamlit UI ====================
st.title("🎥 YouTube Video Summarizer")

video_input = st.text_input("Enter YouTube URL or Video ID:")
if video_input:
    video_id = extract_video_id(video_input)

    if st.button("Generate Summary"):
        st.info("🔍 Fetching subtitles...")
        available = list(YouTubeTranscriptApi.list_transcripts(video_id))
        language_code = available[0].language_code  # pick first one automatically
        full_text = get_youtube_transcript(video_id, language_code)

        st.info(f"Translating {len(full_text.split())} words to English...")
        translator = Translator()
        full_text_en = ""
        for chunk in chunk_text_chars(full_text):
            try:
                translated = translator.translate(chunk, dest='en').text
                full_text_en += translated + " "
            except:
                time.sleep(1)

        st.success("✅ Generating Extractive Summary...")
        extractive = extractive_summary(full_text_en)

        st.success("✅ Generating Abstractive Summary...")
        abstractive = abstractive_summary(full_text_en)

        st.subheader("📝 Extractive Summary:")
        st.write(extractive)

        st.subheader("🤖 Abstractive Summary:")
        st.write(abstractive)
