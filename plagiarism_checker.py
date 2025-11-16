import nltk
from nltk.corpus import stopwords
# Import 'sent_tokenize' to split text into sentences
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string
from sentence_transformers import SentenceTransformer, util

# --- Text Preprocessing ---
# (This function is unchanged)
def preprocess_text(text):
    """Cleans text by making it lowercase, removing punctuation, 
    removing stop words, and tokenizing."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words and word.isalnum()]
    return " ".join(filtered_tokens)

# --- Model 1: TF-IDF (Copy-Paste) ---
# (This function is unchanged)
def check_literal_plagiarism(text1, text2):
    """
    Checks for literal (copy-paste) plagiarism using TF-IDF.
    Returns a similarity score between 0 and 1.
    """
    processed_text1 = preprocess_text(text1)
    processed_text2 = preprocess_text(text2)
    
    # Handle empty strings to avoid errors
    if not processed_text1 or not processed_text2:
        return 0.0
        
    documents = [processed_text1, processed_text2]
    tfidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfidf_vectorizer.fit_transform(documents)
    similarity_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix)
    similarity_score = round(similarity_matrix[0, 1], 4)
    return similarity_score

# --- Model 2: SBERT (Paraphrasing) ---
# (This part is unchanged)
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

def check_semantic_plagiarism(text1, text2):
    """
    Checks for semantic (paraphrased) plagiarism using SBERT.
    Returns a similarity score between 0 and 1.
    """
    # Handle empty strings
    if not text1 or not text2:
        return 0.0

    embedding1 = sbert_model.encode(text1, convert_to_tensor=True)
    embedding2 = sbert_model.encode(text2, convert_to_tensor=True)
    semantic_similarity = util.cos_sim(embedding1, embedding2).item()
    return round(semantic_similarity, 4)

# --- NEW: Level 2 Function (Sentence Highlighting) ---

def find_plagiarized_sentences(source_text, suspicious_text, threshold=0.75):
    """
    Finds and returns the specific suspicious sentences that 
    are plagiarized from the source text.
    Returns a 'set' of the plagiarized sentences.
    """
    
    # 1. Split texts into sentences
    source_sentences = sent_tokenize(source_text)
    suspicious_sentences = sent_tokenize(suspicious_text)
    
    # Handle empty inputs
    if not source_sentences or not suspicious_sentences:
        return set() # Return an empty set

    # 2. Generate embeddings for all sentences
    source_embeddings = sbert_model.encode(source_sentences, convert_to_tensor=True)
    suspicious_embeddings = sbert_model.encode(suspicious_sentences, convert_to_tensor=True)
    
    # 3. Find the most similar source sentence for each suspicious sentence
    # We use util.semantic_search to find the top_k=1 match
    hits = util.semantic_search(suspicious_embeddings, source_embeddings, top_k=1)
    
    plagiarized_sentences = set()
    
    # 4. Check the score of the best match
    for i in range(len(suspicious_sentences)):
        hit = hits[i][0] # Get the top match for the i-th suspicious sentence
        score = hit['score']
        
        # If the best match is above our threshold, mark it as plagiarism
        if score > threshold:
            plagiarized_sentences.add(suspicious_sentences[i])
            
    return plagiarized_sentences


# --- Test Your Code ---
# This part now tests the new function as well
if __name__ == "__main__":
    
    # --- Download NLTK data ---
    # You should already have this, but it doesn't hurt to run
    # 'python plagiarism_checker.py' one more time to be sure
    # nltk.download('punkt')
    # nltk.download('stopwords')
    
    source_text = "The industrial revolution was a pivotal moment in human history. It marked a shift from agrarian societies to industrial ones. This change was driven by technological innovations."
    
    paraphrased_text = "The era of industrialization was a key turning point for mankind. It signified a change from farming communities to manufacturing ones. The moon is a satellite."

    print("--- Testing Plagiarism Engine (Level 2) ---")

    # --- Test 1: Overall Semantic Score ---
    semantic_score_p = check_semantic_plagiarism(source_text, paraphrased_text)
    print(f"\nTest 1: Overall Semantic Score")
    print(f"  > Semantic Score:  {semantic_score_p}") # Should be HIGH

    # --- Test 2: Find Plagiarized Sentences ---
    print(f"\nTest 2: Finding Specific Sentences (Threshold=0.75)")
    plagiarized = find_plagiarized_sentences(source_text, paraphrased_text, threshold=0.75)
    
    print(f"  > Found {len(plagiarized)} plagiarized sentences:")
    for i, sentence in enumerate(plagiarized):
        print(f"    {i+1}: {sentence}")
        
    # Example of a non-plagiarized sentence
    print(f"\n  > 'The moon is a satellite.' should NOT be in the list above.")