from flask import Flask, render_template, request
from nltk.tokenize import sent_tokenize

# Import all our checker functions
from plagiarism_checker import check_literal_plagiarism, check_semantic_plagiarism, find_plagiarized_sentences

# Initialize the Flask web application
app = Flask(__name__)

# --- NEW: Map for sensitivity levels ---
# This dictionary translates the user's choice into a number
SENSITIVITY_MAP = {
    "high": { "threshold": 0.65, "name": "High" },
    "medium": { "threshold": 0.75, "name": "Medium" },
    "low": { "threshold": 0.80, "name": "Low" }
}

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    
    if request.method == 'POST':
        # --- Get all data from the form ---
        source_text = request.form['source_text']
        suspicious_text = request.form['suspicious_text']
        sensitivity_key = request.form.get('sensitivity', 'medium') # Default to 'medium'
        
        # --- Get the correct threshold from our map ---
        sensitivity_setting = SENSITIVITY_MAP.get(sensitivity_key, SENSITIVITY_MAP['medium'])
        threshold = sensitivity_setting['threshold']
        sensitivity_name = sensitivity_setting['name']

        # --- Run Our Plagiarism Engine ---
        
        # 1. Get overall scores (like before)
        literal_score = check_literal_plagiarism(source_text, suspicious_text)
        semantic_score = check_semantic_plagiarism(source_text, suspicious_text)
        
        # 2. Get the list of all sentences
        suspicious_sentences_list = sent_tokenize(suspicious_text)
        
        # 3. Get the SET of plagiarized sentences, passing in our NEW threshold
        plagiarized_set = find_plagiarized_sentences(
            source_text, 
            suspicious_text, 
            threshold=threshold  # Use the user-selected threshold!
        )
        
        # 4. Store everything in the result dictionary
        result = {
            'literal_score': literal_score,
            'semantic_score': semantic_score,
            'suspicious_sentences': suspicious_sentences_list,
            'plagiarized_sentences': plagiarized_set,
            'threshold': threshold,  # Send threshold to HTML
            'sensitivity_name': sensitivity_name # Send name to HTML
        }
    
    # Show the webpage
    return render_template('index.html', result=result)


# This makes the server run when you execute `python app.py`
if __name__ == '__main__':
    app.run(debug=True)