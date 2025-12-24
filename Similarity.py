import os
import shutil
import pandas as pd
import pdfplumber
import pytesseract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time

# --- MAC TESSERACT PATH ---
TESS_PATH = '/opt/homebrew/bin/tesseract'
pytesseract.pytesseract.tesseract_cmd = TESS_PATH

# --- SETTINGS ---
BASE_PATH = "/Users/kbstudio/Documents/VS/YPSC23_Similarity"
STU_FOLDER = os.path.join(BASE_PATH, "Stu_Answer")
AI_FOLDER = os.path.join(BASE_PATH, "AI_Answer_Sample")
TEMPLATE_FILE = os.path.join(BASE_PATH, "Question_Template.pdf")
FLAGGED_FOLDER = os.path.join(BASE_PATH, "Flagged_for_Review")
OUTPUT_FILE = os.path.join(BASE_PATH, "Similarity_Consensus_Report.xlsx")

TOTAL_ROUNDS = 3
FLAG_THRESHOLD_COUNTS = 1
# Thresholds
PEER_THRESHOLD = 0.65
AI_THRESHOLD = 0.195

# Verify Paths
if not os.path.exists(TESS_PATH):
    print(f"❌ ERROR: Tesseract not found at {TESS_PATH}")
    exit()

if not os.path.exists(FLAGGED_FOLDER):
    os.makedirs(FLAGGED_FOLDER)

def extract_text(file_path):
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text and len(page_text.strip()) > 50:
                    text += page_text + " "
                else:
                    # OCR
                    img = page.to_image(resolution=300).original
                    text += pytesseract.image_to_string(img, lang='tha+eng') + " "
    except Exception as e:
        print(f"⚠️ Warning: Could not read {os.path.basename(file_path)}")
    return text.strip()

def run_single_round(round_num):
    print(f"\n🔄 --- STARTING ROUND {round_num}/{TOTAL_ROUNDS} ---")
    
    # Process Template
    template_text = extract_text(TEMPLATE_FILE) if os.path.exists(TEMPLATE_FILE) else ""

    # Process AI Samples (Sorted to ensure order stability)
    ai_files = sorted([f for f in os.listdir(AI_FOLDER) if f.endswith(".pdf")])
    ai_texts = [extract_text(os.path.join(AI_FOLDER, f)) for f in ai_files]

    # Process Students
    student_files = sorted([f for f in os.listdir(STU_FOLDER) if f.endswith(".pdf")])
    student_texts, student_names = [], []

    for f_name in student_files:
        content = extract_text(os.path.join(STU_FOLDER, f_name))
        clean = content.replace(template_text, "").strip()
        if clean:
            student_texts.append(clean)
            student_names.append(f_name)
    
    if not student_texts:
        return {}

    # Calculate Similarity
    all_data = student_texts + ai_texts
    matrix = cosine_similarity(TfidfVectorizer().fit_transform(all_data))
    
    round_results = {}
    num_s = len(student_names)
    
    for i in range(num_s):
        p_scores = list(matrix[i][:num_s])
        p_scores.pop(i) # Remove self
        max_p = max(p_scores) if p_scores else 0
        
        a_scores = list(matrix[i][num_s:])
        max_a = max(a_scores) if a_scores else 0
        
        is_flagged = max_p > PEER_THRESHOLD and max_a > AI_THRESHOLD
        
        round_results[student_names[i]] = {
            "flagged": is_flagged,
            "peer_score": max_p,
            "ai_score": max_a
        }
    
    return round_results

# --- MAIN EXECUTION ---
print("🚀 Starting Multi-Round Analysis...")
start_time = time.time()

# Store data
aggregated_data = {}

for r in range(1, TOTAL_ROUNDS + 1):
    r_results = run_single_round(r)
    
    for student, res in r_results.items():
        if student not in aggregated_data:
            aggregated_data[student] = {"files": student}
        
        # Store round specific data
        aggregated_data[student][f"R{r}_Flag"] = 1 if res['flagged'] else 0
        aggregated_data[student][f"R{r}_Peer"] = round(res['peer_score'] * 100, 2)
        aggregated_data[student][f"R{r}_AI"] = round(res['ai_score'] * 100, 2)

# --- FINAL REPORT GENERATION ---
print("\n📊 Calculating Consensus...")
final_output_rows = []

for student, data in aggregated_data.items():
    flag_count = sum(data[f"R{i}_Flag"] for i in range(1, TOTAL_ROUNDS + 1))
    
    final_is_flagged = flag_count > FLAG_THRESHOLD_COUNTS 
    
    row = {
        "Student File": student,
        "Final Status": "🚩 FLAG" if final_is_flagged else "OK",
        "Total Flag Count": f"{flag_count}/{TOTAL_ROUNDS}",
    }

    for i in range(1, TOTAL_ROUNDS + 1):
        status = "🚩" if data[f"R{i}_Flag"] else "✅"
        row[f"Round {i}"] = f"{status} (P:{data[f'R{i}_Peer']}% | AI:{data[f'R{i}_AI']}%)"
    
    final_output_rows.append(row)

    if final_is_flagged:
        src = os.path.join(STU_FOLDER, student)
        dst = os.path.join(FLAGGED_FOLDER, student)
       
        if not os.path.exists(dst):
            shutil.copy(src, dst)

# Export to Excel
df = pd.DataFrame(final_output_rows)

cols = ["Student File", "Final Status", "Total Flag Count"] + [f"Round {i}" for i in range(1, TOTAL_ROUNDS + 1)]
df = df[cols]

df.to_excel(OUTPUT_FILE, index=False)

end_time = time.time()
print(f"\n✅ FINISHED! Check '{OUTPUT_FILE}'")
print(f"⏱️ Total time: {round(end_time - start_time, 2)} seconds")
print(f"📂 Flagged files moved to: {FLAGGED_FOLDER}")