
import json
import re
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


with open(BASE_DIR / "dataset.json", "r", encoding="utf-8") as file:
    records = json.load(file)


def get_words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def calculate_scores(reference, candidate):
    ref_words = get_words(reference)
    candidate_words = get_words(candidate)

    if not candidate_words or not ref_words:
        return 0.0, 0.0

    ref_count = Counter(ref_words)
    candidate_count = Counter(candidate_words)

    overlap = sum((ref_count & candidate_count).values())

    precision = overlap / len(candidate_words)
    recall = overlap / len(ref_words)

    return precision, recall


results = []

for item in records:

    question = item["question"]
    answer = item["answer"]
    context = " ".join(item["contexts"])
    ground_truth = item["ground_truth"]

    
    faithfulness, _ = calculate_scores(context, answer)

    answer_relevancy = calculate_scores(
        question, answer
    )[1]

    context_precision, _ = calculate_scores(
        context, answer
    )

    _, context_recall = calculate_scores(
        context, answer
    )

    results.append({
        "question": question,
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(answer_relevancy, 4),
        "context_precision": round(context_precision, 4),
        "context_recall": round(context_recall, 4)
    })


metrics = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall"
]

summary = {}

for metric in metrics:
    average = sum(
        row[metric] for row in results
    ) / len(results)

    summary[metric] = round(average, 4)



csv_file = OUTPUT_DIR / "evaluation_results.csv"

with open(csv_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)



with open(
    OUTPUT_DIR / "summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)


print("\n========== TASK 2 RAG EVALUATION ==========")

for metric, score in summary.items():
    print(f"{metric}: {score}")

print("\nTotal Questions:", len(records))

print("\nResults saved successfully!")
print("Check the outputs folder.")

print("\nNote: These are offline proxy scores,")
print("not official RAGAS evaluation scores.")
