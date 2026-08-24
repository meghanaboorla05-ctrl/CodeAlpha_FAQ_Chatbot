from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

faqs = [
    "What is artificial intelligence?",
    "What is machine learning?",
    "What is Python?",
    "What is a chatbot?",
    "What is data science?",
    "How can I learn Python?"
]

answers = [
    "Artificial Intelligence is the field of creating machines that can perform tasks that normally require human intelligence.",
    "Machine Learning is a branch of AI that allows computers to learn from data and make predictions or decisions.",
    "Python is a popular programming language used for web development, data science, artificial intelligence and machine learning.",
    "A chatbot is a software application that can communicate with users and provide answers to their questions.",
    "Data Science is the process of collecting, analyzing and interpreting data to obtain useful information.",
    "You can learn Python by studying basic syntax, variables, loops, functions, lists, dictionaries and practicing small programs."
]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(faqs)


@app.route("/", methods=["GET", "POST"])
def home():
    answer = None
    question = ""

    if request.method == "POST":
        question = request.form["question"]

        if question.strip():
            question_vector = vectorizer.transform([question])
            similarity = cosine_similarity(question_vector, faq_vectors)

            best_match = similarity.argmax()
            score = similarity[0][best_match]

            if score > 0.2:
                answer = answers[best_match]
            else:
                answer = "Sorry, I could not find a suitable answer for your question."

    return render_template(
        "index.html",
        answer=answer,
        question=question
    )


if __name__ == "__main__":
    app.run(debug=True)