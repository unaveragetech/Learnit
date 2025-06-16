# Full Multi-Student, Multi-Teacher, Reflective LLM Training System with Profiles, Memory, Leaderboards, and Competition
# Requires: transformers, datasets, matplotlib, torch, streamlit, sqlite3, json

import os
import random
import torch
import json
import sqlite3
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

# === CONFIGURATION ===
BASE_STUDENT_MODELS = ["distilgpt2", "sshleifer/tiny-gpt2", "EleutherAI/gpt-neo-125M"]
TEACHER_MODELS_HF = ["gpt2-xl", "EleutherAI/gpt-j-6B"]
TEACHER_MODELS_LOCAL = ["llama-2", "mistral"]
STUDENT_SELECTION = ["distilgpt2", "sshleifer/tiny-gpt2"]
THRESHOLD = 0.8
MAX_GENERATIONS = 5
SAVE_DIR = "./student_generations"
PLOT_PATH = "./accuracy_plot.png"
LEADERBOARD_PATH = "./leaderboard.json"
PROFILE_PATH = "./student_profiles.json"
DB_PATH = "./student_memory.db"

# === STUDENT PROFILES ===
student_profiles = {
    "distilgpt2": {"style": "concise", "tone": "formal", "strategy": "direct answer"},
    "sshleifer/tiny-gpt2": {"style": "elaborate", "tone": "casual", "strategy": "explain first"}
}

# === MEMORY DATABASE ===
def init_memory():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS student_log (
            id INTEGER PRIMARY KEY,
            student_id TEXT,
            generation INTEGER,
            question TEXT,
            expected TEXT,
            answer TEXT,
            correct INTEGER,
            rationale TEXT,
            score REAL,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_answer(student_id, generation, item, answer, correct, rationale, score):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO student_log (student_id, generation, question, expected, answer, correct, rationale, score, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (student_id, generation, item['q'], item['a'], answer, int(correct), rationale, score, datetime.now().isoformat()))
    conn.commit()
    conn.close()

# === TEST DATA GENERATION ===
def generate_dataset(num_questions=10, topic="general"):
    dataset = []
    for i in range(num_questions):
        q = f"Question {i + 1} about {topic}?"
        a = random.choice(["A", "B", "C"])
        dataset.append({"q": q, "a": a})
    return dataset

test_set = generate_dataset(num_questions=20, topic="math and logic")

# === MODEL AND TOKENIZER ===
def load_model(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    return model, tokenizer

# === TEACHERS ===
def query_hf_teacher(question, model_name):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        inputs = tokenizer(question, return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=20)
        return tokenizer.decode(outputs[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True).strip()
    except:
        return "Error from HF model"

def query_local_teacher(question, model_name):
    return f"[Local {model_name}] Answer: {random.choice(['A', 'B', 'C'])}"

# === REFLECTION ===
def reflect_on_answer(question, student_answer):
    if len(student_answer.strip()) < 2:
        return "unclear reasoning", 0.0
    return "reasoning seems logical", 0.9

# === SCORE AND EVALUATION ===
def evaluate(model, tokenizer, test_set, student_id, generation):
    correct = 0
    failed = []
    for item in test_set:
        inp = tokenizer(item['q'], return_tensors='pt')
        out = model.generate(**inp, max_new_tokens=10)
        ans = tokenizer.decode(out[0][inp['input_ids'].shape[-1]:], skip_special_tokens=True).strip()
        match = ans.lower().startswith(item['a'].lower())
        if match:
            correct += 1
        else:
            failed.append({"q": item['q'], "expected": item['a'], "got": ans})
        rationale, score = reflect_on_answer(item['q'], ans)
        log_answer(student_id, generation, item, ans, match, rationale, score)
    return correct / len(test_set), failed

# === TRAINING ===
def prepare_dataset(augmented_data, tokenizer):
    texts = [f"{d['q']} {tokenizer.eos_token} {d['a']}" for d in augmented_data]
    dataset = Dataset.from_dict({"text": texts})
    return dataset.map(lambda e: tokenizer(e['text'], truncation=True, padding='max_length'), batched=True)

def retrain_student(model, tokenizer, data, output_dir):
    dataset = prepare_dataset(data, tokenizer)
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        num_train_epochs=1,
        save_strategy="epoch",
        logging_dir=f"{output_dir}/logs",
        logging_steps=5,
        overwrite_output_dir=True
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset)
    trainer.train()
    model.save_pretrained(output_dir)
    return model

# === LEADERBOARD ===
def update_leaderboard(score_history):
    if os.path.exists(LEADERBOARD_PATH):
        with open(LEADERBOARD_PATH, 'r') as f:
            board = json.load(f)
    else:
        board = {}
    for student, scores in score_history.items():
        board[student] = max(board.get(student, 0), max(scores))
    with open(LEADERBOARD_PATH, 'w') as f:
        json.dump(board, f, indent=2)

# === PLOTTING ===
def plot_scores(score_history):
    for student_id, scores in score_history.items():
        plt.plot(scores, label=student_id)
    plt.xlabel("Generation")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Model Performance")
    plt.grid(True)
    plt.savefig(PLOT_PATH)
    plt.clf()

# === COMPETITION ===
def compete(model_a, model_b, tokenizer, dataset):
    wins = {"A": 0, "B": 0}
    explanations = []
    for item in dataset:
        inp = tokenizer(item['q'], return_tensors='pt')
        ans_a = tokenizer.decode(model_a.generate(**inp)[0][inp['input_ids'].shape[-1]:], skip_special_tokens=True).strip()
        ans_b = tokenizer.decode(model_b.generate(**inp)[0][inp['input_ids'].shape[-1]:], skip_special_tokens=True).strip()
        score_a = ans_a.lower().startswith(item['a'].lower())
        score_b = ans_b.lower().startswith(item['a'].lower())
        if score_a and not score_b:
            wins['A'] += 1
            explanations.append(f"A explains B's mistake on '{item['q']}'")
        elif score_b and not score_a:
            wins['B'] += 1
            explanations.append(f"B explains A's mistake on '{item['q']}'")
    return wins, explanations

# === MAIN ===
def main():
    init_memory()
    with open(PROFILE_PATH, "w") as f:
        json.dump(student_profiles, f, indent=2)

    score_history = {id: [] for id in STUDENT_SELECTION}
    models = {}

    for model_id in STUDENT_SELECTION:
        model, tokenizer = load_model(model_id)
        models[model_id] = (model, tokenizer)

        for generation in range(MAX_GENERATIONS):
            acc, failed = evaluate(model, tokenizer, test_set, model_id, generation)
            score_history[model_id].append(acc)

            save_path = os.path.join(SAVE_DIR, model_id, f"gen_{generation}")
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)

            if acc >= THRESHOLD:
                continue

            augmented = []
            for item in failed:
                answers = [query_local_teacher(item['q'], t) for t in TEACHER_MODELS_LOCAL] + [query_hf_teacher(item['q'], t) for t in TEACHER_MODELS_HF]
                vote = max(set(answers), key=answers.count)
                rationale, score = reflect_on_answer(item['q'], vote)
                augmented.append({"q": item['q'], "a": vote, "rationale": rationale})

            model = retrain_student(model, tokenizer, augmented, save_path)
            models[model_id] = (model, tokenizer)

    plot_scores(score_history)
    update_leaderboard(score_history)

    print("== COMPETITION PHASE ==")
    if len(models) >= 2:
        id_a, id_b = STUDENT_SELECTION[:2]
        model_a, tok_a = models[id_a]
        model_b, tok_b = models[id_b]
        results, commentary = compete(model_a, model_b, tok_a, test_set)
        print(f"Wins: {results}")
        for comment in commentary:
            print(comment)

if __name__ == '__main__':
    main()
