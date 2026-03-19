# ResearchCheck
## AI-Driven NLP Framework for Semantic Similarity Detection

A full-stack web application that helps students, panelists, and research coordinators instantly check if a proposed thesis already exists, is similar in scope, or has the same title but different implementation.

---

## Quick Start

### 1. Install Python 3.10+
Download from https://www.python.org/downloads/

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> The first run will download the Sentence-BERT model (~90 MB). Subsequent runs are instant.

### 4. Run the app
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:5000
```

---

## Demo Login Credentials

| Role           | Username     | Password      | Department           |
|--------------- |------------- |-------------- |--------------------- |
| Admin          | admin        | admin123      | Computer Science     |
| Panelist       | panelist1    | panelist123   | Computer Science     |
| Student        | student1     | student123    | Computer Science     |
| Admin (IT)     | admin_it     | admin123      | Information Technology |
| Admin (IS)     | admin_is     | admin123      | Information Systems  |
| Admin (Gen)    | admin_gen    | admin123      | General              |

---

## Features

- **Similarity Detection** — Combines title + objectives + scope into a single text, converts to embeddings using Sentence-BERT (`all-MiniLM-L6-v2`), and computes cosine similarity against all existing entries.
- **Three Verdict Levels**:
  - ✅ Acceptable — below 70%
  - ⚠️ Highly Similar — 70%–89%
  - ❌ Duplicate — 90%–100%
- **Smart Suggestions** — Detects new keywords in the proposed title not seen in existing research.
- **Multi-Department Support** — Each user is scoped to their own department.
- **Admin Dashboard** — Add, edit, delete entries; filter by department; live search.
- **50 Pre-loaded Records** — Covering Computer Science, Information Technology, and Information Systems departments (2024–2026).

---

## File Structure

```
Search Engine/
├── app.py               ← Flask routes and application entry point
├── dataset.json         ← 50 pre-loaded research records
├── requirements.txt
├── README.md
├── model/
│   └── similarity.py    ← NLP pipeline (Sentence-BERT + cosine similarity)
├── database/
│   ├── db.py            ← SQLite helpers and CRUD functions
│   └── db.sqlite        ← Auto-created on first run
├── templates/
│   ├── login.html
│   ├── index.html       ← Student / Panelist analysis form
│   ├── results.html     ← Analysis results page
│   ├── admin.html       ← Admin dashboard
│   └── edit.html        ← Edit research entry
└── static/
    └── style.css
```

---

## Tech Stack

| Layer      | Technology                                   |
|----------- |--------------------------------------------- |
| Backend    | Python 3.10+, Flask 3.x                      |
| NLP / AI   | Sentence-BERT (`all-MiniLM-L6-v2`), scikit-learn |
| Database   | SQLite (via `sqlite3` standard library)      |
| Frontend   | HTML5, Bootstrap 5.3, Bootstrap Icons        |

---

## Flask Routes

| Route               | Method    | Description                          |
|-------------------- |---------- |------------------------------------- |
| `/`                 | GET       | Main analysis form (login required)  |
| `/analyze`          | POST      | Run NLP similarity analysis          |
| `/admin`            | GET       | Admin dashboard                      |
| `/add`              | POST      | Add a new research entry             |
| `/edit/<id>`        | GET, POST | Edit an existing entry               |
| `/delete/<id>`      | POST      | Delete an entry                      |
| `/login`            | GET, POST | Login page                           |
| `/logout`           | GET       | Logout                               |
| `/api/analyze`      | POST      | JSON API endpoint                    |
