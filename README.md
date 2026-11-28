# CineMatch - Intelligent Movie Recommendation Platform

> **Department of Computer Science & Engineering**  
> **Noida Institute of Engineering and Technology (NIET), Greater Noida**  
> Affiliated to Dr. A.P.J. Abdul Kalam Technical University (AKTU), Lucknow  

---

## 📽️ Project Summary

**CineMatch** is a personalized movie recommendation system designed with an authentic **Netflix UI**. It combines **Content-Based Filtering (NLP TF-IDF with Director, Cast, and Genre weighting)** and **Bayesian Weighted Rating Distance Calculations** to produce highly accurate, real-time movie suggestions.

### Key Highlights & Features
1. **Large & Accurate Dataset**:
   - Built on the benchmark TMDB dataset comprising **4,803 movies** across decades.
   - Extracts comprehensive metadata: Director, Top 4 Cast members, Keywords, Genres, Runtime, Overview, and Release Year.
   - High-accuracy recommendation engine: Director ($4\times$), Genres ($3\times$), Keywords ($2\times$), and Cast ($2\times$) with sublinear TF-IDF and Jaccard genre scoring.
2. **Authentic Netflix UI (Strictly Zero Blue)**:
   - Designed with deep charcoal/black palettes (`#0c0c0c`, `#141414`), signature Netflix Red (`#E50914`), white typography, and Netflix Green match badges (`98% Match`).
   - Absolutely **no blue colors** used anywhere.
   - **Background Collage**: Features the uploaded movie poster collage with a dark radial Netflix gradient overlay.
3. **Netflix Hero Billboard & Carousels**:
   - Hero banner highlighting the "Movie of the Day" with backdrop, synopsis, ratings, and "Play Trailer" action.
   - Horizontal carousels for Trending Blockbusters, Critically Acclaimed, and Mood-based categories.
4. **Interactive Video Trailer & Details Modal**:
   - Clicking any movie card opens a full Netflix-style modal with the official YouTube trailer embed, full synopsis, crew, and a "More Like This" recommendation shelf.
5. **Voice-Assistant Navigation**:
   - Built-in Web Speech API voice search. Users can speak movie titles (e.g., *"Recommend Inception"*, *"Iron Man"*).
6. **Interactive Watchlist**:
   - One-click bookmarking with persistent client-side storage.

---

## 🚀 How to Run the Project

### Running CineMatch
From `E:\BTECH\Projects\CINEMATCH`, run:
```bash
python app.py
```
*(or `python run_cinematch.py`)*

Open your browser at:
```
http://127.0.0.1:5000
```

---

## 👥 Project Team & Supervision

- **Prachi Diswar** (Roll No: 2301330100143)
- **Diya Garg** (Roll No: 2301330100083)
- **Prashant Shekhar** (Roll No: 2301330100149)
- **Rahul Dev Singh** (Roll No: 2301330100158)

- **Project Guide:** Mrs. Rashmi Bhardwaj (*Assistant Professor, CSE*)
- **Head of Department:** Dr. Kumud Saxena (*CSE / CSE-R / M-Tech*)
