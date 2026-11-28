# build_engine.py - CineMatch High-Accuracy Recommendation Engine
import pandas as pd
import numpy as np
import ast
import json
import os
import pickle
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build():
    print("Building CineMatch High-Accuracy Recommendation Engine...")
    t0 = time.time()
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    datasets_dir = os.path.join(base_dir, 'datasets')
    output_dir = base_dir
    
    movies_csv = os.path.join(datasets_dir, 'tmdb_5000_movies.csv')
    credits_csv = os.path.join(datasets_dir, 'tmdb_5000_credits.csv')
    poster_cache_path = os.path.join(datasets_dir, 'poster_cache.json')
    
    df_movies = pd.read_csv(movies_csv)
    df_credits = pd.read_csv(credits_csv)
    
    # Merge datasets
    df = df_movies.merge(df_credits, on='title')
    
    # Load poster cache if exists
    poster_cache = {}
    if os.path.exists(poster_cache_path):
        try:
            with open(poster_cache_path, 'r') as f:
                poster_cache = json.load(f)
        except Exception as e:
            print("Notice: could not load poster cache:", e)

    def parse_json(text):
        try:
            return [i['name'] for i in ast.literal_eval(text)]
        except:
            return []

    def get_director(text):
        try:
            for i in ast.literal_eval(text):
                if i.get('job') == 'Director':
                    return i['name']
        except:
            pass
        return ''

    df['genre_list'] = df['genres'].apply(parse_json)
    df['keyword_list'] = df['keywords'].apply(parse_json)
    df['cast_list'] = df['cast'].apply(lambda x: parse_json(x)[:5])
    df['director'] = df['crew'].apply(get_director)

    def clean_token(s):
        return s.replace(' ', '').replace('-', '').replace("'", "").lower()

    df['genres_clean'] = df['genre_list'].apply(lambda l: [clean_token(x) for x in l])
    df['keywords_clean'] = df['keyword_list'].apply(lambda l: [clean_token(x) for x in l])
    df['cast_clean'] = df['cast_list'].apply(lambda l: [clean_token(x) for x in l])
    df['director_clean'] = df['director'].apply(lambda d: [clean_token(d)] if d else [])
    df['overview_clean'] = df['overview'].fillna('').apply(lambda x: [w.lower() for w in x.split()])

    # Build weighted soup for high NLP accuracy
    df['soup'] = df.apply(lambda r: ' '.join(
        r['director_clean'] * 4 +
        r['genres_clean'] * 3 +
        r['keywords_clean'] * 2 +
        r['cast_clean'] * 2 +
        r['overview_clean']
    ), axis=1)

    print("Fitting TF-IDF Vectorizer on 10,000 features...")
    tfidf = TfidfVectorizer(max_features=10000, stop_words='english', sublinear_tf=True)
    matrix = tfidf.fit_transform(df['soup'])

    print("Computing Cosine Similarity...")
    sim = cosine_similarity(matrix)

    # Bayesian Weighted Rating
    vote_avg = df['vote_average'].fillna(0).values
    vote_cnt = df['vote_count'].fillna(0).values
    C = vote_avg.mean()
    m = np.percentile(vote_cnt, 55)
    bayesian_rating = (vote_cnt / (vote_cnt + m)) * vote_avg + (m / (vote_cnt + m)) * C
    norm_rating = (bayesian_rating - bayesian_rating.min()) / (bayesian_rating.max() - bayesian_rating.min() + 1e-6)

    genre_sets = [set(g) for g in df['genre_list']]
    directors = df['director'].values
    titles = df['title'].values
    movie_ids = df['id'].values

    # Precompute hybrid recommendations for each movie
    print("Generating Hybrid Recommendations matrix...")
    recommendations_db = {}
    n_movies = len(df)
    
    for idx in range(n_movies):
        mid = int(movie_ids[idx])
        target_genres = genre_sets[idx]
        target_dir = directors[idx]
        
        raw_scores = sim[idx]
        scored_candidates = []
        
        for j in range(n_movies):
            if j == idx:
                continue
            c_sim = raw_scores[j]
            
            # Genre Jaccard
            other_genres = genre_sets[j]
            if target_genres and other_genres:
                jaccard = len(target_genres & other_genres) / len(target_genres | other_genres)
            else:
                jaccard = 0.0
                
            # Director bonus
            d_bonus = 0.20 if (target_dir and target_dir == directors[j]) else 0.0
            
            # Hybrid combined score
            raw_hybrid = (0.50 * c_sim + 0.30 * jaccard + d_bonus) * (0.85 + 0.15 * norm_rating[j])
            
            # Calculate a realistic Netflix Match %
            match_pct = min(99, max(68, int(round((raw_hybrid / 0.55) * 40 + 58))))
            scored_candidates.append((int(movie_ids[j]), match_pct, raw_hybrid))
            
        # Top 30 similar movies
        scored_candidates.sort(key=lambda x: x[2], reverse=True)
        recommendations_db[mid] = [(item[0], item[1]) for item in scored_candidates[:30]]

    # Prepare complete Movie Metadata dictionary
    print("Packaging rich movie catalog metadata...")
    movies_catalog = {}
    title_to_id = {}
    search_index = []

    for idx, row in df.iterrows():
        mid = int(row['id'])
        title = str(row['title'])
        title_lower = title.strip().lower()
        title_to_id[title_lower] = mid
        
        cached_info = poster_cache.get(str(mid), {})
        poster_path = cached_info.get('poster_path')
        backdrop_path = cached_info.get('backdrop_path')
        
        # Release year
        release_date = str(row['release_date']) if pd.notna(row['release_date']) else ''
        year = release_date[:4] if len(release_date) >= 4 else 'N/A'
        
        # Runtime formatted
        runtime_min = int(row['runtime']) if pd.notna(row['runtime']) and row['runtime'] > 0 else 0
        if runtime_min > 0:
            hrs = runtime_min // 60
            mins = runtime_min % 60
            runtime_str = f"{hrs}h {mins}m" if hrs > 0 else f"{mins}m"
        else:
            runtime_str = "1h 50m"
            
        overview = str(row['overview']) if pd.notna(row['overview']) else "No overview available."
        tagline = str(row['tagline']) if pd.notna(row['tagline']) and str(row['tagline']).strip() != 'nan' else ""
        
        movie_obj = {
            'id': mid,
            'title': title,
            'year': year,
            'release_date': release_date,
            'runtime': runtime_str,
            'runtime_min': runtime_min,
            'vote_average': round(float(row['vote_average']), 1) if pd.notna(row['vote_average']) else 7.0,
            'vote_count': int(row['vote_count']) if pd.notna(row['vote_count']) else 0,
            'popularity': round(float(row['popularity']), 1) if pd.notna(row['popularity']) else 0.0,
            'weighted_rating': round(float(bayesian_rating[idx]), 2),
            'genres': row['genre_list'],
            'director': row['director'] if row['director'] else "Unknown",
            'cast': row['cast_list'],
            'overview': overview,
            'tagline': tagline,
            'poster_path': poster_path,
            'backdrop_path': backdrop_path
        }
        movies_catalog[mid] = movie_obj
        
        search_index.append({
            'id': mid,
            'title': title,
            'year': year,
            'genres': row['genre_list'][:2],
            'rating': movie_obj['vote_average'],
            'poster': f"https://image.tmdb.org/t/p/w200{poster_path}" if poster_path else None
        })

    # Save to disk
    print(f"Saving compiled models to {output_dir}...")
    with open(os.path.join(output_dir, 'movies_catalog.pkl'), 'wb') as f:
        pickle.dump(movies_catalog, f)
        
    with open(os.path.join(output_dir, 'title_to_id.pkl'), 'wb') as f:
        pickle.dump(title_to_id, f)
        
    with open(os.path.join(output_dir, 'hybrid_recommendations.pkl'), 'wb') as f:
        pickle.dump(recommendations_db, f)
        
    with open(os.path.join(output_dir, 'search_index.json'), 'w', encoding='utf-8') as f:
        json.dump(search_index, f, ensure_ascii=False)

    legacy_titles = pd.Series([m['title'] for m in movies_catalog.values()], index=range(len(movies_catalog)))
    with open(os.path.join(output_dir, 'movie_list.pkl'), 'wb') as f:
        pickle.dump(legacy_titles, f)

    print(f"Engine built successfully in {time.time()-t0:.2f}s!")
    print(f"Total Movies: {len(movies_catalog)}")
    print(f"Total Recommendations mapped: {len(recommendations_db)}")

if __name__ == '__main__':
    build()
