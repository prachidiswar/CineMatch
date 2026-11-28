# app.py
from flask import Flask, render_template, request, jsonify
import pickle
import json
import os
import datetime
import urllib.parse

app = Flask(__name__)

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, 'datasets')

# Load catalog and models
print("Loading CineMatch datasets & recommendation engine...")
with open(os.path.join(BASE_DIR, 'movies_catalog.pkl'), 'rb') as f:
    movies_catalog = pickle.load(f)

with open(os.path.join(BASE_DIR, 'title_to_id.pkl'), 'rb') as f:
    title_to_id = pickle.load(f)

with open(os.path.join(BASE_DIR, 'hybrid_recommendations.pkl'), 'rb') as f:
    hybrid_recommendations = pickle.load(f)

with open(os.path.join(BASE_DIR, 'search_index.json'), 'r', encoding='utf-8') as f:
    search_index = json.load(f)

# Poster cache
poster_cache = {}
poster_cache_file = os.path.join(DATASETS_DIR, 'poster_cache.json')
if os.path.exists(poster_cache_file):
    try:
        with open(poster_cache_file, 'r', encoding='utf-8') as f:
            poster_cache = json.load(f)
    except Exception as e:
        print("Notice: could not load poster cache file:", e)

print(f"Loaded {len(movies_catalog)} movies and {len(hybrid_recommendations)} recommendation sets.")

def enrich_movie(movie_dict, match_pct=None):
    """Enriches movie dictionary with full poster/backdrop URLs and trailer query."""
    m = dict(movie_dict)
    mid_str = str(m['id'])
    
    # Get poster / backdrop from cached or catalog
    poster_path = m.get('poster_path')
    backdrop_path = m.get('backdrop_path')
    
    if not poster_path and mid_str in poster_cache:
        poster_path = poster_cache[mid_str].get('poster_path')
        backdrop_path = poster_cache[mid_str].get('backdrop_path')
        m['tagline'] = m.get('tagline') or poster_cache[mid_str].get('tagline', '')
        
    if poster_path:
        m['poster_url'] = f"https://image.tmdb.org/t/p/w500{poster_path}"
        m['poster_thumb'] = f"https://image.tmdb.org/t/p/w200{poster_path}"
    else:
        m['poster_url'] = None
        m['poster_thumb'] = None
        
    if backdrop_path:
        m['backdrop_url'] = f"https://image.tmdb.org/t/p/w1280{backdrop_path}"
    else:
        m['backdrop_url'] = None
        
    if match_pct is not None:
        m['match_percentage'] = match_pct
    else:
        # Default match score based on popularity/rating
        m['match_percentage'] = min(99, max(75, int(m.get('weighted_rating', 7.0) * 11)))
        
    # Official trailer search URL & embed
    q = urllib.parse.quote(f"{m['title']} {m['year']} official trailer")
    m['trailer_embed'] = f"https://www.youtube.com/embed?listType=search&list={q}"
    m['trailer_url'] = f"https://www.youtube.com/results?search_query={q}"
    
    return m

def find_movie_id(query):
    """Finds movie ID from exact title, case-insensitive match, or fuzzy search."""
    if not query:
        return None
    query_clean = str(query).strip().lower()
    
    # Check title_to_id directly
    if query_clean in title_to_id:
        return title_to_id[query_clean]
        
    # Check for prefix or partial match
    for title_k, mid in title_to_id.items():
        if query_clean == title_k:
            return mid
            
    for title_k, mid in title_to_id.items():
        if title_k.startswith(query_clean) or query_clean in title_k:
            return mid
            
    return None

def get_recommendations_for_movie(movie_identifier, limit=12):
    """Returns top recommended movies enriched with metadata."""
    if isinstance(movie_identifier, int):
        mid = movie_identifier
    else:
        mid = find_movie_id(movie_identifier)
        
    if not mid or mid not in movies_catalog:
        return None, []
        
    target_movie = enrich_movie(movies_catalog[mid])
    recs_raw = hybrid_recommendations.get(mid, [])
    
    recommended_movies = []
    for r_mid, match_pct in recs_raw[:limit]:
        if r_mid in movies_catalog:
            rm = enrich_movie(movies_catalog[r_mid], match_pct=match_pct)
            recommended_movies.append(rm)
            
    return target_movie, recommended_movies

def get_movie_of_the_day():
    """Curates a featured high-rated movie based on current day of year."""
    today = datetime.date.today()
    day_num = today.toordinal()
    
    # Pool of high-quality acclaimed movies
    acclaimed = [
        mid for mid, m in movies_catalog.items()
        if m['vote_average'] >= 7.8 and m['vote_count'] >= 1000
    ]
    if not acclaimed:
        acclaimed = list(movies_catalog.keys())
        
    selected_mid = acclaimed[day_num % len(acclaimed)]
    return enrich_movie(movies_catalog[selected_mid], match_pct=99)

def get_trending_movies(limit=10):
    """Returns top popular trending movies."""
    sorted_movies = sorted(
        movies_catalog.values(),
        key=lambda x: x['popularity'],
        reverse=True
    )
    return [enrich_movie(m) for m in sorted_movies[:limit]]

def get_top_rated_movies(limit=10):
    """Returns highest Bayesian rated movies."""
    sorted_movies = sorted(
        movies_catalog.values(),
        key=lambda x: x['weighted_rating'],
        reverse=True
    )
    return [enrich_movie(m) for m in sorted_movies[:limit]]

MOOD_GENRE_MAP = {
    'adrenaline': ['Action', 'Thriller', 'Adventure'],
    'comedy': ['Comedy', 'Family', 'Animation'],
    'scifi': ['Science Fiction', 'Mystery'],
    'drama': ['Drama', 'Romance'],
    'horror': ['Horror', 'Thriller'],
    'fantasy': ['Fantasy', 'Adventure']
}

def get_mood_movies(mood_key, limit=10):
    """Returns top rated movies matching a selected mood."""
    target_genres = set(MOOD_GENRE_MAP.get(mood_key, ['Action']))
    matching = [
        m for m in movies_catalog.values()
        if target_genres.intersection(set(m['genres'])) and m['vote_count'] >= 300
    ]
    matching.sort(key=lambda x: (x['weighted_rating'], x['popularity']), reverse=True)
    return [enrich_movie(m) for m in matching[:limit]]

def get_genre_movies(genre_name, limit=10):
    """Returns movies for a specific genre."""
    matching = [
        m for m in movies_catalog.values()
        if genre_name in m['genres'] and m['vote_count'] >= 200
    ]
    matching.sort(key=lambda x: (x['weighted_rating'], x['popularity']), reverse=True)
    return [enrich_movie(m) for m in matching[:limit]]


# ROUTES

@app.route('/')
def index():
    featured = get_movie_of_the_day()
    trending = get_trending_movies(12)
    top_rated = get_top_rated_movies(12)
    adrenaline = get_mood_movies('adrenaline', 10)
    comedy = get_mood_movies('comedy', 10)
    scifi = get_mood_movies('scifi', 10)
    
    # Check if a movie was requested via GET param
    selected_query = request.args.get('movie', '').strip()
    target_movie = None
    recommendations = []
    
    if selected_query:
        target_movie, recommendations = get_recommendations_for_movie(selected_query, limit=12)
        
    return render_template(
        'index.html',
        featured_movie=featured,
        trending_movies=trending,
        top_rated_movies=top_rated,
        adrenaline_movies=adrenaline,
        comedy_movies=comedy,
        scifi_movies=scifi,
        target_movie=target_movie,
        recommendations=recommendations,
        selected_movie=selected_query,
        movie_titles_json=json.dumps([m['title'] for m in search_index], ensure_ascii=False)
    )

@app.route('/recommend', methods=['POST', 'GET'])
def recommend():
    query = request.form.get('movie') or request.args.get('movie', '')
    query = query.strip()
    
    target_movie, recommendations = get_recommendations_for_movie(query, limit=12)
    
    featured = get_movie_of_the_day()
    trending = get_trending_movies(10)
    top_rated = get_top_rated_movies(10)
    adrenaline = get_mood_movies('adrenaline', 8)
    comedy = get_mood_movies('comedy', 8)
    scifi = get_mood_movies('scifi', 8)
    
    return render_template(
        'index.html',
        featured_movie=target_movie or featured,
        trending_movies=trending,
        top_rated_movies=top_rated,
        adrenaline_movies=adrenaline,
        comedy_movies=comedy,
        scifi_movies=scifi,
        target_movie=target_movie,
        recommendations=recommendations,
        selected_movie=query,
        has_searched=True,
        movie_titles_json=json.dumps([m['title'] for m in search_index], ensure_ascii=False)
    )

@app.route('/api/recommend')
def api_recommend():
    query = request.args.get('movie', '').strip()
    mid_arg = request.args.get('id', None)
    
    if mid_arg and mid_arg.isdigit():
        target_movie, recs = get_recommendations_for_movie(int(mid_arg), limit=15)
    else:
        target_movie, recs = get_recommendations_for_movie(query, limit=15)
        
    if not target_movie:
        return jsonify({
            'success': False,
            'message': f"Movie '{query}' not found. Please try another title."
        }), 404
        
    return jsonify({
        'success': True,
        'target_movie': target_movie,
        'recommendations': recs,
        'count': len(recs)
    })

@app.route('/api/movie/<int:movie_id>')
def api_movie_details(movie_id):
    if movie_id not in movies_catalog:
        return jsonify({'success': False, 'message': 'Movie not found'}), 404
        
    movie = enrich_movie(movies_catalog[movie_id])
    _, more_like_this = get_recommendations_for_movie(movie_id, limit=8)
    
    return jsonify({
        'success': True,
        'movie': movie,
        'more_like_this': more_like_this
    })

@app.route('/api/search')
def api_search():
    q = request.args.get('q', '').strip().lower()
    if not q:
        return jsonify([])
        
    matches = []
    # Prefix matches first
    for item in search_index:
        t_low = item['title'].lower()
        if t_low.startswith(q):
            matches.append(item)
            if len(matches) >= 8:
                break
                
    # Substring matches next
    if len(matches) < 8:
        for item in search_index:
            t_low = item['title'].lower()
            if q in t_low and item not in matches:
                matches.append(item)
                if len(matches) >= 8:
                    break
                    
    return jsonify(matches)

@app.route('/api/mood/<mood_key>')
def api_mood(mood_key):
    movies = get_mood_movies(mood_key.lower(), limit=15)
    return jsonify({
        'success': True,
        'mood': mood_key,
        'movies': movies
    })

@app.route('/api/genre/<genre_name>')
def api_genre(genre_name):
    movies = get_genre_movies(genre_name.capitalize(), limit=15)
    return jsonify({
        'success': True,
        'genre': genre_name,
        'movies': movies
    })

@app.route('/api/movie_of_the_day')
def api_movie_of_the_day():
    return jsonify({
        'success': True,
        'movie': get_movie_of_the_day()
    })

if __name__ == '__main__':
    # Start CineMatch server
    port = int(os.environ.get('PORT', 5000))
    print(f"CineMatch server starting at http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)
