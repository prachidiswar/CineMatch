# run_cinematch.py - CineMatch Launcher
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
os.chdir(current_dir)

from app import app

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("=" * 65)
    print("🎬 CINEMATCH - Intelligent Netflix-Styled Recommendation System")
    print(f"🚀 Server running at: http://127.0.0.1:{port}")
    print("=" * 65)
    app.run(host='0.0.0.0', port=port, debug=False)
