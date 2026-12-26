import os
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import text
from sqlmodel import Session, create_engine

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

engine = create_engine(DATABASE_URL, pool_pre_ping=True) if DATABASE_URL else None


def get_session():
    if engine is None:
        raise HTTPException(status_code=503, detail="尚未設定環境變數 DATABASE_URL")
    with Session(engine) as session:
        yield session


VECTOR_DATABASE_PATH = os.getenv("VECTOR_DATABASE_PATH", "").strip()
VECTOR_DATABASE_API_KEY = os.getenv("VECTOR_DATABASE_API_KEY", "").strip()

qdrant_client: QdrantClient | None = None
if VECTOR_DATABASE_PATH and VECTOR_DATABASE_API_KEY:
    qdrant_client = QdrantClient(
        url=VECTOR_DATABASE_PATH,
        api_key=VECTOR_DATABASE_API_KEY,
    )

app = FastAPI(title="Music Recommendation System API")


@app.get("/")
def read_root():
    return {"message": "Hello Music Recommendation System!"}


@app.get("/health")
def health_check():
    db_status = "not_configured"
    counts = {}
    if engine is not None:
        try:
            with Session(engine) as session:
                session.execute(text("SELECT 1"))
                db_status = "connected"
                try:
                    counts["spotify_tracks"] = session.execute(
                        text("SELECT COUNT(*) FROM spotify_tracks")
                    ).scalar()
                    counts["user_song_plays"] = session.execute(
                        text("SELECT COUNT(*) FROM user_song_plays")
                    ).scalar()
                except Exception:
                    counts = {"note": "資料表尚未建立，請先執行 seed_cloud.py"}
        except Exception as e:
            db_status = f"error: {e}"

    qdrant_status = "not_configured"
    collections = []
    if qdrant_client is not None:
        try:
            resp = qdrant_client.get_collections()
            qdrant_status = "connected"
            collections = [c.name for c in resp.collections]
        except Exception as e:
            qdrant_status = f"error: {e}"

    return {
        "database": db_status,
        "counts": counts,
        "qdrant": qdrant_status,
        "collections": collections,
    }


@app.get("/songs/", tags=["songs"])
def read_songs(
    skip: int = 0,
    limit: int = Query(default=20, le=100),
    session: Session = Depends(get_session),
):
    rows = session.execute(
        text("SELECT * FROM spotify_tracks ORDER BY track_id LIMIT :limit OFFSET :skip"),
        {"limit": limit, "skip": skip},
    ).mappings().all()
    return [dict(r) for r in rows]


@app.get("/songs/{song_id}", tags=["songs"])
def read_song(song_id: str, session: Session = Depends(get_session)):
    row = session.execute(
        text("SELECT * FROM spotify_tracks WHERE track_id = :song_id LIMIT 1"),
        {"song_id": song_id},
    ).mappings().first()
    if row is None:
        raise HTTPException(status_code=404, detail="Song not found")
    return dict(row)


@app.get("/search", tags=["songs"])
def search_songs(
    query: str = Query(..., min_length=1),
    limit: int = Query(default=20, le=100),
    session: Session = Depends(get_session),
):
    pattern = f"%{query}%"
    rows = session.execute(
        text(
            "SELECT track_id, track_name, artists, album_name, track_genre, popularity "
            "FROM spotify_tracks "
            "WHERE track_name ILIKE :q OR artists ILIKE :q "
            "ORDER BY popularity DESC LIMIT :limit"
        ),
        {"q": pattern, "limit": limit},
    ).mappings().all()
    return [dict(r) for r in rows]


@app.get("/users/", tags=["users"])
def read_users(
    skip: int = 0,
    limit: int = Query(default=20, le=100),
    session: Session = Depends(get_session),
):
    rows = session.execute(
        text(
            "SELECT DISTINCT user_id FROM user_song_plays "
            "ORDER BY user_id LIMIT :limit OFFSET :skip"
        ),
        {"limit": limit, "skip": skip},
    ).mappings().all()
    return [dict(r) for r in rows]


@app.get("/users/{user_id}", tags=["users"])
def read_user_history(
    user_id: str,
    limit: int = Query(default=20, le=100),
    session: Session = Depends(get_session),
):
    rows = session.execute(
        text(
            "SELECT p.id, p.user_id, p.song_id, p.play_count, "
            "t.track_name, t.artists, t.track_genre "
            "FROM user_song_plays p "
            "LEFT JOIN spotify_tracks t ON p.song_id = t.track_id "
            "WHERE p.user_id = :user_id "
            "ORDER BY p.play_count DESC LIMIT :limit"
        ),
        {"user_id": user_id, "limit": limit},
    ).mappings().all()
    if not rows:
        raise HTTPException(status_code=404, detail="User history not found")
    return [dict(r) for r in rows]


@app.get("/users/{user_id}/recommendations", tags=["users"])
def get_recommendations(
    user_id: str,
    collection_name: str = "music_vectors",
    top_k: int = Query(default=10, le=50),
    session: Session = Depends(get_session),
):
    if qdrant_client is None:
        raise HTTPException(status_code=503, detail="Qdrant Cloud 尚未設定環境變數")

    history = session.execute(
        text(
            "SELECT song_id FROM user_song_plays "
            "WHERE user_id = :user_id ORDER BY play_count DESC LIMIT 1"
        ),
        {"user_id": user_id},
    ).mappings().first()
    if history is None:
        raise HTTPException(status_code=404, detail="找不到使用者聆聽紀錄")

    seed_song_id = str(history["song_id"])
    existing = [c.name for c in qdrant_client.get_collections().collections]
    if collection_name not in existing:
        raise HTTPException(
            status_code=404,
            detail=f"Qdrant collection '{collection_name}' 尚未建立",
        )

    points = []
    try:
        points, _ = qdrant_client.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="song_id",
                        match=MatchValue(value=seed_song_id),
                    )
                ]
            ),
            limit=1,
            with_vectors=True,
        )
    except Exception:
        points = []

    if not points:
        points, _ = qdrant_client.scroll(
            collection_name=collection_name,
            limit=1,
            with_vectors=True,
        )

    if not points or points[0].vector is None:
        return {
            "user_id": user_id,
            "seed_song_id": seed_song_id,
            "recommendations": [],
        }

    seed_vector = points[0].vector
    if isinstance(seed_vector, dict):
        seed_vector = next(iter(seed_vector.values()))

    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=seed_vector,
        limit=top_k + 1,
    )
    recs = [
        {"id": p.id, "score": round(p.score, 6), "payload": p.payload}
        for p in results.points
        if (p.payload or {}).get("song_id") != seed_song_id
    ][:top_k]

    return {
        "user_id": user_id,
        "seed_song_id": seed_song_id,
        "recommendations": recs,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
