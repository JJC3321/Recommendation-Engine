"""
FastAPI Backend for Location-Based Social Recommendation Engine
Provides recommendations based on Location (PostGIS) AND Interest (pgvector)
"""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import psycopg2
from psycopg2.extras import RealDictCursor
import os
from dotenv import load_dotenv
import redis
import json
import sys

# Add model directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

load_dotenv()

# Initialize Two-Tower Model (lazy loading)
_model_engine = None

def get_model_engine():
    """Get or initialize the recommendation model engine"""
    global _model_engine
    if _model_engine is None:
        try:
            from model.twoTowerModel import RecommendationEngine
            _model_engine = RecommendationEngine()
            _model_engine.load_mappings()
            _model_engine.initialize_model()
            print("Two-Tower Model initialized successfully")
            
            # Train the compatibility model
            try:
                print("Training compatibility model...")
                _model_engine.train_compatibility_model(epochs=20, batch_size=16, learning_rate=0.001)
                print("Compatibility model trained successfully")
            except Exception as e:
                print(f"Warning: Could not train compatibility model: {e}")
                print("Compatibility model will use untrained weights")
        except Exception as e:
            print(f"Warning: Could not initialize Two-Tower Model: {e}")
            print("Falling back to distance-based scoring")
            _model_engine = None
    return _model_engine

app = FastAPI(title="Recommendation Engine API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database connection
def get_db_connection():
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        database=os.getenv("DB_NAME", "rec_engine"),
        user=os.getenv("DB_USER", "admin"),
        password=os.getenv("DB_PASSWORD", "password123"),
        port=os.getenv("DB_PORT", "5433")
    )
    return conn

# Redis connection
def get_redis_client():
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        decode_responses=True
    )

# Pydantic Models
class InteractionLog(BaseModel):
    user_id: int
    venue_id: int
    dwell_time_ms: int
    filter_used: Optional[str] = None

class RecommendationRequest(BaseModel):
    user_id: int
    latitude: float
    longitude: float
    radius_km: float = 5.0
    limit: int = 10

class BookingRequest(BaseModel):
    user_id: int
    venue_id: int

# API Endpoints

@app.get("/")
async def root():
    return {"message": "Recommendation Engine API", "status": "running"}

@app.post("/interactions/log")
async def log_interaction(interaction: InteractionLog):
    """
    Log user interaction (time spent at venue).
    This pushes to Redis Streams for async processing by the worker.
    """
    redis_client = get_redis_client()
    
    # Push to Redis Streams
    stream_data = {
        "user_id": str(interaction.user_id),
        "venue_id": str(interaction.venue_id),
        "dwell_time_ms": str(interaction.dwell_time_ms),
        "filter_used": interaction.filter_used or ""
    }
    
    try:
        stream_id = redis_client.xadd("interaction_stream", stream_data)
        return {
            "status": "logged",
            "stream_id": stream_id,
            "message": "Interaction queued for processing"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to log interaction: {str(e)}")

@app.post("/recommendations")
async def get_recommendations(request: RecommendationRequest):
    """
    Get recommendations based on Location (PostGIS) AND Interest (pgvector).
    Uses hybrid search: spatial proximity + vector similarity.
    """
    conn = get_db_connection()
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    
    try:
        # Get user's interest vector
        cursor.execute(
            "SELECT interest_vector, current_location FROM users WHERE id = %s",
            (request.user_id,)
        )
        user_data = cursor.fetchone()
        
        if not user_data:
            raise HTTPException(status_code=404, detail="User not found")
        
        interest_vector = user_data['interest_vector']
        user_location = user_data['current_location']
        
        # Update user's current location
        cursor.execute(
            """
            UPDATE users 
            SET current_location = ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography
            WHERE id = %s
            """,
            (request.longitude, request.latitude, request.user_id)
        )
        conn.commit()
        
        # Check if vector type exists
        cursor.execute("""
            SELECT EXISTS (
                SELECT 1 FROM pg_type WHERE typname = 'vector'
            ) AS vector_exists;
        """)
        vector_exists = cursor.fetchone()['vector_exists']
        
        # Hybrid Query: Location + Interest Similarity (or just Location if vector not available)
        # 1. Filter by spatial proximity (PostGIS)
        # 2. Rank by vector similarity (pgvector) if available, otherwise by distance
        if vector_exists and interest_vector is not None:
            # Use vector similarity if available
            query = """
            WITH nearby_venues AS (
                SELECT 
                    v.id,
                    v.name,
                    v.category,
                    v.features_vector,
                    v.inventory_api_endpoint,
                    ST_Distance(
                        v.location,
                        ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography
                    ) / 1000.0 AS distance_km
                FROM venues v
                WHERE ST_DWithin(
                    v.location,
                    ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography,
                    %s * 1000
                )
            )
            SELECT 
                id,
                name,
                category,
                distance_km,
                inventory_api_endpoint,
                CASE 
                    WHEN features_vector IS NOT NULL AND %s IS NOT NULL
                    THEN 1 - (features_vector <=> %s::vector)
                    ELSE 0.5
                END AS similarity_score
            FROM nearby_venues
            ORDER BY similarity_score DESC, distance_km ASC
            LIMIT %s
            """
            cursor.execute(
                query,
                (
                    request.longitude, request.latitude,
                    request.longitude, request.latitude, request.radius_km,
                    interest_vector, interest_vector,
                    request.limit
                )
            )
        else:
            # Fallback: Calculate similarity score based on distance
            # Closer venues get higher scores (inverse distance, normalized to 0-1)
            query = """
            WITH nearby_venues AS (
                SELECT 
                    v.id,
                    v.name,
                    v.category,
                    v.inventory_api_endpoint,
                    ST_Distance(
                        v.location,
                        ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography
                    ) / 1000.0 AS distance_km
                FROM venues v
                WHERE ST_DWithin(
                    v.location,
                    ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography,
                    %s * 1000
                )
            )
            SELECT 
                id,
                name,
                category,
                distance_km,
                inventory_api_endpoint,
                CASE 
                    WHEN distance_km = 0 THEN 1.0
                    ELSE GREATEST(0.1, 1.0 - (distance_km / %s))
                END AS similarity_score
            FROM nearby_venues
            ORDER BY similarity_score DESC, distance_km ASC
            LIMIT %s
            """
            cursor.execute(
                query,
                (
                    request.longitude, request.latitude,
                    request.longitude, request.latitude, request.radius_km,
                    request.radius_km,  # For normalization
                    request.limit
                )
            )
        
        results = cursor.fetchall()
        
        # Try to use Two-Tower Model for scoring if available
        model_engine = get_model_engine()
        if model_engine is not None:
            # Enhance results with Two-Tower Model predictions
            for r in results:
                try:
                    # Get ML-based score from two-tower model
                    ml_score = model_engine.predict_venue_score(
                        user_id=request.user_id,
                        venue_id=r['id'],
                        filter_id='none'
                    )
                    # Combine ML score with distance-based score (weighted average)
                    # Note: Model needs training for meaningful scores. Until trained,
                    # it will use random/untrained weights, so we weight distance more.
                    distance_score = r['similarity_score']
                    # Weight: 60% ML model, 40% distance (adjust after training)
                    combined_score = 0.6 * ml_score + 0.4 * distance_score
                    r['similarity_score'] = combined_score
                except Exception as e:
                    # If model prediction fails, keep the distance-based score
                    print(f"Warning: Model prediction failed for venue {r['id']}: {e}")
                    pass
        
        # Sort by similarity score if we updated them
        if model_engine is not None:
            results = sorted(results, key=lambda x: x['similarity_score'], reverse=True)
        
        # Get compatible users for each venue recommendation
        recommendations_list = []
        for r in results:
            rec_dict = {
                "venue_id": r['id'],
                "name": r['name'],
                "category": r['category'],
                "distance_km": round(float(r['distance_km']), 2),
                "similarity_score": round(float(r['similarity_score']), 4),
                "inventory_api_endpoint": r['inventory_api_endpoint'],
                "compatible_users": []
            }
            
            # Use machine learning model to suggest compatible user
            if model_engine is not None:
                try:
                    # Get compatible users using ML model
                    compatible_users = model_engine.get_compatible_users(
                        user_id=request.user_id,
                        venue_id=r['id'],
                        limit=1  # Get top compatible user
                    )
                    
                    if compatible_users:
                        # Get username for the compatible user
                        cursor.execute(
                            "SELECT username FROM users WHERE id = %s",
                            (compatible_users[0]['user_id'],)
                        )
                        user_data = cursor.fetchone()
                        if user_data:
                            rec_dict["compatible_users"] = [{
                                "user_id": compatible_users[0]['user_id'],
                                "username": user_data['username'],
                                "compatibility_score": round(float(compatible_users[0]['compatibility_score']), 4)
                            }]
                except Exception as e:
                    print(f"Warning: Could not get compatible users from ML model for venue {r['id']}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Fallback: Get any other user with interest vector
                    try:
                        cursor.execute(
                            """
                            SELECT id, username FROM users 
                            WHERE id != %s AND interest_vector IS NOT NULL 
                            LIMIT 1
                            """,
                            (request.user_id,)
                        )
                        fallback_user = cursor.fetchone()
                        if fallback_user:
                            rec_dict["compatible_users"] = [{
                                "user_id": fallback_user['id'],
                                "username": fallback_user['username'],
                                "compatibility_score": 0.5  # Default score when model unavailable
                            }]
                    except Exception as fallback_error:
                        print(f"Fallback also failed: {fallback_error}")
                    pass
            else:
                # Fallback if model engine is not available
                try:
                    cursor.execute(
                        """
                        SELECT id, username FROM users 
                        WHERE id != %s AND interest_vector IS NOT NULL 
                        LIMIT 1
                        """,
                        (request.user_id,)
                    )
                    fallback_user = cursor.fetchone()
                    if fallback_user:
                        rec_dict["compatible_users"] = [{
                            "user_id": fallback_user['id'],
                            "username": fallback_user['username'],
                            "compatibility_score": 0.5  # Default score when model unavailable
                        }]
                except Exception as fallback_error:
                    print(f"Fallback failed: {fallback_error}")
                    pass
            
            recommendations_list.append(rec_dict)
        
        return {
            "user_id": request.user_id,
            "recommendations": recommendations_list
        }
        
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to get recommendations: {str(e)}")
    finally:
        cursor.close()
        conn.close()

@app.post("/bookings/create")
async def create_booking(request: BookingRequest):
    """
    Request the AI Agent to book a venue.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        # Insert booking task
        cursor.execute(
            """
            INSERT INTO agent_tasks (user_id, venue_id, status)
            VALUES (%s, %s, 'PENDING')
            RETURNING id
            """,
            (request.user_id, request.venue_id)
        )
        task_id = cursor.fetchone()[0]
        conn.commit()
        
        # Trigger agent processing (in production, this would be async)
        # For demo, we'll return the task ID
        return {
            "status": "pending",
            "task_id": task_id,
            "message": "Booking request created. Agent will process shortly."
        }
        
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to create booking: {str(e)}")
    finally:
        cursor.close()
        conn.close()

@app.get("/bookings/{task_id}")
async def get_booking_status(task_id: int):
    """Get the status of a booking task."""
    conn = get_db_connection()
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    
    try:
        cursor.execute(
            """
            SELECT id, user_id, venue_id, status, result_payload, created_at
            FROM agent_tasks
            WHERE id = %s
            """,
            (task_id,)
        )
        task = cursor.fetchone()
        
        if not task:
            raise HTTPException(status_code=404, detail="Booking task not found")
        
        return dict(task)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get booking status: {str(e)}")
    finally:
        cursor.close()
        conn.close()

@app.get("/users/{user_id}")
async def get_user(user_id: int):
    """Get user information."""
    conn = get_db_connection()
    cursor = conn.cursor(cursor_factory=RealDictCursor)
    
    try:
        cursor.execute(
            """
            SELECT id, username, current_location, interest_vector, preferences, created_at
            FROM users
            WHERE id = %s
            """,
            (user_id,)
        )
        user = cursor.fetchone()
        
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        return dict(user)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get user: {str(e)}")
    finally:
        cursor.close()
        conn.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

