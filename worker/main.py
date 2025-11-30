"""
Background Worker: Processes Redis Streams and updates user interest vectors
"""
import os
import time
import psycopg2
from psycopg2.extras import RealDictCursor
import redis
import numpy as np
from dotenv import load_dotenv
import sys

load_dotenv()

# Add model directory to path
sys.path.append('/app/model')

class InterestVectorUpdater:
    """Updates user interest vectors based on interaction logs"""
    
    def __init__(self):
        self.db_conn = None
        self.redis_client = None
        self.stream_name = "interaction_stream"
        self.consumer_group = "interest_updater_group"
        self.consumer_name = "worker_1"
        
    def connect_db(self):
        """Establish database connection"""
        self.db_conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            database=os.getenv("DB_NAME", "rec_engine"),
            user=os.getenv("DB_USER", "admin"),
            password=os.getenv("DB_PASSWORD", "password123"),
            port=os.getenv("DB_PORT", "5433")
        )
        print("Connected to PostgreSQL")
        
    def connect_redis(self):
        """Establish Redis connection"""
        self.redis_client = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            decode_responses=False  # Keep binary for streams
        )
        
        # Create consumer group if it doesn't exist
        try:
            self.redis_client.xgroup_create(
                name=self.stream_name,
                groupname=self.consumer_group,
                id="0",
                mkstream=True
            )
            print(f"Created consumer group: {self.consumer_group}")
        except redis.exceptions.ResponseError as e:
            if "BUSYGROUP" in str(e):
                print(f"Consumer group already exists: {self.consumer_group}")
            else:
                raise
        
        print("Connected to Redis")
        
    def get_user_interactions(self, user_id: int, limit: int = 100):
        """Get recent interactions for a user"""
        cursor = self.db_conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            """
            SELECT venue_id, dwell_time_ms, filter_used
            FROM interactions
            WHERE user_id = %s
            ORDER BY timestamp DESC
            LIMIT %s
            """,
            (user_id, limit)
        )
        interactions = cursor.fetchall()
        cursor.close()
        return interactions
        
    def get_venue_vectors(self, venue_ids: list):
        """Get feature vectors for venues"""
        if not venue_ids:
            return {}
            
        cursor = self.db_conn.cursor(cursor_factory=RealDictCursor)
        placeholders = ','.join(['%s'] * len(venue_ids))
        cursor.execute(
            f"""
            SELECT id, features_vector
            FROM venues
            WHERE id IN ({placeholders})
            """,
            venue_ids
        )
        results = cursor.fetchall()
        cursor.close()
        
        return {r['id']: r['features_vector'] for r in results if r['features_vector'] is not None}
        
    def compute_interest_vector(self, user_id: int):
        """
        Compute updated interest vector based on weighted interactions.
        Uses dwell_time_ms as weight (longer = more interest).
        """
        interactions = self.get_user_interactions(user_id)
        
        if not interactions:
            return None
            
        venue_ids = [int(i['venue_id']) for i in interactions]
        venue_vectors = self.get_venue_vectors(venue_ids)
        
        if not venue_vectors:
            return None
            
        # Weighted average: dwell_time_ms determines weight
        total_weight = 0
        weighted_sum = None
        
        for interaction in interactions:
            venue_id = int(interaction['venue_id'])
            dwell_time = float(interaction['dwell_time_ms'])
            
            if venue_id not in venue_vectors:
                continue
                
            vector = venue_vectors[venue_id]
            
            # Convert vector to numpy array
            if isinstance(vector, str):
                # Parse from string format
                vector = np.array([float(x) for x in vector.strip('[]').split(',')])
            elif hasattr(vector, '__iter__'):
                vector = np.array(vector)
            else:
                continue
                
            weight = dwell_time / 1000.0  # Convert ms to seconds, normalize
            
            if weighted_sum is None:
                weighted_sum = vector * weight
            else:
                weighted_sum += vector * weight
                
            total_weight += weight
            
        if total_weight == 0 or weighted_sum is None:
            return None
            
        # Normalize
        interest_vector = weighted_sum / total_weight
        
        # Normalize to unit vector (for cosine similarity)
        norm = np.linalg.norm(interest_vector)
        if norm > 0:
            interest_vector = interest_vector / norm
            
        return interest_vector.tolist()
        
    def update_user_interest_vector(self, user_id: int):
        """Update user's interest vector in database"""
        interest_vector = self.compute_interest_vector(user_id)
        
        if interest_vector is None:
            print(f"No interactions found for user {user_id}, skipping update")
            return False
            
        cursor = self.db_conn.cursor()
        
        # Convert list to PostgreSQL vector format
        vector_str = '[' + ','.join(map(str, interest_vector)) + ']'
        
        cursor.execute(
            """
            UPDATE users
            SET interest_vector = %s::vector
            WHERE id = %s
            """,
            (vector_str, user_id)
        )
        
        self.db_conn.commit()
        cursor.close()
        
        print(f"  Updated interest vector for user {user_id}")
        return True
        
    def process_stream(self):
        """Process messages from Redis Stream"""
        try:
            # Read from stream with blocking
            messages = self.redis_client.xreadgroup(
                groupname=self.consumer_group,
                consumername=self.consumer_name,
                streams={self.stream_name: ">"},
                count=10,
                block=1000  # Block for 1 second
            )
            
            if not messages:
                return
                
            for stream, message_list in messages:
                for message_id, fields in message_list:
                    try:
                        # Parse message
                        user_id = int(fields[b'user_id'].decode())
                        venue_id = int(fields[b'venue_id'].decode())
                        dwell_time_ms = int(fields[b'dwell_time_ms'].decode())
                        filter_used = fields.get(b'filter_used', b'').decode()
                        
                        print(f"\n Processing interaction: user={user_id}, venue={venue_id}, dwell={dwell_time_ms}ms")
                        
                        # Insert into database
                        cursor = self.db_conn.cursor()
                        cursor.execute(
                            """
                            INSERT INTO interactions (user_id, venue_id, dwell_time_ms, filter_used)
                            VALUES (%s, %s, %s, %s)
                            """,
                            (user_id, venue_id, dwell_time_ms, filter_used)
                        )
                        self.db_conn.commit()
                        cursor.close()
                        
                        print(f" Logged interaction to database")
                        
                        # Update user interest vector
                        self.update_user_interest_vector(user_id)
                        
                        # Acknowledge message
                        self.redis_client.xack(
                            self.stream_name,
                            self.consumer_group,
                            message_id
                        )
                        
                        print(f"  Acknowledged message {message_id.decode()}")
                        
                    except Exception as e:
                        print(f"  Error processing message {message_id}: {e}")
                        # In production, you might want to handle errors differently
                        continue
                        
        except redis.exceptions.ConnectionError:
            print("Redis connection lost, retrying...")
            time.sleep(5)
            self.connect_redis()
        except Exception as e:
            print(f"Error in process_stream: {e}")
            time.sleep(1)
            
    def run(self):
        """Main worker loop"""
        print("Starting Interest Vector Updater Worker...")
        
        self.connect_db()
        self.connect_redis()
        
        print("\nWorker ready. Listening for interactions...\n")
        
        while True:
            try:
                self.process_stream()
            except KeyboardInterrupt:
                print("\n\nShutting down worker...")
                break
            except Exception as e:
                print(f"\nUnexpected error: {e}")
                time.sleep(5)
                
        if self.db_conn:
            self.db_conn.close()
        print("Worker stopped")

if __name__ == "__main__":
    updater = InterestVectorUpdater()
    updater.run()

