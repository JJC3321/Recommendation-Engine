"""
Two-Tower Model for Recommendation Engine
Handles both venue recommendations and social compatibility scoring
"""
import pandas as pd
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor
import os 
from dotenv import load_dotenv
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from typing import List, Tuple, Optional, Dict
import json

load_dotenv()

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "rec_engine")
DB_USER = os.getenv("DB_USER", "admin")
DB_PASSWORD = os.getenv("DB_PASSWORD", "password123")
DB_PORT = os.getenv("DB_PORT", "5433")


def get_db_connection():
    """Get database connection"""
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            port=DB_PORT
        )
        return conn
    except psycopg2.Error as e:
        print(f"Error connecting to the database: {e}")
        raise


class TwoTowerModel(nn.Module):
    """
    Two-Tower Architecture for Recommendations
    
    Tower 1 (User Tower): Encodes user preferences and context
    Tower 2 (Venue Tower): Encodes venue features
    
    Output: Compatibility score between user and venue
    """
    
    def __init__(self, n_users: int, n_venues: int, n_filters: int, embedding_dim: int = 1536):
        super().__init__()
        
        # TOWER 1: THE USER TOWER
        # "Who are they and what do they like?"
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.filter_embedding = nn.Embedding(n_filters, embedding_dim)
        
        # User features: age, gender, filter_interaction_frequency, etc.
        self.user_feature_dim = 10  # Additional user features
        self.user_layer = nn.Sequential(
            nn.Linear(embedding_dim * 2 + self.user_feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128)  # Final Output: Size 128 vector
        )

        # TOWER 2: THE VENUE TOWER 
        # "What is this place?"
        self.venue_embedding = nn.Embedding(n_venues, embedding_dim)
        
        self.venue_layer = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128)  # Final Output: Size 128 vector
        )
        
        # Final compatibility score layer
        self.compatibility_layer = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output between 0 and 1
        )

    def forward(self, user_id: torch.Tensor, venue_id: torch.Tensor, 
                filter_id: torch.Tensor, user_features: Optional[torch.Tensor] = None):
        """
        Forward pass
        
        Args:
            user_id: User IDs [batch_size]
            venue_id: Venue IDs [batch_size]
            filter_id: Filter IDs [batch_size]
            user_features: Additional user features [batch_size, feature_dim]
        """
        # User Tower
        u_emb = self.user_embedding(user_id)
        f_emb = self.filter_embedding(filter_id)
        
        # Combine user embeddings
        if user_features is not None:
            user_input = torch.cat([u_emb, f_emb, user_features], dim=1)
        else:
            # Use zeros if no features provided
            user_features_zeros = torch.zeros(u_emb.size(0), self.user_feature_dim, device=u_emb.device)
            user_input = torch.cat([u_emb, f_emb, user_features_zeros], dim=1)
        
        user_vector = self.user_layer(user_input)
        
        # Venue Tower
        v_emb = self.venue_embedding(venue_id)
        venue_vector = self.venue_layer(v_emb)
        
        # Compute compatibility using element-wise product (128-dim vector)
        # This preserves the 128-dimensional representation for the compatibility layer
        compatibility = user_vector * venue_vector
        
        # Final score
        score = self.compatibility_layer(compatibility)
        
        return score.squeeze()


class UserCompatibilityModel(nn.Module):
    """
    Model for calculating user-user compatibility scores
    Used for social matching
    """
    
    def __init__(self, embedding_dim: int = 1536):
        super().__init__()
        
        self.compatibility_layer = nn.Sequential(
            nn.Linear(embedding_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, user1_vector: torch.Tensor, user2_vector: torch.Tensor):
        """
        Calculate compatibility between two users
        
        Args:
            user1_vector: First user's interest vector [batch_size, embedding_dim]
            user2_vector: Second user's interest vector [batch_size, embedding_dim]
        """
        combined = torch.cat([user1_vector, user2_vector], dim=1)
        compatibility_score = self.compatibility_layer(combined)
        return compatibility_score.squeeze()


class RecommendationEngine:
    """
    Main engine for using the Two-Tower Model
    Handles data loading, training, and predictions
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.conn = get_db_connection()
        self.model = None
        self.compatibility_model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        
        # Mappings
        self.user_id_to_idx = {}
        self.venue_id_to_idx = {}
        self.filter_to_idx = {}
        self.n_users = 0
        self.n_venues = 0
        self.n_filters = 0
        
    def load_mappings(self):
        """Load user, venue, and filter mappings from database"""
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        
        # Load users
        cursor.execute("SELECT id FROM users ORDER BY id")
        users = cursor.fetchall()
        self.user_id_to_idx = {user['id']: idx for idx, user in enumerate(users)}
        self.n_users = len(users)
        
        # Load venues
        cursor.execute("SELECT id FROM venues ORDER BY id")
        venues = cursor.fetchall()
        self.venue_id_to_idx = {venue['id']: idx for idx, venue in enumerate(venues)}
        self.n_venues = len(venues)
        
        # Load filters (from interactions)
        cursor.execute("SELECT DISTINCT filter_used FROM interactions WHERE filter_used IS NOT NULL")
        filters = cursor.fetchall()
        filter_names = [f['filter_used'] for f in filters] + ['none']  # Add 'none' as default
        self.filter_to_idx = {f: idx for idx, f in enumerate(filter_names)}
        self.n_filters = len(filter_names)
        
        cursor.close()
        
        print(f"Loaded mappings: {self.n_users} users, {self.n_venues} venues, {self.n_filters} filters")
    
    def load_training_data(self, limit: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Load training data from interactions table
        
        Returns:
            user_ids, venue_ids, filter_ids, labels (dwell_time normalized)
        """
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        
        query = """
            SELECT user_id, venue_id, filter_used, dwell_time_ms
            FROM interactions
            WHERE user_id IN (SELECT id FROM users)
            AND venue_id IN (SELECT id FROM venues)
        """
        
        if limit:
            query += f" LIMIT {limit}"
        
        cursor.execute(query)
        interactions = cursor.fetchall()
        cursor.close()
        
        if not interactions:
            raise ValueError("No training data found")
        
        user_ids = []
        venue_ids = []
        filter_ids = []
        labels = []
        
        for interaction in interactions:
            user_id = interaction['user_id']
            venue_id = interaction['venue_id']
            filter_used = interaction['filter_used'] or 'none'
            dwell_time = interaction['dwell_time_ms']
            
            if user_id in self.user_id_to_idx and venue_id in self.venue_id_to_idx:
                user_ids.append(self.user_id_to_idx[user_id])
                venue_ids.append(self.venue_id_to_idx[venue_id])
                filter_ids.append(self.filter_to_idx.get(filter_used, 0))
                
                # Normalize dwell_time to 0-1 range (assuming max is 300000ms = 5 minutes)
                label = min(dwell_time / 300000.0, 1.0)
                labels.append(label)
        
        return (
            torch.tensor(user_ids, dtype=torch.long),
            torch.tensor(venue_ids, dtype=torch.long),
            torch.tensor(filter_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.float32)
        )
    
    def initialize_model(self):
        """Initialize the Two-Tower model"""
        if self.n_users == 0 or self.n_venues == 0:
            raise ValueError("Must load mappings before initializing model")
        
        self.model = TwoTowerModel(
            n_users=self.n_users,
            n_venues=self.n_venues,
            n_filters=self.n_filters,
            embedding_dim=1536
        ).to(self.device)
        
        # Initialize compatibility model
        self.compatibility_model = UserCompatibilityModel(embedding_dim=1536).to(self.device)
        
        print(f"Initialized models on device: {self.device}")
    
    def load_compatibility_training_data(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Load training data for user-user compatibility model
        Creates pairs of users and compatibility scores based on shared venues
        
        Returns:
            user1_vectors, user2_vectors, compatibility_labels
        """
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        
        # Get all users with interest vectors
        # Try different query approaches for vector type
        try:
            cursor.execute(
                """
                SELECT id, interest_vector
                FROM users
                WHERE interest_vector IS NOT NULL
                ORDER BY id
                """
            )
            users = cursor.fetchall()
        except Exception as e:
            print(f"Warning: Error querying with IS NOT NULL: {e}")
            # Try alternative query
            cursor.execute("SELECT id, interest_vector FROM users ORDER BY id")
            all_users = cursor.fetchall()
            users = [u for u in all_users if u['interest_vector'] is not None]
        
        # Debug: Check total users and users with vectors
        cursor.execute("SELECT COUNT(*) as total FROM users")
        total_users = cursor.fetchone()['total']
        print(f"Debug: Total users in database: {total_users}")
        print(f"Debug: Users with interest vectors found: {len(users)}")
        
        if len(users) < 2:
            # Get more details for debugging
            cursor.execute("SELECT id, username FROM users ORDER BY id")
            all_users = cursor.fetchall()
            print(f"Debug: All users: {[{'id': u['id'], 'username': u['username']} for u in all_users]}")
            
            # Try to check if vectors exist but query is failing
            for user in all_users[:3]:  # Check first 3 users
                try:
                    cursor.execute("SELECT interest_vector FROM users WHERE id = %s", (user['id'],))
                    vec_result = cursor.fetchone()
                    has_vec = vec_result and vec_result['interest_vector'] is not None
                    print(f"Debug: User {user['id']} ({user['username']}) has vector: {has_vec}")
                except Exception as e:
                    print(f"Debug: Error checking user {user['id']}: {e}")
            
            cursor.close()
            raise ValueError(f"Need at least 2 users with interest vectors for compatibility training. Found {len(users)} users with vectors out of {total_users} total users.")
        
        cursor.close()
        
        # Get shared venue interactions for compatibility scoring
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            """
            SELECT 
                i1.user_id as user1_id,
                i2.user_id as user2_id,
                COUNT(DISTINCT CASE WHEN i1.venue_id = i2.venue_id THEN i1.venue_id END) as shared_venues,
                COUNT(DISTINCT i1.venue_id) as user1_total_venues,
                COUNT(DISTINCT i2.venue_id) as user2_total_venues
            FROM interactions i1
            INNER JOIN interactions i2 ON i1.venue_id = i2.venue_id
            WHERE i1.user_id < i2.user_id
            GROUP BY i1.user_id, i2.user_id
            """
        )
        shared_data = cursor.fetchall()
        cursor.close()
        
        # Create compatibility scores based on shared venues
        compatibility_scores = {}
        for row in shared_data:
            user1_id = row['user1_id']
            user2_id = row['user2_id']
            shared_venues = row['shared_venues'] or 0
            total_venues = max(row['user1_total_venues'] or 1, row['user2_total_venues'] or 1)
            
            # Compatibility score: base 0.3 + up to 0.7 based on shared venues ratio
            score = 0.3 + min(0.7, (shared_venues / max(total_venues, 1)) * 0.7)
            compatibility_scores[(user1_id, user2_id)] = score
        
        # Build training data
        user1_vectors = []
        user2_vectors = []
        labels = []
        
        user_dict = {user['id']: user for user in users}
        
        # Create positive pairs (users with shared venues)
        for (user1_id, user2_id), score in compatibility_scores.items():
            if user1_id in user_dict and user2_id in user_dict:
                user1_vec = self._parse_vector(user_dict[user1_id]['interest_vector'])
                user2_vec = self._parse_vector(user_dict[user2_id]['interest_vector'])
                user1_vectors.append(user1_vec)
                user2_vectors.append(user2_vec)
                labels.append(score)
        
        # If no shared venues found, use cosine similarity as compatibility score
        if len(compatibility_scores) == 0:
            print("No shared venues found. Using cosine similarity for compatibility scores.")
            import random
            
            user_ids_list = [u['id'] for u in users]
            # Create pairs for all users
            for i in range(len(user_ids_list)):
                for j in range(i + 1, len(user_ids_list)):
                    user1_id = user_ids_list[i]
                    user2_id = user_ids_list[j]
                    user1_vec = torch.tensor(self._parse_vector(user_dict[user1_id]['interest_vector']), dtype=torch.float32)
                    user2_vec = torch.tensor(self._parse_vector(user_dict[user2_id]['interest_vector']), dtype=torch.float32)
                    
                    # Calculate cosine similarity using torch
                    cos_sim = F.cosine_similarity(user1_vec.unsqueeze(0), user2_vec.unsqueeze(0))
                    # Normalize to 0-1 range (cosine similarity is -1 to 1, but with normalized vectors it's 0-1)
                    score = max(0.0, min(1.0, (cos_sim.item() + 1) / 2))  # Normalize to 0-1
                    
                    user1_vectors.append(self._parse_vector(user_dict[user1_id]['interest_vector']))
                    user2_vectors.append(self._parse_vector(user_dict[user2_id]['interest_vector']))
                    labels.append(float(score))
        else:
            # Create negative pairs (random users with no shared venues) for better training
            # Use lower scores for users with no shared venues
            import random
            user_ids_list = [u['id'] for u in users]
            negative_pairs = 0
            max_negative = min(len(compatibility_scores), 100)  # Limit negative samples
            
            while negative_pairs < max_negative:
                user1_id, user2_id = random.sample(user_ids_list, 2)
                if user1_id > user2_id:
                    user1_id, user2_id = user2_id, user1_id
                
                if (user1_id, user2_id) not in compatibility_scores:
                    user1_vec = self._parse_vector(user_dict[user1_id]['interest_vector'])
                    user2_vec = self._parse_vector(user_dict[user2_id]['interest_vector'])
                    user1_vectors.append(user1_vec)
                    user2_vectors.append(user2_vec)
                    # Lower score for users with no shared venues
                    labels.append(0.2 + random.uniform(0, 0.2))  # Random between 0.2-0.4
                    negative_pairs += 1
        
        if len(user1_vectors) == 0:
            raise ValueError("No compatibility training data generated")
        
        return (
            torch.tensor(user1_vectors, dtype=torch.float32),
            torch.tensor(user2_vectors, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.float32)
        )
    
    def train_compatibility_model(self, epochs: int = 20, batch_size: int = 16, learning_rate: float = 0.001):
        """
        Train the user-user compatibility model
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
        """
        if self.compatibility_model is None:
            raise ValueError("Compatibility model not initialized. Call initialize_model() first.")
        
        # Load training data
        print("Loading compatibility training data...")
        try:
            user1_vectors, user2_vectors, labels = self.load_compatibility_training_data()
        except ValueError as e:
            print(f"Warning: {e}. Using cosine similarity as compatibility score.")
            return
        
        # Create dataset
        dataset = torch.utils.data.TensorDataset(user1_vectors, user2_vectors, labels)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Setup optimizer and loss
        optimizer = optim.Adam(self.compatibility_model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        print(f"Training compatibility model on {len(dataset)} user pairs for {epochs} epochs...")
        
        self.compatibility_model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (u1_vecs, u2_vecs, batch_labels) in enumerate(dataloader):
                u1_vecs = u1_vecs.to(self.device)
                u2_vecs = u2_vecs.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.compatibility_model(u1_vecs, u2_vecs)
                loss = criterion(predictions, batch_labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
        
        print("Compatibility model training completed!")
    
    def train(self, epochs: int = 10, batch_size: int = 32, learning_rate: float = 0.001):
        """
        Train the Two-Tower model
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call initialize_model() first.")
        
        # Load training data
        print("Loading training data...")
        user_ids, venue_ids, filter_ids, labels = self.load_training_data()
        
        # Create dataset
        dataset = torch.utils.data.TensorDataset(user_ids, venue_ids, filter_ids, labels)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Setup optimizer and loss
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        print(f"Training on {len(dataset)} samples for {epochs} epochs...")
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (u_ids, v_ids, f_ids, batch_labels) in enumerate(dataloader):
                u_ids = u_ids.to(self.device)
                v_ids = v_ids.to(self.device)
                f_ids = f_ids.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.model(u_ids, v_ids, f_ids)
                loss = criterion(predictions, batch_labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
        
        print("Training completed!")
    
    def predict_venue_score(self, user_id: int, venue_id: int, filter_id: str = 'none') -> float:
        """
        Predict compatibility score between user and venue
        
        Args:
            user_id: User ID from database
            venue_id: Venue ID from database
            filter_id: Filter name used
            
        Returns:
            Compatibility score (0-1)
        """
        if self.model is None:
            raise ValueError("Model not initialized. Call initialize_model() first.")
        
        if user_id not in self.user_id_to_idx or venue_id not in self.venue_id_to_idx:
            return 0.5  # Default score if user/venue not in training data
        
        self.model.eval()
        with torch.no_grad():
            u_idx = torch.tensor([self.user_id_to_idx[user_id]], dtype=torch.long).to(self.device)
            v_idx = torch.tensor([self.venue_id_to_idx[venue_id]], dtype=torch.long).to(self.device)
            f_idx = torch.tensor([self.filter_to_idx.get(filter_id, 0)], dtype=torch.long).to(self.device)
            
            score = self.model(u_idx, v_idx, f_idx)
            return score.item()
    
    def predict_user_compatibility(self, user1_id: int, user2_id: int) -> float:
        """
        Predict compatibility score between two users
        
        Args:
            user1_id: First user ID
            user2_id: Second user ID
            
        Returns:
            Compatibility score (0-1)
        """
        if self.compatibility_model is None:
            raise ValueError("Compatibility model not initialized.")
        
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        
        # Get user interest vectors
        cursor.execute(
            "SELECT id, interest_vector FROM users WHERE id IN (%s, %s)",
            (user1_id, user2_id)
        )
        users = cursor.fetchall()
        cursor.close()
        
        if len(users) != 2:
            return 0.5  # Default if users not found
        
        # Match vectors to user IDs
        vec1 = None
        vec2 = None
        for user in users:
            if user['id'] == user1_id:
                if user['interest_vector'] is None:
                    return 0.5
                vec1 = self._parse_vector(user['interest_vector'])
            elif user['id'] == user2_id:
                if user['interest_vector'] is None:
                    return 0.5
                vec2 = self._parse_vector(user['interest_vector'])
        
        if vec1 is None or vec2 is None:
            return 0.5
        
        self.compatibility_model.eval()
        with torch.no_grad():
            vec1_tensor = torch.tensor([vec1], dtype=torch.float32).to(self.device)
            vec2_tensor = torch.tensor([vec2], dtype=torch.float32).to(self.device)
            
            score = self.compatibility_model(vec1_tensor, vec2_tensor)
            return score.item()
    
    def get_compatible_users(self, user_id: int, venue_id: int, limit: int = 10) -> List[Dict]:
        """
        Get users compatible with the given user for a specific venue
        
        Args:
            user_id: User ID
            venue_id: Venue ID
            limit: Maximum number of compatible users to return
            
        Returns:
            List of dictionaries with user_id and compatibility_score
        """
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        
        # Get all users except the current user (with or without interest vectors)
        cursor.execute(
            """
            SELECT id, interest_vector, current_location
            FROM users
            WHERE id != %s
            """,
            (user_id,)
        )
        other_users = cursor.fetchall()
        cursor.close()
        
        if not other_users:
            return []
        
        # Check if we have interest vectors for ML-based compatibility
        has_interest_vectors = False
        current_user_vec = None
        current_vec_tensor = None
        
        cursor = self.conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            "SELECT interest_vector FROM users WHERE id = %s",
            (user_id,)
        )
        current_user = cursor.fetchone()
        cursor.close()
        
        if current_user and current_user['interest_vector'] is not None:
            try:
                current_user_vec = self._parse_vector(current_user['interest_vector'])
                current_vec_tensor = torch.tensor([current_user_vec], dtype=torch.float32).to(self.device)
                # Check if other users also have vectors
                users_with_vectors = [u for u in other_users if u['interest_vector'] is not None]
                has_interest_vectors = len(users_with_vectors) > 0 and self.compatibility_model is not None
            except Exception as e:
                print(f"Warning: Could not parse interest vector for user {user_id}: {e}")
                has_interest_vectors = False
        
        # Calculate compatibility scores
        compatible_users = []
        
        if has_interest_vectors:
            # Use ML model for compatibility
            self.compatibility_model.eval()
            with torch.no_grad():
                for other_user in other_users:
                    if other_user['interest_vector'] is None:
                        continue
                    try:
                        other_vec = self._parse_vector(other_user['interest_vector'])
                        other_vec_tensor = torch.tensor([other_vec], dtype=torch.float32).to(self.device)
                        
                        # User-user compatibility
                        user_compat = self.compatibility_model(current_vec_tensor, other_vec_tensor).item()
                        
                        # User-venue compatibility for other user
                        try:
                            venue_score = self.predict_venue_score(other_user['id'], venue_id)
                        except:
                            venue_score = 0.5
                        
                        # Combined score: normalize both scores and weight proportionally
                        # Use the scores directly as they're already in 0-1 range
                        # Weight based on which signal is stronger
                        user_weight = user_compat / (user_compat + venue_score + 0.001)  # Add small epsilon to avoid division by zero
                        venue_weight = 1.0 - user_weight
                        combined_score = user_weight * user_compat + venue_weight * venue_score
                        
                        compatible_users.append({
                            'user_id': other_user['id'],
                            'compatibility_score': combined_score,
                            'user_user_score': user_compat,
                            'venue_score': venue_score
                        })
                    except Exception as e:
                        print(f"Warning: Error processing user {other_user['id']}: {e}")
                        continue
        else:
            # Fallback: Use shared venues and interactions for compatibility
            print("Using shared venues/interactions for compatibility (no interest vectors available)")
            cursor = self.conn.cursor(cursor_factory=RealDictCursor)
            
            # First, calculate statistics from all user pairs to normalize scores
            cursor.execute(
                """
                SELECT 
                    AVG(shared_count) as avg_shared,
                    MAX(shared_count) as max_shared,
                    AVG(total_count) as avg_total,
                    MAX(total_count) as max_total
                FROM (
                    SELECT 
                        COUNT(DISTINCT CASE WHEN i1.venue_id = i2.venue_id THEN i1.venue_id END) as shared_count,
                        GREATEST(COUNT(DISTINCT i1.venue_id), COUNT(DISTINCT i2.venue_id)) as total_count
                    FROM interactions i1
                    INNER JOIN interactions i2 ON i1.user_id != i2.user_id
                    WHERE i1.venue_id = i2.venue_id
                    GROUP BY i1.user_id, i2.user_id
                ) stats
                """
            )
            stats = cursor.fetchone()
            avg_shared = stats['avg_shared'] or 0 if stats else 0
            max_shared = stats['max_shared'] or 1 if stats else 1
            avg_total = stats['avg_total'] or 1 if stats else 1
            max_total = stats['max_total'] or 1 if stats else 1
            
            # Get venue category for the current venue
            cursor.execute("SELECT category FROM venues WHERE id = %s", (venue_id,))
            venue_category_result = cursor.fetchone()
            venue_category = venue_category_result['category'] if venue_category_result else None
            
            for other_user in other_users:
                # Calculate compatibility based on shared venues
                cursor.execute(
                    """
                    SELECT 
                        COUNT(DISTINCT CASE WHEN i1.venue_id = i2.venue_id THEN i1.venue_id END) as shared_venues,
                        COUNT(DISTINCT CASE WHEN v1.category = v2.category AND v1.category IS NOT NULL THEN v1.category END) as shared_categories,
                        COUNT(DISTINCT i1.venue_id) as user1_venues,
                        COUNT(DISTINCT i2.venue_id) as user2_venues
                    FROM interactions i1
                    LEFT JOIN interactions i2 ON i1.venue_id = i2.venue_id AND i2.user_id = %s
                    LEFT JOIN venues v1 ON i1.venue_id = v1.id
                    LEFT JOIN venues v2 ON i2.venue_id = v2.id
                    WHERE i1.user_id = %s
                    """,
                    (other_user['id'], user_id)
                )
                compat_data = cursor.fetchone()
                
                shared_venues = compat_data['shared_venues'] or 0 if compat_data else 0
                shared_categories = compat_data['shared_categories'] or 0 if compat_data else 0
                user1_venues = compat_data['user1_venues'] or 0 if compat_data else 0
                user2_venues = compat_data['user2_venues'] or 0 if compat_data else 0
                total_venues = max(user1_venues, user2_venues, 1)
                
                # Calculate normalized scores based on data distribution
                # Shared venues score: normalized by max shared venues in dataset
                if max_shared > 0:
                    shared_ratio = shared_venues / max_shared
                    shared_score = min(1.0, shared_ratio)
                else:
                    # Fallback: normalize by total venues if no shared data exists
                    shared_score = (shared_venues / max(total_venues, 1)) if shared_venues > 0 else 0
                
                # Category overlap score: normalized by total venues
                if total_venues > 0:
                    category_ratio = shared_categories / total_venues
                    category_score = min(1.0, category_ratio)
                else:
                    category_score = 0
                
                # Venue match score: based on visits to same venue/category
                venue_match_score = 0.0
                if venue_category:
                    cursor.execute(
                        """
                        SELECT COUNT(*) as count
                        FROM interactions i
                        JOIN venues v ON i.venue_id = v.id
                        WHERE i.user_id = %s 
                        AND (i.venue_id = %s OR v.category = %s)
                        """,
                        (other_user['id'], venue_id, venue_category)
                    )
                    venue_match = cursor.fetchone()
                    if venue_match and venue_match['count'] > 0:
                        # Calculate venue match score based on visit frequency
                        cursor.execute(
                            """
                            SELECT COUNT(*) as total_visits
                            FROM interactions i
                            JOIN venues v ON i.venue_id = v.id
                            WHERE i.user_id = %s AND v.category = %s
                            """,
                            (other_user['id'], venue_category)
                        )
                        total_visits_result = cursor.fetchone()
                        if total_visits_result and total_visits_result['total_visits'] > 0:
                            visit_count = venue_match['count']
                            total_category_visits = total_visits_result['total_visits']
                            # Normalize by visit frequency relative to their total category visits
                            venue_match_score = min(1.0, visit_count / max(total_category_visits, 1))
                
                # Calculate overall overlap ratio
                if total_venues > 0:
                    overlap_ratio = (shared_venues + shared_categories) / total_venues
                else:
                    overlap_ratio = 0.0
                
                # Weight components dynamically based on their strength
                # Components are already normalized to 0-1, so we weight by their relative importance
                total_signal = shared_score + category_score + venue_match_score + overlap_ratio
                if total_signal > 0:
                    # Normalize weights so they sum to 1.0, weighted by signal strength
                    shared_weight = shared_score / total_signal
                    category_weight = category_score / total_signal
                    venue_weight = venue_match_score / total_signal
                    overlap_weight = overlap_ratio / total_signal
                    
                    # Combined score: weighted average of all components
                    combined_score = (
                        shared_weight * shared_score +
                        category_weight * category_score +
                        venue_weight * venue_match_score +
                        overlap_weight * overlap_ratio
                    )
                else:
                    # If no signals, calculate minimal score based on interaction frequency
                    # Normalize by average interaction count across all users
                    if avg_total > 0:
                        user_interaction_ratio = (user1_venues + user2_venues) / (2 * avg_total)
                        combined_score = min(0.2, user_interaction_ratio)  # Cap at 0.2 for users with no overlap
                    else:
                        combined_score = 0.0
                
                combined_score = min(1.0, max(0.0, combined_score))
                
                # Calculate venue score for this specific venue
                if user2_venues > 0:
                    # Check if other user has visited venues in same category
                    if venue_category:
                        cursor.execute(
                            """
                            SELECT COUNT(DISTINCT i.venue_id) as category_visits
                            FROM interactions i
                            JOIN venues v ON i.venue_id = v.id
                            WHERE i.user_id = %s AND v.category = %s
                            """,
                            (other_user['id'], venue_category)
                        )
                        category_visits_result = cursor.fetchone()
                        if category_visits_result and category_visits_result['category_visits'] > 0:
                            category_visits = category_visits_result['category_visits']
                            # Normalize by their total venue visits
                            venue_score = min(1.0, category_visits / max(user2_venues, 1))
                        else:
                            # Low score if no category match, normalized by their interaction history
                            venue_score = max(0.0, 1.0 - (user2_venues / max(avg_total, 1))) if avg_total > 0 else 0.0
                    else:
                        # Neutral score if no category info, based on their overall activity
                        venue_score = min(0.5, user2_venues / max(avg_total, 1)) if avg_total > 0 else 0.0
                else:
                    # Very low if no interactions, normalized by average
                    venue_score = 0.0
                
                compatible_users.append({
                    'user_id': other_user['id'],
                    'compatibility_score': combined_score,
                    'user_user_score': combined_score,
                    'venue_score': venue_score
                })
            
            cursor.close()
        
        # Sort by compatibility score and return top N
        compatible_users.sort(key=lambda x: x['compatibility_score'], reverse=True)
        return compatible_users[:limit]
    
    def _parse_vector(self, vector) -> List[float]:
        """Parse vector from database format"""
        if isinstance(vector, str):
            return [float(x) for x in vector.strip('[]').split(',')]
        elif hasattr(vector, '__iter__'):
            return list(vector)
        else:
            raise ValueError(f"Unknown vector format: {type(vector)}")
    
    def save_model(self, path: str):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'compatibility_model_state_dict': self.compatibility_model.state_dict() if self.compatibility_model else None,
            'user_id_to_idx': self.user_id_to_idx,
            'venue_id_to_idx': self.venue_id_to_idx,
            'filter_to_idx': self.filter_to_idx,
            'n_users': self.n_users,
            'n_venues': self.n_venues,
            'n_filters': self.n_filters
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model from file"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.user_id_to_idx = checkpoint['user_id_to_idx']
        self.venue_id_to_idx = checkpoint['venue_id_to_idx']
        self.filter_to_idx = checkpoint['filter_to_idx']
        self.n_users = checkpoint['n_users']
        self.n_venues = checkpoint['n_venues']
        self.n_filters = checkpoint['n_filters']
        
        self.initialize_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if checkpoint['compatibility_model_state_dict']:
            self.compatibility_model.load_state_dict(checkpoint['compatibility_model_state_dict'])
        
        print(f"Model loaded from {path}")
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()


# Example usage
if __name__ == "__main__":
    engine = RecommendationEngine()
    
    try:
        # Load mappings
        engine.load_mappings()
        
        # Initialize model
        engine.initialize_model()
        
        # Train model (optional - only if you have training data)
        # engine.train(epochs=5, batch_size=32)
        
        # Example predictions
        # score = engine.predict_venue_score(user_id=1, venue_id=1)
        # print(f"User-Venue compatibility: {score:.4f}")
        
        # compatible_users = engine.get_compatible_users(user_id=1, venue_id=1, limit=5)
        # print(f"Compatible users: {compatible_users}")
        
    finally:
        engine.close()
