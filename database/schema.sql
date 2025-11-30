-- 1. ENUMS
-- Note: Extensions (postgis, vector) are created by init-extensions.sql
-- Strictly define the status of Agent actions
CREATE TYPE agent_status AS ENUM ('PENDING', 'BOOKED', 'FAILED', 'CANCELLED');

-- ---------------------------------------------------------
-- 3. TABLE: VENUES (The Items)
-- ---------------------------------------------------------
CREATE TABLE venues (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    category VARCHAR(100),           -- e.g., 'Jazz Club', 'Cafe'
    
    -- GEOSPATIAL: We use GEOGRAPHY(Point, 4326) for GPS coordinates.
    -- 4326 is the standard WGS84 system used by GPS.
    location GEOGRAPHY(Point, 4326) NOT NULL,
    
    -- VECTOR: 1536 dimensions matches standard OpenAI embeddings.
    -- If you use a smaller model, change this number.
    features_vector vector(1536),
    
    -- METADATA: Stores the API endpoint the Agent needs to call
    inventory_api_endpoint TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ---------------------------------------------------------
-- 4. TABLE: USERS (The Profiles)
-- ---------------------------------------------------------
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    
    -- Real-time location (Updated frequently)
    current_location GEOGRAPHY(Point, 4326),
    
    -- The "Vibe" Vector (Updated by the Redis Worker)
    interest_vector vector(1536),
    
    -- Preferences (JSONB allows flexibility for "filter history")
    preferences JSONB DEFAULT '{}',
    
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ---------------------------------------------------------
-- 5. TABLE: INTERACTIONS (The Training Data)
-- ---------------------------------------------------------
-- This is your "Log" table. It grows very fast.
CREATE TABLE interactions (
    id BIGSERIAL PRIMARY KEY,
    user_id INT REFERENCES users(id) ON DELETE CASCADE,
    venue_id INT REFERENCES venues(id) ON DELETE CASCADE,
    
    -- Implicit Feedback Signals
    dwell_time_ms INT NOT NULL,      -- "Time Spent"
    filter_used VARCHAR(50),         -- "Filter Context"
    
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

-- ---------------------------------------------------------
-- 6. TABLE: AGENT_TASKS (The Actions)
-- ---------------------------------------------------------
-- Tracks what the AI Agent is doing for the user
CREATE TABLE agent_tasks (
    id SERIAL PRIMARY KEY,
    user_id INT REFERENCES users(id),
    venue_id INT REFERENCES venues(id),
    
    -- State Machine
    status agent_status DEFAULT 'PENDING',
    
    -- The output from the "Tool" (e.g., Reservation #123)
    result_payload JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ---------------------------------------------------------
-- 7. INDEXES (The Performance Boosters)
-- ---------------------------------------------------------

-- A. SPATIAL INDEX (GiST)
-- Critical for "Find venues within 2km" queries.
CREATE INDEX idx_venues_location ON venues USING GIST (location);
CREATE INDEX idx_users_location ON users USING GIST (current_location);

-- B. VECTOR INDEX (HNSW)
-- Critical for "Find similar vibes". 
-- 'vector_cosine_ops' optimizes for Cosine Similarity.
CREATE INDEX idx_venues_vector ON venues 
USING hnsw (features_vector vector_cosine_ops);

CREATE INDEX idx_users_vector ON users 
USING hnsw (interest_vector vector_cosine_ops);

-- C. STANDARD INDEXES
-- For joining tables quickly.
CREATE INDEX idx_interactions_user ON interactions(user_id);
CREATE INDEX idx_interactions_venue ON interactions(venue_id);