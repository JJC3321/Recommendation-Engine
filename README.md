# Location-Based Social Recommendation Engine

A vertical slice demo of a Location-Based Social Recommendation Engine with an AI Agent, featuring hybrid search using PostGIS (spatial) and pgvector (semantic similarity).


![diagram](diagram.png)

## Why PostgreSQL

I chose PostgreSQL for its scalability and powerful extensions:
- **PostGIS**: Handles geographic coordinates for spatial queries (finding nearby venues)
- **pgvector**: Stores and searches high-dimensional embeddings (1536-D vectors) for semantic similarity matching


## Why Two Tower Model

I chose the Two-Tower architecture for several key advantages:

- **Scalability**: User and venue embeddings are computed independently, allowing efficient batch processing and serving at scale
- **Cold Start Handling**: New venues can be added without retraining the entire model—only the venue tower needs to process new items
- **Modular Design**: Separates user preferences (Tower 1) from venue characteristics (Tower 2), making the model interpretable and easier to debug
- **Context Awareness**: Incorporates user context like filters and additional features (age, gender, interaction frequency) into the user tower
- **Hybrid Scoring**: The model outputs compatibility scores that can be combined with distance-based scores for location-aware recommendations


## resources 

https://www.shaped.ai/blog/the-two-tower-model-for-recommendation-systems-a-deep-dive
cursor agent to generated the user data and the model. 


## Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.10+ (for local development)

### Local Development

1. **Set up environment**:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Start services** (PostgreSQL & Redis):
   ```bash
   cd database
   docker-compose up -d
   ```

3. **Run API**:
   ```bash
   uvicorn api.main:app --reload
   ```

4. **Run Worker** (in separate terminal):
   ```bash
   python -m worker.main
   ```

5. **Run Frontend** (in separate terminal):
   ```bash
   streamlit run streamlit_app.py
   ```

## Configuration

Copy `.env.example` to `.env` and adjust settings:

```env
DB_HOST=localhost
DB_NAME=rec_engine
DB_USER=admin
DB_PASSWORD=password123
REDIS_HOST=localhost
REDIS_PORT=6379
```

