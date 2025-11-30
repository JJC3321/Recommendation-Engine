"""
Streamlit Frontend Dashboard for Location-Based Social Recommendation Engine
"""
import streamlit as st
import requests
import json
from typing import List, Dict
import os

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Recommendation Engine Demo",
    layout="wide"
)

st.title("Location-Based Social Recommendation Engine")
st.markdown("**Vertical Slice Demo** - AI-Powered Venue Recommendations")

# Sidebar for user actions
st.sidebar.header("User Actions")

# Initialize session state
# Default user: diana (user_id = 4)
if 'user_id' not in st.session_state:
    st.session_state.user_id = 4  # diana
if 'latitude' not in st.session_state:
    st.session_state.latitude = 40.7135  # diana's location
if 'longitude' not in st.session_state:
    st.session_state.longitude = -74.0055  # diana's location
if 'recommendations' not in st.session_state:
    st.session_state.recommendations = []
if 'booking_status' not in st.session_state:
    st.session_state.booking_status = {}

# User selection
user_id = st.sidebar.number_input("User ID", min_value=1, value=st.session_state.user_id)
st.session_state.user_id = user_id

# Location input
st.sidebar.subheader("Current Location")
latitude = st.sidebar.number_input("Latitude", value=st.session_state.latitude, format="%.6f")
longitude = st.sidebar.number_input("Longitude", value=st.session_state.longitude, format="%.6f")
st.session_state.latitude = latitude
st.session_state.longitude = longitude

# Search parameters
st.sidebar.subheader("Search Parameters")
radius_km = st.sidebar.slider("Radius (km)", min_value=0.5, max_value=20.0, value=5.0, step=0.5)
limit = st.sidebar.slider("Number of Recommendations", min_value=5, max_value=50, value=10)

# Main content
st.header("Get Recommendations")

# Button to fetch new recommendations
if st.button("Get Recommendations", type="primary"):
    with st.spinner("Fetching recommendations..."):
        try:
            response = requests.post(
                    f"{API_URL}/recommendations",
                    json={
                        "user_id": user_id,
                        "latitude": latitude,
                        "longitude": longitude,
                        "radius_km": radius_km,
                        "limit": limit
                    },
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                recommendations = data.get("recommendations", [])
                # Store recommendations in session state
                st.session_state.recommendations = recommendations
                # Clear previous booking statuses
                st.session_state.booking_status = {}
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
                st.session_state.recommendations = []
                
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to API: {e}")
            st.info(f"Make sure the API is running at {API_URL}")
            st.session_state.recommendations = []

# Display recommendations from session state
recommendations = st.session_state.recommendations

if recommendations:
    st.success(f"Found {len(recommendations)} recommendations!")
    
    # Display recommendations
    for idx, rec in enumerate(recommendations, 1):
        with st.container():
            col1, col2, col3 = st.columns([3, 1, 1])
            
            with col1:
                st.subheader(f"{idx}. {rec['name']}")
                st.caption(f"Category: {rec['category']}")
                
                # Display compatible user
                compatible_users = rec.get('compatible_users', [])
                if compatible_users:
                    compat_user = compatible_users[0]
                    username = compat_user.get('username', f"User {compat_user.get('user_id', 'N/A')}")
                    st.info(f"Go with: **{username}**")
                else:
                    st.caption("No compatible users found")
                
                # Show booking status if exists
                venue_id = rec['venue_id']
                if venue_id in st.session_state.booking_status:
                    status_info = st.session_state.booking_status[venue_id]
                    if status_info.get('success'):
                        st.success(f"✓ {status_info.get('message', 'Booking requested!')}")
                    else:
                        st.error(f"✗ {status_info.get('message', 'Booking failed!')}")
            
            with col2:
                st.metric("Distance", f"{rec['distance_km']} km")
            
            with col3:
                similarity = rec['similarity_score']
                st.metric("Match Score", f"{similarity:.2%}")
                
                # Book button
                button_key = f"book_{rec['venue_id']}"
                if st.button(f"Book", key=button_key):
                    with st.spinner("Creating booking request..."):
                        try:
                            book_response = requests.post(
                                f"{API_URL}/bookings/create",
                                json={
                                    "user_id": user_id,
                                    "venue_id": rec['venue_id']
                                },
                                timeout=10
                            )
                            if book_response.status_code == 200:
                                book_data = book_response.json()
                                st.session_state.booking_status[venue_id] = {
                                    'success': True,
                                    'message': book_data.get('message', 'Booking requested!'),
                                    'task_id': book_data.get('task_id')
                                }
                            else:
                                st.session_state.booking_status[venue_id] = {
                                    'success': False,
                                    'message': f"Booking failed: {book_response.text}"
                                }
                        except requests.exceptions.RequestException as e:
                            st.session_state.booking_status[venue_id] = {
                                'success': False,
                                'message': f"Connection error: {str(e)}"
                            }
                    st.rerun()
            
            st.divider()
elif st.session_state.recommendations == []:
    st.info("Click 'Get Recommendations' to see venue suggestions.")



