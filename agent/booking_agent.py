"""
AI Agent: Processes booking requests and interacts with venue APIs
"""
import os
import psycopg2
from psycopg2.extras import RealDictCursor
import httpx
import json
from typing import Optional, Dict
from dotenv import load_dotenv
import asyncio
import google.generativeai as genai

load_dotenv()

class BookingAgent:
    """AI Agent that handles venue bookings"""
    
    def __init__(self):
        self.db_conn = None
        # Initialize Gemini API
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if gemini_api_key:
            genai.configure(api_key=gemini_api_key)
            self.gemini_model = genai.GenerativeModel('gemini-pro')
        else:
            self.gemini_model = None
            print("Warning: GEMINI_API_KEY not found. Gemini booking URL discovery disabled.")
        
    def connect_db(self):
        """Establish database connection"""
        self.db_conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            database=os.getenv("DB_NAME", "rec_engine"),
            user=os.getenv("DB_USER", "admin"),
            password=os.getenv("DB_PASSWORD", "password123"),
            port=os.getenv("DB_PORT", "5432")
        )
        
    def get_pending_bookings(self) -> list:
        """Get all pending booking tasks"""
        cursor = self.db_conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            """
            SELECT 
                at.id, 
                at.user_id, 
                at.venue_id, 
                v.name as venue_name, 
                v.category as venue_category,
                v.inventory_api_endpoint,
                ST_X(v.location::geometry) as longitude,
                ST_Y(v.location::geometry) as latitude
            FROM agent_tasks at
            JOIN venues v ON at.venue_id = v.id
            WHERE at.status = 'PENDING'
            ORDER BY at.created_at ASC
            """
        )
        tasks = cursor.fetchall()
        cursor.close()
        return tasks
    
    def get_venue_details(self, venue_id: int) -> Optional[Dict]:
        """Get detailed venue information including location"""
        cursor = self.db_conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute(
            """
            SELECT 
                id,
                name,
                category,
                ST_X(location::geometry) as longitude,
                ST_Y(location::geometry) as latitude,
                inventory_api_endpoint
            FROM venues
            WHERE id = %s
            """,
            (venue_id,)
        )
        venue = cursor.fetchone()
        cursor.close()
        return dict(venue) if venue else None
    
    async def find_booking_url_with_gemini(self, venue_name: str, venue_category: Optional[str], 
                                          latitude: float, longitude: float) -> Optional[str]:
        """
        Use Gemini AI to find the booking/reservation URL for a venue.
        Returns the booking URL if found, None otherwise.
        """
        if not self.gemini_model:
            return None
        
        try:
            # Construct a detailed prompt for Gemini
            location_context = f"located at coordinates {latitude}, {longitude}"
            category_context = f" (category: {venue_category})" if venue_category else ""
            
            prompt = f"""Find the official booking, reservation, or online ordering URL for the venue "{venue_name}"{category_context} {location_context}.

Please provide ONLY a direct URL (starting with http:// or https://) that can be used to make a reservation, book a table, or place an order online. 
If you cannot find a specific booking URL, provide the venue's official website URL where bookings can be made.

If no booking URL is available, respond with "NOT_FOUND".

Format your response as just the URL, nothing else."""

            # Call Gemini API (synchronous call, but we're in an async function)
            # We'll run it in an executor to avoid blocking
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.gemini_model.generate_content(prompt)
            )
            
            booking_url = response.text.strip()
            
            # Validate the response
            if booking_url.upper() == "NOT_FOUND" or not booking_url.startswith(("http://", "https://")):
                print(f"  Gemini could not find booking URL for {venue_name}")
                return None
            
            # Clean up the URL (remove any extra text)
            lines = booking_url.split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith(("http://", "https://")):
                    # Extract just the URL
                    url = line.split()[0] if ' ' in line else line
                    print(f"  Gemini found booking URL: {url}")
                    return url
            
            return None
            
        except Exception as e:
            print(f"  Error using Gemini to find booking URL: {e}")
            return None
        
    async def call_venue_api(self, endpoint: str, user_id: int, venue_id: int) -> Dict:
        """
        Call the venue's inventory API to make a booking.
        This is a mock implementation - in production, this would call real APIs.
        """
        if not endpoint:
            # Mock booking if no API endpoint
            return {
                "success": True,
                "reservation_id": f"RES-{user_id}-{venue_id}-{hash(str(user_id) + str(venue_id)) % 10000}",
                "status": "confirmed",
                "message": "Booking confirmed via mock API"
            }
        
        try:
            # In production, this would make an actual HTTP call
            # For demo purposes, we'll simulate it
            async with httpx.AsyncClient(timeout=10.0) as client:
                # Mock response - replace with actual API call
                # response = await client.post(endpoint, json={"user_id": user_id, "venue_id": venue_id})
                
                # Simulate API call delay
                await asyncio.sleep(0.5)
                
                # Mock successful booking
                return {
                    "success": True,
                    "reservation_id": f"RES-{user_id}-{venue_id}-{hash(endpoint) % 10000}",
                    "status": "confirmed",
                    "venue_endpoint": endpoint,
                    "message": "Booking confirmed"
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to call venue API"
            }
        
    async def process_booking(self, task_id: int, user_id: int, venue_id: int, venue_name: str, 
                             api_endpoint: Optional[str], venue_category: Optional[str] = None,
                             latitude: Optional[float] = None, longitude: Optional[float] = None) -> bool:
        """Process a single booking task"""
        print(f"\nProcessing booking task {task_id} for user {user_id} at venue {venue_name}")
        
        cursor = None
        try:
            # If no API endpoint, try to find one using Gemini
            booking_url = api_endpoint
            if not booking_url:
                print(f"  No API endpoint found. Searching for booking URL using Gemini...")
                
                # Get venue details if not provided
                if latitude is None or longitude is None:
                    venue_details = self.get_venue_details(venue_id)
                    if venue_details:
                        latitude = venue_details.get('latitude')
                        longitude = venue_details.get('longitude')
                        if not venue_category:
                            venue_category = venue_details.get('category')
                
                if latitude and longitude:
                    booking_url = await self.find_booking_url_with_gemini(
                        venue_name, venue_category, latitude, longitude
                    )
                    
                    # If Gemini found a URL, optionally save it to the database for future use
                    if booking_url:
                        cursor = self.db_conn.cursor()
                        cursor.execute(
                            """
                            UPDATE venues
                            SET inventory_api_endpoint = %s
                            WHERE id = %s
                            """,
                            (booking_url, venue_id)
                        )
                        self.db_conn.commit()
                        cursor.close()
                        print(f"  Saved booking URL to database for future use")
            
            # Call venue API (or use the discovered booking URL)
            result = await self.call_venue_api(booking_url, user_id, venue_id)
            
            # Update task status
            cursor = self.db_conn.cursor()
            
            if result.get("success"):
                cursor.execute(
                    """
                    UPDATE agent_tasks
                    SET status = 'BOOKED', result_payload = %s::jsonb
                    WHERE id = %s
                    """,
                    (json.dumps(result), task_id)
                )
                self.db_conn.commit()
                print(f"  Booking successful: {result.get('reservation_id')}")
                return True
            else:
                cursor.execute(
                    """
                    UPDATE agent_tasks
                    SET status = 'FAILED', result_payload = %s::jsonb
                    WHERE id = %s
                    """,
                    (json.dumps(result), task_id)
                )
                self.db_conn.commit()
                print(f"  Booking failed: {result.get('error')}")
                return False
                
        except Exception as e:
            print(f"  Error processing booking: {e}")
            # Mark as failed
            cursor = self.db_conn.cursor()
            cursor.execute(
                """
                UPDATE agent_tasks
                SET status = 'FAILED', result_payload = %s::jsonb
                WHERE id = %s
                """,
                (json.dumps({"error": str(e)}), task_id)
            )
            self.db_conn.commit()
            return False
        finally:
            if cursor:
                cursor.close()
                
    async def run_cycle(self):
        """Run one processing cycle"""
        tasks = self.get_pending_bookings()
        
        if not tasks:
            return
            
        print(f"\nFound {len(tasks)} pending booking(s)")
        
        # Process all pending bookings
        for task in tasks:
            await self.process_booking(
                task['id'],
                task['user_id'],
                task['venue_id'],
                task['venue_name'],
                task['inventory_api_endpoint'],
                task.get('venue_category'),
                task.get('latitude'),
                task.get('longitude')
            )
            
    async def run(self, interval: int = 5):
        """Main agent loop - runs continuously"""
        print("Starting Booking Agent...")
        self.connect_db()
        print("Agent ready. Checking for bookings every {} seconds...\n".format(interval))
        
        while True:
            try:
                await self.run_cycle()
                await asyncio.sleep(interval)
            except KeyboardInterrupt:
                print("\n\nShutting down agent...")
                break
            except Exception as e:
                print(f"\nError in agent loop: {e}")
                await asyncio.sleep(interval)
                
        if self.db_conn:
            self.db_conn.close()
        print("Agent stopped")

if __name__ == "__main__":
    agent = BookingAgent()
    asyncio.run(agent.run())

