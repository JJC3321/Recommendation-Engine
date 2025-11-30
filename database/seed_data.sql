-- Seed data for Recommendation Engine
-- This script populates the database with sample users and venues

-- Insert sample users
INSERT INTO users (username, current_location, interest_vector, preferences) VALUES
('alice', ST_SetSRID(ST_MakePoint(-74.0060, 40.7128), 4326)::geography, 
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 '{"favorite_categories": ["Jazz Club", "Restaurant"], "price_range": "medium"}'),
('bob', ST_SetSRID(ST_MakePoint(-74.0050, 40.7130), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 '{"favorite_categories": ["Cafe", "Bar"], "price_range": "low"}'),
('charlie', ST_SetSRID(ST_MakePoint(-74.0070, 40.7125), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 '{"favorite_categories": ["Restaurant", "Jazz Club"], "price_range": "high"}'),
('diana', ST_SetSRID(ST_MakePoint(-74.0055, 40.7135), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 '{"favorite_categories": ["Bar", "Cafe"], "price_range": "medium"}'),
('eve', ST_SetSRID(ST_MakePoint(-74.0065, 40.7120), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 '{"favorite_categories": ["Jazz Club", "Restaurant"], "price_range": "high"}');

-- Insert sample venues (NYC locations)
INSERT INTO venues (name, category, location, features_vector, inventory_api_endpoint) VALUES
('Blue Note Jazz Club', 'Jazz Club', 
 ST_SetSRID(ST_MakePoint(-73.9820, 40.7270), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 'https://api.bluenote.com/bookings'),
('The Jazz Standard', 'Jazz Club',
 ST_SetSRID(ST_MakePoint(-73.9850, 40.7300), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 'https://api.jazzstandard.com/reservations'),
('Starbucks Coffee', 'Cafe',
 ST_SetSRID(ST_MakePoint(-74.0060, 40.7128), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 NULL),
('Blue Bottle Coffee', 'Cafe',
 ST_SetSRID(ST_MakePoint(-74.0040, 40.7140), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 NULL),
('The Dead Rabbit', 'Bar',
 ST_SetSRID(ST_MakePoint(-74.0080, 40.7100), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 'https://api.deadrabbit.com/book'),
('Death & Co', 'Bar',
 ST_SetSRID(ST_MakePoint(-73.9800, 40.7250), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 'https://api.deathandco.com/reserve'),
('Le Bernardin', 'Restaurant',
 ST_SetSRID(ST_MakePoint(-73.9780, 40.7200), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 'https://api.lebernardin.com/bookings'),
('Joe''s Pizza', 'Restaurant',
 ST_SetSRID(ST_MakePoint(-74.0020, 40.7150), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 NULL),
('Smalls Jazz Club', 'Jazz Club',
 ST_SetSRID(ST_MakePoint(-74.0000, 40.7180), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 'https://api.smallsjazz.com/book'),
('The Comedy Cellar', 'Entertainment',
 ST_SetSRID(ST_MakePoint(-73.9900, 40.7280), 4326)::geography,
 (SELECT array_agg(random()::float) FROM generate_series(1, 1536))::vector,
 'https://api.comedycellar.com/tickets');

-- Insert sample interactions (user behavior data)
INSERT INTO interactions (user_id, venue_id, dwell_time_ms, filter_used) VALUES
(1, 1, 45000, 'jazz'),   -- Alice spent 45 seconds at Blue Note
(1, 7, 120000, 'restaurant'), -- Alice spent 2 minutes at Le Bernardin
(2, 3, 30000, 'cafe'),   -- Bob spent 30 seconds at Starbucks
(2, 5, 90000, 'bar'),    -- Bob spent 90 seconds at The Dead Rabbit
(3, 1, 60000, 'jazz'),   -- Charlie spent 1 minute at Blue Note
(3, 7, 180000, 'restaurant'), -- Charlie spent 3 minutes at Le Bernardin
(4, 4, 25000, 'cafe'),   -- Diana spent 25 seconds at Blue Bottle
(4, 6, 75000, 'bar'),    -- Diana spent 75 seconds at Death & Co
(5, 1, 55000, 'jazz'),   -- Eve spent 55 seconds at Blue Note
(5, 9, 65000, 'jazz');   -- Eve spent 65 seconds at Smalls Jazz Club

