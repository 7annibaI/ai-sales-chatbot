#!/bin/bash
# Setup script for Futwa AI backend

set -e

echo "Setting up Futwa AI backend..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Setup database
echo "Setting up database..."
echo "Make sure PostgreSQL is running and DATABASE_URL is set correctly"

# Run migrations
echo "Running migrations..."
alembic upgrade head

# Create admin user
echo "Creating admin user..."
python scripts/seed_admin.py

echo "Setup complete!"
echo ""
echo "To start the server:"
echo "  source venv/bin/activate"
echo "  uvicorn app.main:app --reload"
