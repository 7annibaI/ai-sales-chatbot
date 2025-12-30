#!/bin/bash

# Verification script for Futwa AI setup

echo "🔍 Verifying Futwa AI Setup..."
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check function
check_file() {
    if [ -f "$1" ]; then
        echo -e "${GREEN}✓${NC} $1"
        return 0
    else
        echo -e "${RED}✗${NC} $1 (missing)"
        return 1
    fi
}

check_dir() {
    if [ -d "$1" ]; then
        echo -e "${GREEN}✓${NC} $1/"
        return 0
    else
        echo -e "${RED}✗${NC} $1/ (missing)"
        return 1
    fi
}

errors=0

# Check main structure
echo "📁 Directory Structure:"
check_dir "apps/api" || ((errors++))
check_dir "apps/web" || ((errors++))
check_dir "infra" || ((errors++))
check_dir "docs" || ((errors++))
check_dir "samples" || ((errors++))
echo ""

# Check backend files
echo "🐍 Backend (FastAPI):"
check_file "apps/api/requirements.txt" || ((errors++))
check_file "apps/api/Dockerfile" || ((errors++))
check_file "apps/api/app/main.py" || ((errors++))
check_file "apps/api/app/core/config.py" || ((errors++))
check_file "apps/api/app/core/security.py" || ((errors++))
check_file "apps/api/app/services/rag_service.py" || ((errors++))
check_file "apps/api/app/services/ingestion_service.py" || ((errors++))
check_file "apps/api/scripts/seed_admin.py" || ((errors++))
check_file "apps/api/scripts/ingest.py" || ((errors++))
check_file "apps/api/alembic.ini" || ((errors++))
check_file "apps/api/alembic/env.py" || ((errors++))
echo ""

# Check frontend files
echo "⚛️  Frontend (Next.js):"
check_file "apps/web/package.json" || ((errors++))
check_file "apps/web/Dockerfile" || ((errors++))
check_file "apps/web/tsconfig.json" || ((errors++))
check_file "apps/web/tailwind.config.js" || ((errors++))
check_file "apps/web/src/app/layout.tsx" || ((errors++))
check_file "apps/web/src/app/page.tsx" || ((errors++))
check_file "apps/web/src/components/ChatInterface.tsx" || ((errors++))
check_file "apps/web/src/lib/api.ts" || ((errors++))
echo ""

# Check infrastructure
echo "🐳 Infrastructure:"
check_file "infra/docker-compose.yml" || ((errors++))
check_file "Makefile" || ((errors++))
echo ""

# Check documentation
echo "📚 Documentation:"
check_file "README.md" || ((errors++))
check_file "QUICKSTART.md" || ((errors++))
check_file "docs/architecture.md" || ((errors++))
check_file "docs/api.md" || ((errors++))
check_file "docs/ingestion.md" || ((errors++))
check_file "docs/safety.md" || ((errors++))
echo ""

# Check sample data
echo "📄 Sample Data:"
check_file "samples/sample_fatwas.json" || ((errors++))
echo ""

# Check tests
echo "🧪 Tests:"
check_file "apps/api/pytest.ini" || ((errors++))
check_file "apps/api/tests/conftest.py" || ((errors++))
check_file "apps/api/tests/test_chat.py" || ((errors++))
check_file "apps/api/tests/test_feedback.py" || ((errors++))
check_file "apps/api/tests/test_admin.py" || ((errors++))
echo ""

# Check environment examples
echo "⚙️  Configuration:"
check_file ".env.example" || ((errors++))
check_file "apps/api/.env.example" || ((errors++))
check_file "apps/web/.env.example" || ((errors++))
check_file ".gitignore" || ((errors++))
echo ""

# Summary
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if [ $errors -eq 0 ]; then
    echo -e "${GREEN}✅ All checks passed!${NC}"
    echo ""
    echo "Next steps:"
    echo "1. Copy .env.example to .env and set your LLM_API_KEY"
    echo "2. Run: make setup"
    echo "3. Access: http://localhost:3000"
    exit 0
else
    echo -e "${RED}❌ Found $errors error(s)${NC}"
    echo ""
    echo "Some files are missing. Please check the output above."
    exit 1
fi
